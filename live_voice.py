"""
live_voice.py - Gemini 4 Live で声の返事を受け取り、口パク用のかたまり（1〜4秒）に区切る（ローカルの main.py から使う）

案A（2026-12-03 決定）: Live の声を細切れでなく、かたまりごとに Colab で学習した声へ一度に変換して口パクにする。
  - 最初のかたまりは 1.5〜2秒、以降は 0.8〜1.4秒で、声の小さいところ（息継ぎ）で区切る
    （以降を最初より長くすると、前のかたまりを流し終わるまでに次が間に合わず無音のすき間ができる）
  - 短いかたまりだけで変換すると似なくなるので、直前の声 4秒を付けて変換し、かたまりの部分だけを使う
  - かたまりごとに声が変わって聞こえるので、後ろに 0.2秒はみ出して変換し、次のかたまりの頭と重ねてつなぐ（Colab 側）
  - かたまりは口パク動画の1コマ（40ms）の倍数の長さで区切る。動画と声の長さが一致し、つなぎ目で声が欠けない
    （以前は動画のコマ数が声より約0.13秒少なく、かたまりごとに声の最後が切れていた。2026-12-04）
  - Live への接続に約0.45秒かかるので、返事のあとに次の接続を開いておく（予備の接続、8分で作り直す）

使い方:
  lv = LiveVoice(genai_client)
  for kind, a, b in lv.reply(system_instruction, history, message, image=None):  # image = 相手の顔の jpeg（なくてよい）
      kind == "seg"  → a = {"wav": 直前の声＋かたまり＋はみ出しの wav（24kHz）, "ctx_sec": 直前の声の長さ, "la_sec": はみ出しの長さ,
                            "dur": かたまりの長さ}, b = その間の文字起こし
      kind == "done" → a = 返事全体の文字起こし
"""
import asyncio
import io
import queue
import threading
import time
import wave

import numpy as np
from google.genai import types

MODEL = "gemini-4-live"
SR = 24000
# かたまりの長さ（秒）。Live は声をほぼ話す速さで送ってくるので、2つ目以降を最初より長くすると、
# 前のかたまりを流し終わるまでに次が間に合わず無音のすき間ができる（2026-12-03 の通しの試験）
import os as _os
FIRST_MIN, FIRST_MAX, NEXT_MIN, NEXT_MAX = (float(v) for v in _os.environ.get("LIVE_SEG", "1.5,2.0,0.8,1.4").split(","))
QUIET_WIN = 0.06                  # 声の小さいところを探す窓（秒）
LA_SEC = float(_os.environ.get("LIVE_LA", "0.2"))  # かたまりの後ろに少しはみ出して変換し、次のかたまりの頭と重ねてなめらかにつなぐ（秒）
CTX_SEC = float(_os.environ.get("LIVE_CTX", "4.0"))  # 変換のときに前に付ける直前の声（秒）。短いかたまりだけで変換すると似なくなる
SPARE_MAX_AGE = 8 * 60            # 予備の接続はこれより古ければ作り直す
FRAME_N = SR // 25                # 口パク動画の1コマ（40ms）。かたまりはこの倍数の長さで区切る（動画と声の長さを一致させ、つなぎ目で声を欠かさない）


def to_wav(pcm16):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def find_cut(x, lo, hi):
    """x[lo:hi] の中で一番声の小さい窓の真ん中を返す（区切り位置）。声の大きさ（RMS）も返す"""
    win = int(QUIET_WIN * SR)
    hop = win // 2
    best, best_rms = None, None
    for s in range(lo, max(lo + 1, hi - win), hop):
        seg = x[s:s + win].astype(np.float32)
        if len(seg) < win:
            break
        rms = float(np.sqrt(np.mean(seg * seg)))
        if best_rms is None or rms < best_rms:
            best, best_rms = s + win // 2, rms
    return best, best_rms


class Segmenter:
    """届いた声を順にためて、区切れたかたまりを返す"""

    def __init__(self):
        self.buf = np.zeros(0, dtype=np.int16)
        self.prev = np.zeros(0, dtype=np.int16)  # 出したかたまりの声（文脈用に最後の CTX_SEC 秒だけ持つ）
        self.n = 0  # 出したかたまりの数

    def _emit(self, chunk, la):
        ctx = self.prev[-int(CTX_SEC * SR):] if CTX_SEC > 0 else self.prev[:0]
        self.prev = np.concatenate([self.prev, chunk])[-int(max(CTX_SEC, 0.01) * SR):]
        self.n += 1
        return chunk, ctx, la

    def push(self, pcm_bytes, final=False):
        self.buf = np.concatenate([self.buf, np.frombuffer(pcm_bytes, dtype=np.int16)])
        out = []
        while True:
            lo_s, hi_s = (FIRST_MIN, FIRST_MAX) if self.n == 0 else (NEXT_MIN, NEXT_MAX)
            lo, hi = int(lo_s * SR), int(hi_s * SR)
            if len(self.buf) < lo:
                break
            # 区切りの目安: 最低の長さを超えたところで、はっきり静かな所（息継ぎ）があればそこ。なければ最大の長さで一番静かな所
            peak = float(np.sqrt(np.mean(self.buf[:min(len(self.buf), hi)].astype(np.float32) ** 2))) + 1e-6
            la_n = int(LA_SEC * SR)
            if len(self.buf) < lo + la_n:
                break
            cut, rms = find_cut(self.buf, lo, min(len(self.buf) - la_n, hi))
            if cut is None or (rms > 0.15 * peak and len(self.buf) - la_n < hi):
                break
            cut = max(FRAME_N, int(round(cut / FRAME_N)) * FRAME_N)
            if cut > len(self.buf) - la_n:
                cut -= FRAME_N
            # 区切りの後ろ LA_SEC 秒（はみ出し）が届いてから出す。はみ出しは次のかたまりの頭でもある
            out.append(self._emit(self.buf[:cut].copy(), self.buf[cut:cut + la_n].copy()))
            self.buf = self.buf[cut:]
        if final and len(self.buf) > int(0.15 * SR):
            last = np.pad(self.buf, (0, -len(self.buf) % FRAME_N))  # 最後は無音を足してコマの倍数に
            out.append(self._emit(last, self.buf[:0]))
            self.buf = np.zeros(0, dtype=np.int16)
        return out


class LiveVoice:
    def __init__(self, client):
        self.client = client
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.spare = None  # (system_instruction, connect_cm, session, created)
        self.last_connect_sec = None

    def _config(self, system_instruction):
        # 画像（アバターの目で見た顔）は中くらいの細かさで受け取る: 1枚 256 トークン（細かいと約1,060）。
        # 低い細かさ（64）でも髪型には気づいたが、眠そうな顔のような小さな違いを読むため中くらいに（2026-12-16）
        return types.LiveConnectConfig(response_modalities=["AUDIO"], system_instruction=system_instruction,
                                       output_audio_transcription={},
                                       media_resolution=types.MediaResolution.MEDIA_RESOLUTION_MEDIUM)

    async def _open(self, system_instruction):
        t = time.time()
        cm = self.client.aio.live.connect(model=MODEL, config=self._config(system_instruction))
        s = await cm.__aenter__()
        self.last_connect_sec = time.time() - t
        return cm, s

    async def _close(self, cm):
        try:
            await cm.__aexit__(None, None, None)
        except Exception:
            pass

    async def _prewarm(self, system_instruction):
        old = self.spare
        self.spare = None
        if old:
            await self._close(old[1])
        try:
            cm, s = await self._open(system_instruction)
            self.spare = (system_instruction, cm, s, time.time())
        except Exception as e:
            print(f"⚠️ [Live] 予備の接続に失敗: {e}", flush=True)

    def prewarm(self, system_instruction):
        """次の返事のために接続を開いておく（返事のあと・人格や相手が変わったとき）"""
        asyncio.run_coroutine_threadsafe(self._prewarm(system_instruction), self.loop)

    async def _take_session(self, system_instruction):
        sp = self.spare
        if sp and sp[0] == system_instruction and time.time() - sp[3] < SPARE_MAX_AGE:
            self.spare = None
            return sp[1], sp[2], True
        cm, s = await self._open(system_instruction)
        return cm, s, False

    async def _reply(self, system_instruction, history, message, q, image=None):
        t0 = time.time()
        turns = [types.Content(role=r, parts=[types.Part(text=t)]) for r, t in history]
        parts = [types.Part(text=message)]
        if image:  # 目で見た相手の顔（jpeg）。あいさつのときと、話している人が替わったときだけ
            parts.append(types.Part(inline_data=types.Blob(mime_type="image/jpeg", data=image)))
        turns.append(types.Content(role="user", parts=parts))
        for attempt in range(2):
            cm, s, reused = await self._take_session(system_instruction)
            t_conn = time.time() - t0
            seg = Segmenter()
            text_all, text_pending, first = "", "", None
            try:
                await s.send_client_content(turns=turns, turn_complete=True)
                async for r in s.receive():
                    sc = r.server_content
                    if sc and sc.output_transcription and sc.output_transcription.text:
                        text_all += sc.output_transcription.text
                        text_pending += sc.output_transcription.text
                    done = bool(sc and sc.turn_complete)
                    if r.data or done:
                        if r.data and first is None:
                            first = time.time() - t0
                        for chunk, ctx, la in seg.push(r.data or b"", final=done):
                            q.put(("seg", {"wav": to_wav(np.concatenate([ctx, chunk, la])), "ctx_sec": len(ctx) / SR,
                                           "la_sec": len(la) / SR, "dur": len(chunk) / SR}, text_pending))
                            text_pending = ""
                    if done:
                        break
                if first is None and reused and attempt == 0:
                    raise RuntimeError("予備の接続から声が届かなかった")
                q.put(("done", text_all, {"connect_sec": round(t_conn, 3), "spare_used": reused,
                                          "first_audio_sec": first and round(first, 3)}))
                break
            except Exception as e:
                # 予備の接続がサーバー側で切れていた場合は、声が届く前なら新しい接続で1回だけやり直す
                if reused and first is None and attempt == 0:
                    print(f"ℹ️ [Live] 予備の接続が使えなかったので接続し直します: {e}", flush=True)
                    continue
                q.put(("error", f"{type(e).__name__}: {e}", None))
                break
            finally:
                await self._close(cm)
        await self._prewarm(system_instruction)

    def reply(self, system_instruction, history, message, image=None):
        q = queue.Queue()
        asyncio.run_coroutine_threadsafe(self._reply(system_instruction, history, message, q, image), self.loop)
        while True:
            item = q.get(timeout=60)
            yield item
            if item[0] in ("done", "error"):
                return
