"""
vc_live.py - Gemini 4 Live の声 → Seed-VC（学習した声）→ 口パク を Colab で行う（案A: かたまりごとに一度に変換）

colab_server.py から register() で登録する。Seed-VC は Python 3.10 専用環境が要るので、
vc_service.py を別プロセス（127.0.0.1:7870）で動かし、ここから呼ぶ。

学習したモデルと見本の声は本人の声なので GitHub に置かない。
ローカルの main.py が /api/vc/upload で送る（Drive が使えれば次回のために保存し、起動時に戻す）。

  GET  /api/vc/status
  POST /api/vc/upload               model=学習したモデル(.pth), ref=見本の声(wav), settings=変換のしかた(json, なくてもよい)
  POST /api/generate_from_audio_vc  audio=Live の声のかたまり(wav) → 変換 → 口パク動画(mp4)

口パクは変換前の Live の声で作り、声の変換と同時に進めて、最後に変換した声と合わせる（2026-12-10 山田さんの案）。
口の形は話している内容で決まり、声の主には関係ないため。遅れは 変換＋口パク の和 から 長いほうだけ になる。
"""
import json
import os
import shutil
import subprocess
import threading
import time

import requests

SVC_DIR = "/content/seed-vc"
SVC_COMMIT = "51383ef"  # 2025-04-20 の版（学習・比較に使った版と同じ）
SVC_VENV = "/content/svc_venv"
SVC_PY = f"{SVC_VENV}/bin/python"
VC_DIR = "/content/vc"
MODEL = f"{VC_DIR}/model.pth"
REF = f"{VC_DIR}/ref.wav"
SETTINGS = f"{VC_DIR}/settings.json"
FILES = [("model.pth", MODEL), ("ref.wav", REF), ("settings.json", SETTINGS)]
DRIVE_VC = "/content/drive/MyDrive/lipsync_avatar/voice/seedvc_live"
PORT = 7870
URL = f"http://127.0.0.1:{PORT}"
LOG = "/content/vc_service.log"
HERE = os.path.dirname(os.path.abspath(__file__))

state = {"ready": False, "detail": "未起動", "env_ready": False, "model": None, "model_id": None}
_lock = threading.Lock()
_proc = None


def _step(msg):
    state["detail"] = msg
    print(f"🎙️ [声変換] {msg}", flush=True)


def _setup_env():
    """Seed-VC の取得と Python 3.10 環境（初回だけ 1〜2 分）"""
    if os.path.exists(f"{SVC_DIR}/.ready"):
        state["env_ready"] = True
        return
    os.environ["PATH"] = "/root/.local/bin:/root/.cargo/bin:" + os.environ["PATH"]
    _step("Seed-VC を取得中...")
    if not os.path.exists(SVC_DIR):
        subprocess.run(["git", "clone", "-q", "https://github.com/Plachtaa/seed-vc.git", SVC_DIR], check=True)
    subprocess.run(["git", "-C", SVC_DIR, "checkout", "-q", SVC_COMMIT], check=True)
    _step("Seed-VC 用の Python 3.10 環境を作成中（1〜2分）...")
    subprocess.run(["pip", "install", "-q", "uv"], check=True)
    if not os.path.exists(SVC_PY):
        subprocess.run(["uv", "venv", "-q", "-p", "3.10", SVC_VENV], check=True)
    subprocess.run(["uv", "pip", "install", "-q", "--python", SVC_PY, "torch==2.4.0", "torchaudio==2.4.0",
                    "--index-url", "https://download.pytorch.org/whl/cu121"], check=True)
    subprocess.run(["uv", "pip", "install", "-q", "--python", SVC_PY, "scipy==1.13.1", "librosa==0.10.2",
                    "huggingface-hub>=0.28.1,<1", "munch==4.0.0", "einops==0.8.0", "descript-audio-codec==1.0.0",
                    "pydub==0.25.1", "transformers==4.46.3", "soundfile==0.12.1", "numpy==1.26.4",
                    "hydra-core==1.3.2", "pyyaml", "python-dotenv", "accelerate"], check=True)
    open(f"{SVC_DIR}/.ready", "w").close()
    state["env_ready"] = True


def _start_service():
    """モデルと見本がそろっていれば変換サービスを（再）起動して、使えるまで待つ"""
    global _proc
    with _lock:
        if not (os.path.exists(MODEL) and os.path.exists(REF)):
            _step("学習したモデル待ち（ローカルの main.py が送ります）")
            return
        if not state["env_ready"]:
            return
        if _proc and _proc.poll() is None:
            _proc.terminate()
            _proc.wait(timeout=10)
        state["ready"] = False
        try:
            state["model_id"] = json.load(open(SETTINGS, encoding="utf-8")).get("id") if os.path.exists(SETTINGS) else None
        except Exception:
            state["model_id"] = None
        _step("変換サービスを起動中（モデル読み込み）...")
        _proc = subprocess.Popen([SVC_PY, os.path.join(HERE, "vc_service.py"), SVC_DIR, MODEL, REF, str(PORT), SETTINGS],
                                 stdout=open(LOG, "w"), stderr=subprocess.STDOUT)
        for _ in range(180):
            if _proc.poll() is not None:
                _step(f"変換サービスが止まりました（ログ: {LOG}）")
                return
            try:
                r = requests.get(f"{URL}/status", timeout=2)
                if r.ok:
                    state.update(ready=True, model=r.json())
                    _step("準備完了")
                    return
            except Exception:
                pass
            time.sleep(2)
        _step(f"変換サービスが起動しませんでした（ログ: {LOG}）")


def setup_worker():
    try:
        os.makedirs(VC_DIR, exist_ok=True)
        if not os.path.exists(MODEL) and os.path.exists(f"{DRIVE_VC}/model.pth"):  # Drive に前回のものがあれば戻す（3つ一組で）
            for name, dest in FILES:
                if os.path.exists(f"{DRIVE_VC}/{name}"):
                    shutil.copy(f"{DRIVE_VC}/{name}", dest)
        _setup_env()
        _start_service()
    except Exception as e:
        state["ready"] = False
        _step(f"準備に失敗（今までの方式を使います）: {e}")


def convert_wav(wav_bytes, ctx_sec=0.0):
    """ctx_sec: 先頭の何秒が直前の声（文脈）か。文脈ごと変換して、かたまりの部分だけ返してもらう"""
    r = requests.post(f"{URL}/convert", data=wav_bytes, headers={"Content-Type": "audio/wav", "X-Ctx-Sec": f"{ctx_sec:.4f}"},
                      timeout=30)
    r.raise_for_status()
    return r.content, float(r.headers.get("X-VC-Sec", "0"))


def join_smoothly(wav_bytes, la_sec, st, n_frames=None):
    """変換した「かたまり＋はみ出し」から、かたまりの部分を取り出す。頭は前のかたまりのはみ出し（同じ声の部分を
    前の変換で作ったもの）と重ねてなめらかにつなぎ、自分のはみ出しは次のかたまりのために取っておく"""
    import io
    import wave

    import numpy as np
    with wave.open(io.BytesIO(wav_bytes)) as w:
        sr = w.getframerate()
        y = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    la = int(round(la_sec * sr))
    body, tail = (y[:len(y) - la], y[len(y) - la:]) if la > 0 else (y, y[:0])
    # 長さを動画のコマ（1/25秒）のちょうど倍数にそろえる。かたまりは Live 側で 40ms の倍数に区切ってあり、
    # 差はサンプリング周波数の変換による数サンプルだけ。これで動画と声の長さが一致し、つなぎ目で声が欠けない
    # n_frames: 口パク動画のコマ数（変換前の Live の声で作るので、声もそのコマ数ちょうどにそろえる）
    frame = sr / 25.0
    n = int(round((n_frames or max(1, int(round(len(body) / frame)))) * frame))
    body = np.pad(body, (0, max(0, n - len(body))))[:n]
    prev = st.get("vc_tail") if st is not None else None
    if prev is not None and len(prev) and len(body):
        n = min(len(prev), len(body))
        a = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, n)) ** 2  # 前の声 → 今の声 へ少しずつ
        body = body.copy()
        body[:n] = prev[:n] * (1 - a) + body[:n] * a
    if st is not None:
        st["vc_tail"] = tail
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.clip(body, -32768, 32767).astype(np.int16).tobytes())
    return out.getvalue()


def mux(video_mp4, wav_path, out_mp4):
    """口パク動画（声なし）に変換した声を合わせる（映像は作り直さずそのまま）"""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_mp4, "-i", wav_path, "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "48k", "-ac", "1", out_mp4], check=True, timeout=20)
    return out_mp4


def register(api_app, fast_process_pipeline, gpu_lock, get_turn_state, count_video_frames):
    from fastapi import File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse
    from starlette.background import BackgroundTask

    @api_app.get("/api/vc/status")
    def api_vc_status():
        return state

    @api_app.post("/api/vc/upload")
    def api_vc_upload(model: UploadFile = File(...), ref: UploadFile = File(...), settings: UploadFile = File(None)):
        os.makedirs(VC_DIR, exist_ok=True)
        for up, dest in [(model, MODEL), (ref, REF)]:
            with open(dest + ".tmp", "wb") as f:
                shutil.copyfileobj(up.file, f)
            os.replace(dest + ".tmp", dest)
        if settings is not None:
            with open(SETTINGS, "wb") as f:
                shutil.copyfileobj(settings.file, f)
        elif os.path.exists(SETTINGS):
            os.remove(SETTINGS)  # 設定なし＝今までの小さいモデル
        if os.path.exists("/content/drive/MyDrive"):
            try:
                os.makedirs(DRIVE_VC, exist_ok=True)
                for name, src in FILES:
                    if os.path.exists(src):
                        shutil.copy(src, f"{DRIVE_VC}/{name}")
                    elif os.path.exists(f"{DRIVE_VC}/{name}"):
                        os.remove(f"{DRIVE_VC}/{name}")
            except Exception as e:
                print(f"⚠️ [声変換] Drive への保存をスキップ: {e}", flush=True)
        threading.Thread(target=_start_service, daemon=True).start()
        return {"ok": True}

    @api_app.post("/api/generate_from_audio_vc")
    def api_generate_from_audio_vc(
        audio: UploadFile = File(...),
        start_frame: int = Form(0),
        turn_id: str = Form(""),
        seg_index: int = Form(0),
        emotion: str = Form(""),
        ramp_in: int = Form(0),
        ctx_sec: float = Form(0.0),
        la_sec: float = Form(0.0),
    ):
        """Live の声のかたまり → 学習した声に変換 → 口パク動画。turn_id があれば区間順にコマ位置を連結。
        口パクは変換前の Live の声（かたまりの部分）で作り、その間に声を変換して、最後に合わせる"""
        if not state["ready"]:
            raise HTTPException(status_code=503, detail=f"声変換は未準備: {state['detail']}")
        import io
        import wave
        from concurrent.futures import ThreadPoolExecutor
        t0 = time.time()
        src = audio.file.read()
        base = f"/content/vcreq_{turn_id or 'x'}_{seg_index}_{int(time.time() * 1000)}"
        live_wav, vc_wav, video_mp4, out_mp4 = base + "_live.wav", base + "_vc.wav", base + "_v.mp4", base + ".mp4"
        tm = {"read": time.time() - t0}  # 時間の内訳（最初の動画までの時間を調べるため。X-Timing で返す）

        # 口パク用: Live の声からかたまりの部分だけ（前の文脈・後ろのはみ出しを除く）。かたまりは 40ms（1コマ）の倍数
        with wave.open(io.BytesIO(src)) as w:
            sr_in = w.getframerate()
            pcm = w.readframes(w.getnframes())
        c0 = int(round(ctx_sec * sr_in)) * 2
        c1 = len(pcm) - int(round(la_sec * sr_in)) * 2
        with wave.open(live_wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr_in)
            w.writeframes(pcm[c0:c1])
        n_frames = count_video_frames(live_wav, exact=True)
        duration = n_frames / 25.0

        st = get_turn_state(turn_id, start_frame) if turn_id else None
        if st is not None:  # 開始コマは Live の声の長さで決まるので、変換を待たずに次の区間へ渡す
            with st["cond"]:
                st["cond"].wait_for(lambda: st["next_index"] >= seg_index, timeout=15)
                my_start = st["next_frame"]
                st["next_frame"] = my_start + n_frames
                st["next_index"] = max(st["next_index"], seg_index + 1)
                st["cond"].notify_all()
        else:
            my_start = start_frame
        tm["order_wait"] = time.time() - t0 - tm["read"]

        def convert_job():
            t = time.time()
            wav, sec = convert_wav(src, ctx_sec)
            tm["vc"] = sec
            if st is not None:  # つなぎ目の重ね合わせは前のかたまりのはみ出しを使うので、区間順に
                with st["cond"]:
                    st["cond"].wait_for(lambda: st.get("vc_index", 0) >= seg_index, timeout=15)
                    try:
                        wav = join_smoothly(wav, la_sec, st, n_frames)
                    finally:
                        st["vc_index"] = max(st.get("vc_index", 0), seg_index + 1)
                        st["cond"].notify_all()
            else:
                wav = join_smoothly(wav, la_sec, None, n_frames)
            with open(vc_wav, "wb") as f:
                f.write(wav)
            tm["vc_step"] = time.time() - t
            return sec

        pool = ThreadPoolExecutor(max_workers=1)
        vc_future = pool.submit(convert_job)
        try:
            t_lock = time.time()
            with gpu_lock:
                tm["gpu_wait"] = time.time() - t_lock
                t_lip = time.time()
                fast_process_pipeline(None, live_wav, my_start, video_mp4, emotion or None, ramp_in, exact=True,
                                      mux_audio=False)
                tm["lipsync"] = time.time() - t_lip
            t_w = time.time()
            vc_sec = vc_future.result(timeout=30)
            tm["vc_wait"] = time.time() - t_w  # 口パクが終わってから変換を待った時間（0 なら変換のほうが早い）
            t_m = time.time()
            mp4_path = mux(video_mp4, vc_wav, out_mp4)
            tm["mux"] = time.time() - t_m
            tm["total"] = time.time() - t0
            tm["mp4_bytes"] = os.path.getsize(mp4_path)
            print(f"⚡ [声変換→動画 完了] 変換 {vc_sec:.2f}秒 | 口パク {tm['lipsync']:.2f}秒（同時） | "
                  f"合計 {tm['total']:.2f}秒 ({duration:.2f}秒の声)", flush=True)
            return FileResponse(
                mp4_path, media_type="video/mp4", filename="final_output.mp4",
                headers={"X-Audio-Duration": f"{duration:.3f}", "X-VC-Sec": f"{vc_sec:.3f}",
                         "X-Timing": json.dumps({k: round(v, 3) for k, v in tm.items()})},
                background=BackgroundTask(lambda: os.path.exists(mp4_path) and os.remove(mp4_path)))
        except Exception:
            if st is not None:  # 失敗しても次の区間のつなぎ目の待ちを止めない
                with st["cond"]:
                    st["vc_index"] = max(st.get("vc_index", 0), seg_index + 1)
                    st["cond"].notify_all()
            raise
        finally:
            pool.shutdown(wait=False)
            for p in (live_wav, vc_wav, video_mp4):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass

    threading.Thread(target=setup_worker, daemon=True).start()
