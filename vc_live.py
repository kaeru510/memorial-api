"""
vc_live.py - Gemini 4 Live の声 → Seed-VC（学習した声）→ 口パク を Colab で行う（案A: かたまりごとに一度に変換）

colab_server.py から register() で登録する。Seed-VC は Python 3.10 専用環境が要るので、
vc_service.py を別プロセス（127.0.0.1:7870）で動かし、ここから呼ぶ。

学習したモデルと見本の声は本人の声なので GitHub に置かない。
ローカルの main.py が /api/vc/upload で送る（Drive が使えれば次回のために保存し、起動時に戻す）。

  GET  /api/vc/status
  POST /api/vc/upload               model=学習したモデル(.pth), ref=見本の声(wav)
  POST /api/generate_from_audio_vc  audio=Live の声のかたまり(wav) → 変換 → 口パク動画(mp4)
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
DRIVE_VC = "/content/drive/MyDrive/lipsync_avatar/voice/seedvc_live"
PORT = 7870
URL = f"http://127.0.0.1:{PORT}"
LOG = "/content/vc_service.log"
HERE = os.path.dirname(os.path.abspath(__file__))

state = {"ready": False, "detail": "未起動", "env_ready": False, "model": None}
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
        _step("変換サービスを起動中（モデル読み込み）...")
        _proc = subprocess.Popen([SVC_PY, os.path.join(HERE, "vc_service.py"), SVC_DIR, MODEL, REF, str(PORT)],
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
        for name in ["model.pth", "ref.wav"]:  # Drive に前回のものがあれば戻す
            if not os.path.exists(f"{VC_DIR}/{name}") and os.path.exists(f"{DRIVE_VC}/{name}"):
                shutil.copy(f"{DRIVE_VC}/{name}", f"{VC_DIR}/{name}")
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


def join_smoothly(wav_bytes, la_sec, st):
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
    frame = sr / 25.0
    n = max(1, int(round(len(body) / frame))) * int(round(frame))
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


def register(api_app, fast_process_pipeline, gpu_lock, get_turn_state, count_video_frames):
    from fastapi import File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse
    from starlette.background import BackgroundTask

    @api_app.get("/api/vc/status")
    def api_vc_status():
        return state

    @api_app.post("/api/vc/upload")
    def api_vc_upload(model: UploadFile = File(...), ref: UploadFile = File(...)):
        os.makedirs(VC_DIR, exist_ok=True)
        for up, dest in [(model, MODEL), (ref, REF)]:
            with open(dest + ".tmp", "wb") as f:
                shutil.copyfileobj(up.file, f)
            os.replace(dest + ".tmp", dest)
        if os.path.exists("/content/drive/MyDrive"):
            try:
                os.makedirs(DRIVE_VC, exist_ok=True)
                shutil.copy(MODEL, f"{DRIVE_VC}/model.pth")
                shutil.copy(REF, f"{DRIVE_VC}/ref.wav")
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
        """Live の声のかたまり → 学習した声に変換 → 口パク動画。turn_id があれば区間順にコマ位置を連結"""
        if not state["ready"]:
            raise HTTPException(status_code=503, detail=f"声変換は未準備: {state['detail']}")
        import wave
        t0 = time.time()
        src = audio.file.read()
        temp_wav = f"/content/vcreq_{turn_id or 'x'}_{seg_index}_{int(time.time() * 1000)}.wav"

        def convert_to_file(st=None):
            wav, sec = convert_wav(src, ctx_sec)
            wav = join_smoothly(wav, la_sec, st)
            with open(temp_wav, "wb") as f:
                f.write(wav)
            with wave.open(temp_wav) as w:
                return w.getnframes() / w.getframerate(), sec

        tm = {"read": time.time() - t0}  # 時間の内訳（最初の動画までの時間を調べるため。X-Timing で返す）
        if turn_id:
            st = get_turn_state(turn_id, start_frame)
            with st["cond"]:
                st["cond"].wait_for(lambda: st["next_index"] >= seg_index, timeout=15)
                tm["order_wait"] = time.time() - t0 - tm["read"]
                try:
                    duration, vc_sec = convert_to_file(st)
                    my_start = st["next_frame"]
                    st["next_frame"] = my_start + count_video_frames(temp_wav, exact=True)
                finally:
                    st["next_index"] = max(st["next_index"], seg_index + 1)
                    st["cond"].notify_all()
        else:
            duration, vc_sec = convert_to_file()
            my_start = start_frame

        out_mp4 = temp_wav.replace(".wav", ".mp4")
        tm["vc"] = vc_sec
        tm["vc_step"] = time.time() - t0 - tm["read"] - tm.get("order_wait", 0.0)
        try:
            t_lock = time.time()
            with gpu_lock:
                tm["gpu_wait"] = time.time() - t_lock
                t_lip = time.time()
                mp4_path = fast_process_pipeline(None, temp_wav, my_start, out_mp4, emotion or None, ramp_in, exact=True)
                tm["lipsync"] = time.time() - t_lip
            tm["total"] = time.time() - t0
            tm["mp4_bytes"] = os.path.getsize(mp4_path)
            print(f"⚡ [声変換→動画 完了] 変換 {vc_sec:.2f}秒 | 合計 {time.time() - t0:.2f}秒 ({duration:.1f}秒の声)", flush=True)
            return FileResponse(
                mp4_path, media_type="video/mp4", filename="final_output.mp4",
                headers={"X-Audio-Duration": f"{duration:.3f}", "X-VC-Sec": f"{vc_sec:.3f}",
                         "X-Timing": json.dumps({k: round(v, 3) for k, v in tm.items()})},
                background=BackgroundTask(lambda: os.path.exists(mp4_path) and os.remove(mp4_path)))
        finally:
            if os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except Exception:
                    pass

    threading.Thread(target=setup_worker, daemon=True).start()
