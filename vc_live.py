"""
vc_live.py - Gemini 4 Live の声 → Seed-VC（学習した声）→ 口パク を Colab で行う（案A: かたまりごとに一度に変換）

colab_server.py から register() で登録する。Seed-VC は Python 3.10 専用環境が要るので、
vc_service.py を別プロセス（127.0.0.1:7870）で動かし、ここから呼ぶ。

学習したモデルと見本の声は本人の声なので GitHub に置かない。
ローカルの main.py が /api/vc/upload で送る（Drive が使えれば次回のために保存し、起動時に戻す）。

  GET  /api/vc/status
  POST /api/vc/upload               model=学習したモデル(.pth), ref=見本の声(wav), settings=変換のしかた(json, なくてもよい)
                                    store_only=1 なら置き場に残すだけ（今の声は替えない。手元が先に送っておく）
  GET  /api/vc/stored               置き場にある声の名札（settings.json の id）
  POST /api/vc/use                  id=名札 → 置き場の声に入れ替える（送り直さない。2026-12-15 モデルの切り替えを速く）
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
STORE = "/content/vc_store"  # 受け取った声を名札ごとに残す置き場（モデルを切り替えたときに送り直さない。2026-12-15）
PORT = 7870
URL = f"http://127.0.0.1:{PORT}"
LOG = "/content/vc_service.log"
HERE = os.path.dirname(os.path.abspath(__file__))

state = {"ready": False, "detail": "未起動", "env_ready": False, "model": None, "model_id": None}
_lock = threading.Lock()
_proc = None
_svc = {"up": False}  # 変換サービスが起動し終わっている（差し替えに使える）
_paused = {"on": False}  # アバター作りの間は、モデルが届いても変換サービスを動かさない


def _step(msg):
    state["detail"] = msg
    print(f"🎙️ [声変換] {msg}", flush=True)


def _setup_env():
    # インストールは優先度を下げる（GPU 機の CPU は2つ。口パクの準備と取り合って、話し始めるのが遅れていた。2026-12-17）
    """Seed-VC の取得と Python 3.10 環境（初回だけ 1〜2 分）"""
    if os.path.exists(f"{SVC_DIR}/.ready"):
        state["env_ready"] = True
        return
    os.environ["PATH"] = "/root/.local/bin:/root/.cargo/bin:" + os.environ["PATH"]
    _step("Seed-VC を取得中...")
    if not os.path.exists(SVC_DIR):
        subprocess.run(["nice", "-n", "15", "git", "clone", "-q", "https://github.com/Plachtaa/seed-vc.git", SVC_DIR], check=True)
    subprocess.run(["nice", "-n", "15", "git", "-C", SVC_DIR, "checkout", "-q", SVC_COMMIT], check=True)
    _step("Seed-VC 用の Python 3.10 環境を作成中（1〜2分）...")
    subprocess.run(["nice", "-n", "15", "pip", "install", "-q", "uv"], check=True)
    if not os.path.exists(SVC_PY):
        subprocess.run(["nice", "-n", "15", "uv", "venv", "-q", "-p", "3.10", SVC_VENV], check=True)
    subprocess.run(["nice", "-n", "15", "uv", "pip", "install", "-q", "--python", SVC_PY, "torch==2.4.0", "torchaudio==2.4.0",
                    "--index-url", "https://download.pytorch.org/whl/cu121"], check=True)
    subprocess.run(["nice", "-n", "15", "uv", "pip", "install", "-q", "--python", SVC_PY, "scipy==1.13.1", "librosa==0.10.2",
                    "huggingface-hub>=0.28.1,<1", "munch==4.0.0", "einops==0.8.0", "descript-audio-codec==1.0.0",
                    "pydub==0.25.1", "transformers==4.46.3", "soundfile==0.12.1", "numpy==1.26.4",
                    "hydra-core==1.3.2", "pyyaml", "python-dotenv", "accelerate"], check=True)
    open(f"{SVC_DIR}/.ready", "w").close()
    state["env_ready"] = True


def _start_service():
    """モデルと見本がそろっていれば変換サービスを（再）起動して、使えるまで待つ"""
    global _proc
    with _lock:
        if _paused["on"]:  # アバター作りの途中にモデルが届いた。終わったら resume() で動かす（2026-12-13、途中で動いてメモリ不足になった）
            _step("アバター作りの間は止めています（終わったら動かします）")
            return
        if not (os.path.exists(MODEL) and os.path.exists(REF)):
            _step("学習したモデル待ち（ローカルの main.py が送ります）")
            return
        if not state["env_ready"]:
            return
        if _proc and _proc.poll() is None:
            _proc.terminate()
            _proc.wait(timeout=10)
        state["ready"] = False
        _svc["up"] = False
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
                    _svc["up"] = True
                    _step("準備完了")
                    return
            except Exception:
                pass
            time.sleep(2)
        _step(f"変換サービスが起動しませんでした（ログ: {LOG}）")


def _switching(vid):
    """入れ替えを受け付けたらすぐ準備中にする（前の声のまま 準備完了 と答えている一瞬に、
    手元の見回りが 声が違う と見てもう一度入れ替えに来ていた。2026-12-15）"""
    state.update(ready=False, model_id=vid)
    _step("声を差し替え中...")


def _swap_or_start():
    """声を入れ替えたあと: 動いている変換サービスに中身だけ差し替えてもらう（数秒〜十数秒）。
    形の違うモデル・失敗・止まっているときは、今まで通り立ち上げ直す（約1分）。2026-12-15"""
    with _lock:
        alive = _proc is not None and _proc.poll() is None and _svc["up"] and not _paused["on"]
        if alive:
            state["ready"] = False
            _step("声を差し替え中...")
            t = time.time()
            try:
                r = requests.post(f"{URL}/swap", timeout=180)
                if r.ok:
                    m = requests.get(f"{URL}/status", timeout=5).json()  # 名札は実際に読み込んだ声のもの（続けて切り替えられても混ざらない）
                    state.update(ready=True, model=m, model_id=m.get("id"))
                    _step(f"準備完了（差し替え {time.time() - t:.1f}秒）")
                    return
                _svc["up"] = r.status_code == 409 and _svc["up"]  # 409 は形が違うだけ。失敗（500）は中身が混ざっているかも
                _step(f"差し替えできないので立ち上げ直します: {r.text[:80]}")
            except Exception as e:
                _step(f"差し替えに失敗したので立ち上げ直します: {e}")
    _start_service()


def _store_dir(vid):
    vid = "".join(c for c in str(vid or "") if c.isalnum() or c in "-_.")
    return os.path.join(STORE, vid) if vid and vid not in (".", "..") else None


def stored_ids():
    if not os.path.isdir(STORE):
        return []
    return sorted(n for n in os.listdir(STORE) if os.path.exists(os.path.join(STORE, n, "model.pth")))


_put_lock = threading.Lock()


def _put_active(src_dir):
    """置き場の声を、今使う声の場所に置く。同じディスクなので写さずに同じファイルを指す（338MB を写すと数秒。2026-12-15）。
    置き場のファイルは書き換えず、いつも新しいファイルで置き換えるので、指したままで大丈夫"""
    with _put_lock:  # 2つの入れ替えが同時に走ると .tmp を取り合って失敗した（2026-12-15）
        os.makedirs(VC_DIR, exist_ok=True)
        for name, dest in FILES:
            src = os.path.join(src_dir, name)
            tmp = dest + ".tmp"
            if os.path.exists(tmp):
                os.remove(tmp)
            if os.path.exists(src):
                try:
                    os.link(src, tmp)
                except OSError:
                    shutil.copy(src, tmp)
                os.replace(tmp, dest)
            elif os.path.exists(dest):
                os.remove(dest)


def setup_worker():
    try:
        os.makedirs(VC_DIR, exist_ok=True)
        if not os.path.exists(MODEL) and os.path.exists(f"{DRIVE_VC}/model.pth"):  # Drive に前回のものがあれば戻す（3つ一組で）
            for name, dest in FILES:
                if os.path.exists(f"{DRIVE_VC}/{name}"):
                    if os.path.exists(dest):
                        os.remove(dest)  # 置き場と同じファイルを指していることがある
                    shutil.copy(f"{DRIVE_VC}/{name}", dest)
        _setup_env()
        _start_service()
    except Exception as e:
        state["ready"] = False
        _step(f"準備に失敗（今までの方式を使います）: {e}")


def pause():
    """GPU を大きく使う作業（アバター作り）の間、変換サービスを止める。止めたら True（あとで resume）。
    T4 の 15GB に 変換サービス 3.4GB・口パクと顔の動き 9.4GB・AivisSpeech 1.1GB が載っていて、
    顔の動き（LivePortrait）がメモリ不足で止まった（2026-12-12）"""
    global _proc
    with _lock:
        _paused["on"] = True  # 動いていなくても止めた扱いにする（途中でモデルが届いても動かさないため）
        if _proc and _proc.poll() is None:
            _proc.terminate()
            _proc.wait(timeout=10)
        state["ready"] = False
        _svc["up"] = False
        _step("アバター作りの間は止めています（今までの声で話します）")
    return True


def resume():
    _paused["on"] = False
    threading.Thread(target=_start_service, daemon=True).start()


train_state = {"state": "idle", "detail": "", "elapsed": 0.0, "id": None}
TRAIN_DIR = "/content/vc_train"
TRAIN_LOG = "/content/vc_train.log"


def _train_worker(zip_path, steps, run_id):
    """本人の声の文（wav）と見本 ref.wav から、Seed-VC V2 の声の質の部分（CFM）を学習して、そのまま使う声にする。
    話し方の部分（AR）は学習しない（2分半で学習すると片言になる。2026-12-11）。"""
    global _proc
    import glob
    import zipfile
    t0 = time.time()

    def step(msg):
        train_state.update(detail=msg, elapsed=round(time.time() - t0, 1))
        print(f"🎓 [声の学習] {msg}", flush=True)
    try:
        train_state.update(state="running", id=run_id)
        shutil.rmtree(TRAIN_DIR, ignore_errors=True)
        data = f"{TRAIN_DIR}/data"
        os.makedirs(data)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(TRAIN_DIR + "/in")
        wavs = sorted(glob.glob(f"{TRAIN_DIR}/in/**/*.wav", recursive=True))
        ref = next((w for w in wavs if os.path.basename(w) == "ref.wav"), None)
        clips = [w for w in wavs if w != ref]
        if ref is None or len(clips) < 2:
            raise RuntimeError(f"ref.wav と学習用の文が2つ以上いります（文 {len(clips)}個、ref {'あり' if ref else 'なし'}）")
        if len(clips) % 2:  # 文の数が奇数だと最後の組が1つになり、学習が止まる（2026-12-11 JSUT で起きた）
            clips = clips[:-1]
        for i, w in enumerate(clips):
            shutil.copy(w, f"{data}/{i:04d}.wav")
        if not state["env_ready"]:
            step("Seed-VC の環境を準備中...")
            _setup_env()
        step(f"学習中（文 {len(clips)}個、{steps}回）。この間は今までの声で話します")
        with _lock:  # 学習と変換で GPU を取り合わないよう、変換サービスは止める
            if _proc and _proc.poll() is None:
                _proc.terminate()
                _proc.wait(timeout=10)
            state["ready"] = False
        cmd = [SVC_PY, "-m", "accelerate.commands.launch", "--num_processes", "1", "train_v2.py", "--dataset-dir", data,
               "--run-name", run_id, "--batch-size", "2", "--max-steps", str(steps), "--max-epochs", "10000",
               "--save-every", str(steps), "--num-workers", "0", "--train-cfm"]
        r = subprocess.run(cmd, cwd=SVC_DIR, stdout=open(TRAIN_LOG, "w"), stderr=subprocess.STDOUT,
                           env=dict(os.environ, MPLBACKEND="Agg"))
        cfm = sorted(glob.glob(f"{SVC_DIR}/runs/{run_id}/CFM_epoch_*.pth"), key=os.path.getmtime)
        if r.returncode != 0 or not cfm:
            raise RuntimeError(f"学習が止まりました（ログ: {TRAIN_LOG}）")
        os.makedirs(VC_DIR, exist_ok=True)
        for f in (MODEL, REF, SETTINGS):  # 置き場と同じファイルを指しているので、上書きせずに一度外す（置き場の声を書き換えない）
            if os.path.exists(f):
                os.remove(f)
        shutil.copy(cfm[-1], MODEL)
        shutil.copy(ref, REF)
        json.dump({"id": run_id, "mode": "v2", "steps": 4, "cfg": 0.0, "prompt_sec": 15, "ctx_sec": 2.0, "first_seg": [1.8, 2.2],
                   "note": f"Colab で学習（文 {len(clips)}個、CFM {steps}回）。2d の形（計算4回、2026-12-12 の通しで決めた）"},
                  open(SETTINGS, "w", encoding="utf-8"), ensure_ascii=False)
        if os.path.exists("/content/drive/MyDrive"):
            try:
                os.makedirs(DRIVE_VC, exist_ok=True)
                for name, src in FILES:
                    shutil.copy(src, f"{DRIVE_VC}/{name}")
            except Exception as e:
                print(f"⚠️ [声の学習] Drive への保存をスキップ: {e}", flush=True)
        shutil.rmtree(f"{SVC_DIR}/runs/{run_id}", ignore_errors=True)
        step("学習した声で変換サービスを起動中...")
        _start_service()
        train_state["state"] = "done" if state["ready"] else "error"
        step("完了（学習した声を使っています）" if state["ready"] else f"起動できませんでした: {state['detail']}")
    except Exception as e:
        train_state["state"] = "error"
        step(f"失敗: {e}")
        threading.Thread(target=_start_service, daemon=True).start()  # 前のモデルに戻す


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

    @api_app.get("/api/vc/stored")
    def api_vc_stored():
        return {"ids": stored_ids()}

    @api_app.post("/api/vc/use")
    def api_vc_use(id: str = Form(...)):
        if train_state["state"] == "running":
            raise HTTPException(status_code=409, detail="声の学習中です")
        d = _store_dir(id)
        if not d or not os.path.exists(os.path.join(d, "model.pth")):
            raise HTTPException(status_code=404, detail="その声は置き場にありません")
        if state.get("model_id") == id and state.get("ready"):
            return {"ok": True, "same": True}
        _switching(id)
        _put_active(d)
        threading.Thread(target=_swap_or_start, daemon=True).start()
        print(f"🎙️ [声変換] 置き場の声に入れ替えました: {id}", flush=True)
        return {"ok": True}

    @api_app.post("/api/vc/upload")
    def api_vc_upload(model: UploadFile = File(...), ref: UploadFile = File(...), settings: UploadFile = File(None),
                      store_only: int = Form(0)):
        if train_state["state"] == "running" and not store_only:  # 学習中に前の声を送られると、学習した声と取り合いになる
            raise HTTPException(status_code=409, detail="声の学習中です")
        # まず受け取ったものを一時フォルダに置き、名札があれば置き場に残す
        tmp = f"/content/vc_in_{time.time_ns()}"
        os.makedirs(tmp)
        for up, name in [(model, "model.pth"), (ref, "ref.wav")] + ([(settings, "settings.json")] if settings is not None else []):
            with open(os.path.join(tmp, name), "wb") as f:
                shutil.copyfileobj(up.file, f)
        vid = None
        try:
            vid = json.load(open(os.path.join(tmp, "settings.json"), encoding="utf-8")).get("id") if settings is not None else None
        except Exception:
            pass
        d = _store_dir(vid)
        if d:
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(STORE, exist_ok=True)
            os.replace(tmp, d)
            src = d
        else:
            src = tmp
        if store_only:
            if src == tmp:
                shutil.rmtree(tmp, ignore_errors=True)
                raise HTTPException(status_code=400, detail="名札（settings.json の id）のない声は置き場に残せません")
            print(f"🎙️ [声変換] 声を置き場に残しました: {vid}", flush=True)
            return {"ok": True, "stored": vid}
        _switching(vid)
        _put_active(src)
        if src == tmp:
            shutil.rmtree(tmp, ignore_errors=True)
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
        threading.Thread(target=_swap_or_start, daemon=True).start()
        return {"ok": True}

    @api_app.post("/api/vc/train")
    def api_vc_train(data: UploadFile = File(...), steps: int = Form(1000)):
        """data = 本人の声の文（wav）と ref.wav を入れた zip（voice_tools/from_video.py --pick の dataset と ref.wav）"""
        if train_state["state"] == "running":
            raise HTTPException(status_code=409, detail="声の学習はすでに実行中です")
        path = "/content/vc_train_upload.zip"
        with open(path, "wb") as f:
            shutil.copyfileobj(data.file, f)
        run_id = f"trained_{time.strftime('%Y%m%d_%H%M%S')}"
        train_state.update(state="running", detail="受け取りました", elapsed=0.0, id=run_id)
        threading.Thread(target=_train_worker, args=(path, int(steps), run_id), daemon=True).start()
        return {"ok": True, "id": run_id}

    @api_app.get("/api/vc/train_status")
    def api_vc_train_status():
        return train_state

    @api_app.get("/api/vc/file/{name}")
    def api_vc_file(name: str, offset: int = 0, size: int = 0):
        """今使っている声（学習したモデル・見本・設定）を手元に持ち帰る（準備のページ。Drive がなくても次回また送れるように）。
        offset・size で一部分ずつ（トンネルは長い1回の受け取りが途中で切れるので。vc_download.py）"""
        from fastapi import Response
        path = dict((n, p) for n, p in FILES).get(name)
        if not path or not os.path.exists(path):
            raise HTTPException(status_code=404, detail=f"{name} がありません")
        total = os.path.getsize(path)
        if size <= 0:
            return FileResponse(path, headers={"X-Total-Size": str(total)})
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(size)
        return Response(content=data, media_type="application/octet-stream", headers={"X-Total-Size": str(total)})

    @api_app.post("/api/vc/convert_test")
    def api_vc_convert_test(audio: UploadFile = File(...)):
        """試しの声: 渡された声（wav）をまるごと今の声に変換して返す（準備のページで聞いて確かめる）"""
        if not state["ready"]:
            raise HTTPException(status_code=503, detail=f"声変換は未準備: {state['detail']}")
        wav, sec = convert_wav(audio.file.read(), 0.0)
        from fastapi import Response
        return Response(content=wav, media_type="audio/wav", headers={"X-VC-Sec": f"{sec:.3f}"})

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
        idle_n: int = Form(0),
        idle_mode: str = Form(""),
        split_audio: int = Form(0),
    ):
        """Live の声のかたまり → 学習した声に変換 → 口パク動画。
        split_audio=1: 動画に声を入れず（ffmpeg で合わせるのに 0.2〜0.6秒）、声のない動画の後ろに変換した声（Ogg Vorbis。FLAC は大きくてトンネルで遅れた）を付けて返す。
        PC は動画の中の声を取り出して画面に渡していたので、合わせる・取り出すの両方が要らなかった（2026-12-17）。turn_id があれば区間順にコマ位置を連結。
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
                                      mux_audio=False, idle_n=idle_n, idle_mode=idle_mode)
                tm["lipsync"] = time.time() - t_lip
            t_w = time.time()
            vc_sec = vc_future.result(timeout=30)
            tm["vc_wait"] = time.time() - t_w  # 口パクが終わってから変換を待った時間（0 なら変換のほうが早い）
            t_m = time.time()
            if split_audio:
                import soundfile as sf
                from fastapi import Response
                a, sr_vc = sf.read(vc_wav, dtype="int16")
                fb = io.BytesIO()
                sf.write(fb, a, sr_vc, format="OGG", subtype="VORBIS")
                with open(video_mp4, "rb") as f:
                    vid = f.read()
                tm["ogg"] = time.time() - t_m
                tm["total"] = time.time() - t0
                tm["mp4_bytes"] = len(vid)
                tm["audio_bytes"] = len(fb.getvalue())
                print(f"⚡ [声変換→動画 完了] 変換 {vc_sec:.2f}秒 | 口パク {tm['lipsync']:.2f}秒（同時） | "
                      f"合計 {tm['total']:.2f}秒 ({duration:.2f}秒の声、声は別)", flush=True)
                return Response(content=vid + fb.getvalue(), media_type="application/octet-stream",
                                headers={"X-Video-Len": str(len(vid)), "X-Audio-Duration": f"{duration:.3f}",
                                         "X-VC-Sec": f"{vc_sec:.3f}",
                                         "X-Timing": json.dumps({k: round(v, 3) for k, v in tm.items()})})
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
