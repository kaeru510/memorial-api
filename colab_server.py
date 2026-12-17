"""
Wav2Lip + LivePortrait 高速アバター常駐サーバー (Google Colab 実行用)
静止画1枚から自動でアバター（ループ動画＆顔座標キャッシュ）を生成し、即座に対話可能にします。
"""

import gc
import os
import sys
import shutil
import subprocess
import time

T_BOOT = time.time()  # 立ち上げの各段階の時間を出す（2026-12-17）
print("=" * 60)
print("🚀 Wav2Lip + LivePortrait 高速アバターサーバー 起動シーケンス開始")
print("=" * 60)

# ==============================================================================
# 0. 前回の実行の残骸を片付ける
#    セルを停止しても python / AivisSpeech / ngrok の子プロセスが残ることがあり、
#    残っているとポート 7860 / 10101 が使用中で起動に失敗し、GPU メモリも占有される
# ==============================================================================
def cleanup_previous_run():
    import signal
    me = os.getpid()
    ancestors = set()
    pid = me
    while pid > 1:  # 自分と親（ノートブックのシェル）は対象外
        ancestors.add(pid)
        try:
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except Exception:
            break
    targets = ("colab_server.py", "run.py --use_gpu", "ngrok http", "cloudflared tunnel", "vc_service.py")
    killed = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) in ancestors:
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="ignore")
        except Exception:
            continue
        if any(t in cmd for t in targets):
            try:
                os.kill(int(entry), signal.SIGKILL)
                killed.append(cmd.strip()[:60])
            except Exception:
                pass
    if killed:
        print(f"🧹 前回の実行の残りを停止しました ({len(killed)} 件)", flush=True)
        time.sleep(2)  # ポートと GPU メモリの解放待ち

cleanup_previous_run()

# ==============================================================================
# 0.5 トンネル（Cloudflare）はいちばん最初に張る。新しい URL がネットに広まるまで約30秒かかるので、
#     部品の取得・モデルの読み込みの間に広まっておくようにする（2026-12-17。前は立ち上げのあとに張って30秒待っていた）
# ==============================================================================
import threading
import re
import requests

def publish_url_to_ntfy(url, topic):
    """トンネルの URL を ntfy の合言葉付きチャンネルに投稿（ローカルの main.py がここから最新 URL を受け取る）"""
    try:
        r = requests.post(f"https://ntfy.sh/{topic}", data=url.encode("utf-8"), timeout=10,
                          headers={"Title": "memorial-api colab url", "Cache": "yes"})
        return r.ok
    except Exception as e:
        print(f"⚠️ URL の投稿に失敗: {e}", flush=True)
        return False


def cloudflare_tunnel_worker(ntfy_topic=None):
    """Cloudflare のクイックトンネル（無料・通信量上限なし）。URL は起動ごとに変わるので ntfy で受け渡す"""
    print("📡 Cloudflare トンネルをセットアップ中...", flush=True)
    cf_bin = "/usr/local/bin/cloudflared"
    if not os.path.exists(cf_bin):
        try:
            subprocess.run(["curl", "-sL", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "-o", cf_bin], check=True)
            subprocess.run(["chmod", "+x", cf_bin], check=True)
        except Exception as e:
            print(f"⚠️ cloudflared インストールスキップ: {e}")
            return

    # クイックトンネルは作りすぎると 429 で断られ、URL を出さずに終わる。また途中で切れることもある。
    # そのときは少しあけて張り直し、新しい URL を ntfy で渡し直す（2026-12-12）
    tries = 0
    while True:
        tries += 1
        cf_url, tail = None, []
        try:
            proc = subprocess.Popen(
                [cf_bin, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:7860"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )
            # 出力は最後まで読み続ける（読まずに放置すると出力がたまり cloudflared が止まる）
            for line in proc.stdout:
                tail = (tail + [line.rstrip()])[-5:]
                if cf_url is None and "trycloudflare.com" in line:
                    m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
                    if m:
                        cf_url = m.group(0)
                        tries = 0
                        print("\n" + "=" * 60)
                        print(f"⚡ 【Cloudflare トンネル起動完了】: {cf_url}")
                        if ntfy_topic:
                            def republish(p=proc, u=cf_url):
                                # 新しい URL はネットに広まるまで少しかかる。広まる前にパソコンが見に行くと「ない」を覚えてしまい、
                                # 約1分つながらなかった（2026-12-17）。外から見えるのを確かめてから渡す（アプリの立ち上げも待つので最大300秒）
                                t0 = time.time()
                                while time.time() - t0 < 300 and p.poll() is None:
                                    try:
                                        if requests.get(f"{u}/api/tts_status", timeout=5).status_code == 200:
                                            break
                                    except Exception:
                                        pass
                                    time.sleep(2)
                                ok = publish_url_to_ntfy(u, ntfy_topic)
                                print(f"（URL をパソコン側へ自動で受け渡しました。外から見えるまで {time.time() - t0:.0f}秒）" if ok
                                      else "⚠️ URL の受け渡しに失敗しました", flush=True)
                                # ntfy のメッセージは最大12時間保存されるため、長時間起動に備えて定期的に投稿し直す
                                while p.poll() is None:
                                    time.sleep(3 * 3600)
                                    if p.poll() is None:
                                        publish_url_to_ntfy(u, ntfy_topic)
                            threading.Thread(target=republish, daemon=True).start()
                        print("=" * 60 + "\n", flush=True)
            proc.wait()
        except Exception as e:
            print(f"⚠️ Cloudflare 起動エラー: {e}")
        wait = 60 if cf_url is None else 10
        print(f"⚠️ Cloudflare トンネルが{'作れませんでした' if cf_url is None else '切れました'}（{tries}回目）。"
              f"{wait}秒あけて張り直します。最後の出力: {' / '.join(tail)[-300:]}", flush=True)
        if tries >= 30:
            print("⚠️ Cloudflare トンネルを30回続けて作れませんでした。あきらめます", flush=True)
            return
        time.sleep(wait)


EARLY_TUNNEL = os.environ.get("TUNNEL_MODE", "cloudflare").strip().lower() != "ngrok" and os.environ.get("NTFY_TOPIC", "").strip()
if EARLY_TUNNEL:
    threading.Thread(target=cloudflare_tunnel_worker, args=(EARLY_TUNNEL,), daemon=True).start()

WAV2LIP_DIR = "/content/Wav2Lip"
LIVEPORTRAIT_DIR = "/content/LivePortrait"
DRIVE_DIR = "/content/drive/MyDrive/lipsync_avatar"
MOTION_DIR = "/content/motions"
os.makedirs(MOTION_DIR, exist_ok=True)
IDLE_VIDEO_PATH = os.path.join(MOTION_DIR, "idle.mp4")

# ==============================================================================
# 1. 環境チェック & Wav2Lip / LivePortrait のセットアップ
# ==============================================================================
print(f"⏳ [1/4] 環境のチェック中...（{time.time() - T_BOOT:.0f}秒）", flush=True)

# 取ってくるもの（部品・ライブラリ・重み）は同時に進める。1つずつだと約85秒かかっていた（2026-12-17）
W2L_URL = "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth"  # 公式と同じ 436MB
SFD_URL = "https://huggingface.co/camenduru/Wav2Lip/resolve/main/face_detection/detection/sfd/s3fd.pth"
DL_DIR = "/content/_dl"  # Wav2Lip を取り直すときに消されないよう、重みはいったん別の場所へ
os.makedirs(DL_DIR, exist_ok=True)
_bg = []

def _bg_run(cmd):
    _bg.append((cmd, subprocess.Popen(cmd), time.time()))

w2l_ckpt = f"{WAV2LIP_DIR}/checkpoints/wav2lip_gan.pth"
sfd_dir = f"{WAV2LIP_DIR}/face_detection/detection/sfd"
sfd_path = os.path.join(sfd_dir, "s3fd.pth")
need_w2l = not os.path.exists(w2l_ckpt) and not os.path.exists(f"{DRIVE_DIR}/checkpoints/wav2lip_gan.pth")
need_sfd = not os.path.exists(sfd_path) or os.path.getsize(sfd_path) < 1000000
if need_w2l:
    print("📥 Wav2Lip の重み (wav2lip_gan.pth) を Hugging Face から取得中...")
    _bg_run(["wget", "-q", "-O", f"{DL_DIR}/wav2lip_gan.pth", W2L_URL])
if need_sfd:
    print("📥 顔検出モデル (s3fd.pth) を取得中...")
    _bg_run(["wget", "-q", "-O", f"{DL_DIR}/s3fd.pth", SFD_URL])

# (1) Wav2Lip の確認 / (2) LivePortrait の確認（未導入ならクローン）
clones, PIP_PKGS = [], []
if not os.path.exists(os.path.join(WAV2LIP_DIR, "audio.py")):
    print("📥 Wav2Lip をクローン中...")
    subprocess.run(["rm", "-rf", WAV2LIP_DIR], check=False)
    clones.append(subprocess.Popen(["git", "clone", "-q", "https://github.com/Rudrabha/Wav2Lip.git", WAV2LIP_DIR]))
    PIP_PKGS.append("gradio")
if not os.path.exists(os.path.join(LIVEPORTRAIT_DIR, "inference.py")):
    print("📥 LivePortrait をクローン中...")
    clones.append(subprocess.Popen(["git", "clone", "-q", "https://github.com/KwaiVGI/LivePortrait.git", LIVEPORTRAIT_DIR]))

# LivePortrait の依存パッケージ確認
try:
    import tyro
    import onnx
    import onnxruntime
    import pykalman
    import lmdb
except ImportError:
    print("📥 LivePortrait 依存ライブラリ (onnx, onnxruntime, tyro, pykalman 等) をインストール中...")
    PIP_PKGS += ["onnx", "onnxruntime-gpu", "onnxruntime", "tyro", "pykalman", "pyyaml",
                 "albumentations", "lmdb", "ffmpeg-python", "transformers"]

if PIP_PKGS:
    # pip だと約17秒かかって待っていた。uv なら数秒（2026-12-17）。uv が使えなければ今まで通り pip
    _bg_run(["sh", "-c", "pip install -q uv && uv pip install --system -q " + " ".join(PIP_PKGS)
             + " || pip install -q " + " ".join(PIP_PKGS)])

for c in clones:
    if c.wait() != 0:
        raise RuntimeError(f"クローンに失敗しました: {c.args}")

AUDIO_PY = os.path.join(WAV2LIP_DIR, "audio.py")
if os.path.exists(AUDIO_PY):
    subprocess.run([
        "sed", "-i",
        "s/librosa.filters.mel(hp.sample_rate, hp.n_fft/librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft/g",
        AUDIO_PY
    ], check=False)

target_weight = os.path.join(LIVEPORTRAIT_DIR, "pretrained_weights", "liveportrait", "base_models", "appearance_feature_extractor.pth")
if not os.path.exists(target_weight):
    print("📥 LivePortrait の重みファイルを準備中...")
    drive_weights = os.path.join(DRIVE_DIR, "pretrained_weights")
    if os.path.exists(os.path.join(drive_weights, "liveportrait", "base_models", "appearance_feature_extractor.pth")):
        print("📁 Google Drive から LivePortrait の重みを復元中...")
        shutil.copytree(drive_weights, os.path.join(LIVEPORTRAIT_DIR, "pretrained_weights"), dirs_exist_ok=True)
        print("✅ Drive から重みを復元しました")
    else:
        print("📥 Hugging Face から LivePortrait の重みをダウンロード中 (約1.5GB)...")
        try:
            from huggingface_hub import snapshot_download
            # 動物の顔用（liveportrait_animals）は使わないので取らない（2026-12-17）
            snapshot_download(repo_id="KwaiVGI/LivePortrait", local_dir=os.path.join(LIVEPORTRAIT_DIR, "pretrained_weights"),
                              max_workers=16, allow_patterns=["insightface/*", "liveportrait/*"])
            print("✅ LivePortrait 重みダウンロード完了")
            # 次回高速化のために Google Drive にバックアップ（Drive がつながっていない＝ボタンで起動したときは、
            # ただのフォルダに 1.5GB を写すだけで無駄なのでしない。2026-12-17）
            try:
                if not os.path.ismount("/content/drive"):
                    raise RuntimeError("Drive がつながっていません")
                os.makedirs(drive_weights, exist_ok=True)
                shutil.copytree(os.path.join(LIVEPORTRAIT_DIR, "pretrained_weights"), drive_weights, dirs_exist_ok=True)
                print("💾 次回起動高速化のため Google Drive に重みをバックアップしました")
            except Exception as be:
                print(f"⚠️ Drive バックアップスキップ: {be}")
        except Exception as e:
            print(f"❌ LivePortrait 重み取得エラー: {e}")


# (3) 自律モーション生成モジュール (procedural_motion) の準備
print(f"✅ 自律モーション生成モジュール (procedural_motion) 準備完了（外部参照動画は不要です）（{time.time() - T_BOOT:.0f}秒）", flush=True)

# 同時に進めていたものを待つ
_done = {}
while len(_done) < len(_bg):
    for k, (cmd, p, t) in enumerate(_bg):
        if k not in _done and p.poll() is not None:
            _done[k] = time.time() - t
            print(f"{'⚠️ 失敗' if p.returncode else '⏱️ 済み'}（{_done[k]:.0f}秒）: {' '.join(cmd)[:70]}", flush=True)
    time.sleep(0.2)

# (4) Drive からの初期ファイル復元（存在すれば利用）・取ってきた重みを置く
os.makedirs(f"{WAV2LIP_DIR}/checkpoints", exist_ok=True)
os.makedirs(sfd_dir, exist_ok=True)
if not os.path.exists("/content/base_avatar_loop.mp4") and os.path.exists(f"{DRIVE_DIR}/base_avatar_loop.mp4"):
    shutil.copy(f"{DRIVE_DIR}/base_avatar_loop.mp4", "/content/base_avatar_loop.mp4")
if not os.path.exists("/content/base_avatar_cache.npz") and os.path.exists(f"{DRIVE_DIR}/base_avatar_cache.npz"):
    shutil.copy(f"{DRIVE_DIR}/base_avatar_cache.npz", "/content/base_avatar_cache.npz")
if not os.path.exists(w2l_ckpt) and os.path.exists(f"{DRIVE_DIR}/checkpoints/wav2lip_gan.pth"):
    shutil.copy(f"{DRIVE_DIR}/checkpoints/wav2lip_gan.pth", w2l_ckpt)
if need_w2l and os.path.exists(f"{DL_DIR}/wav2lip_gan.pth"):
    shutil.move(f"{DL_DIR}/wav2lip_gan.pth", w2l_ckpt)
if need_sfd and os.path.exists(f"{DL_DIR}/s3fd.pth"):
    shutil.move(f"{DL_DIR}/s3fd.pth", sfd_path)
    for alias in ["s3fd-619a316847.pth", "s3fd-619a316812.pth"]:
        shutil.copy(sfd_path, os.path.join(sfd_dir, alias))

# PyTorch 2.6+ 互換パッチ（weights_only=False）
sfd_file = os.path.join(sfd_dir, "sfd_detector.py")
if os.path.exists(sfd_file):
    with open(sfd_file, "r") as f:
        code = f.read()
    if "weights_only=False" not in code:
        code = code.replace("torch.load(path_to_detector)", "torch.load(path_to_detector, weights_only=False)")
        code = code.replace("model_weights = torch.load(path_to_detector)", "model_weights = torch.load(path_to_detector, weights_only=False)")
        with open(sfd_file, "w") as f:
            f.write(code)
        print("🔧 sfd_detector.py に PyTorch 互換パッチを適用しました")


# ==============================================================================
# 2. ディレクトリ移動 & パス設定
# ==============================================================================
print(f"⚙️ [2/4] ディレクトリ移動 & ライブラリ設定...（{time.time() - T_BOOT:.0f}秒）", flush=True)
os.chdir(WAV2LIP_DIR)
if WAV2LIP_DIR not in sys.path:
    sys.path.insert(0, WAV2LIP_DIR)

import cv2
import torch
import numpy as np
import gradio as gr
import audio


def release_memory():
    """片付けた顔のメモリを OS に返す（返さないと顔を替えるたびにたまり、メモリ不足で止められる。2026-12-14）"""
    gc.collect()
    torch.cuda.empty_cache()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


from models import Wav2Lip

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🖥️ 使用デバイス: {device}")

# ==============================================================================
# 3. モデル読み込み & キャッシュ展開
# ==============================================================================
print(f"🧠 [3/4] モデル読み込み中...（{time.time() - T_BOOT:.0f}秒）", flush=True)
CHECKPOINT_PATH = f"{WAV2LIP_DIR}/checkpoints/wav2lip_gan.pth"

def load_wav2lip_model(path):
    model = Wav2Lip()
    checkpoint = torch.load(path, map_location=device)
    s = checkpoint["state_dict"]
    new_s = {k.replace('module.', ''): v for k, v in s.items()}
    model.load_state_dict(new_s)
    return model.to(device).eval()

model = load_wav2lip_model(CHECKPOINT_PATH)

# キャッシュ展開関数（アバター切替時にも再利用）
cached_frames = []
cached_coords = []
cached_fps = 25.0
gpu_face_tensor = None
img_size = 96
wav2lip_batch_size = 128

def reload_avatar_cache(loop_video_path="/content/base_avatar_loop.mp4", cache_file_path="/content/base_avatar_cache.npz"):
    global cached_frames, cached_coords, cached_fps, gpu_face_tensor
    stream_avatar.update(active=False, job=None)  # 少しずつ伸びる待機ループの途中なら、そちらはもう口パクの元に足さない
    try:  # 別の顔に替わったので、その仕事は止める（GPU を空ける。画面には「替わった」と伝わる）
        if stream_job.get("apply") and stream_job.get("state") == "running":
            stream_job.update(id=stream_job["id"] + 1, state="replaced", detail="別の顔に替わりました")
    except NameError:
        pass  # 起動の途中（stream_job はまだない）
    if not (os.path.exists(loop_video_path) and os.path.exists(cache_file_path)):
        print("ℹ️ キャッシュファイルが未生成です。setup_avatar を実行して生成してください。")
        return False

    # 前の顔を先に片付ける（持ったまま新しい顔を読むと、一時的に顔2つ分のメモリが要り、
    # Colab のメモリ不足でアプリごと止められた。2026-12-14）
    import gc
    cached_frames, cached_coords, gpu_face_tensor = [], [], None
    emotion_cache.clear()
    release_memory()

    cache_data = np.load(cache_file_path)
    cached_coords = cache_data["coords"]
    cached_fps = float(cache_data["fps"])

    cap = cv2.VideoCapture(loop_video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    cached_frames = frames

    gpu_face_tensor = precompute_face_tensor(cached_frames, cached_coords)
    emotion_cache.clear()  # 別アバターの感情ループが残らないように（必要なら load_emotion_caches で読み直す）
    print(f"✅ アバターキャッシュ展開完了 ({len(cached_frames)} フレーム, FPS: {cached_fps})")
    return True

def precompute_face_tensor(frames, coords):
    """Wav2Lip 入力用の顔切り抜き（下半分マスク＋参照）を全フレーム分 GPU に展開。
    途中の値は float32 で1コマずつ入れ物に入れる（float64 の一覧にまとめると1本で約0.7GB 使い、メモリ不足の元だった）"""
    out = torch.empty((len(frames), 6, img_size, img_size), dtype=torch.float32)
    for i, (f, (y1, y2, x1, x2)) in enumerate(zip(frames, coords)):
        face_crop = cv2.resize(f[y1:y2, x1:x2], (img_size, img_size))
        face_crop_masked = face_crop.copy()
        face_crop_masked[img_size // 2 :] = 0
        combined = np.concatenate((face_crop_masked, face_crop), axis=2).transpose(2, 0, 1).astype(np.float32) / 255.0
        out[i] = torch.from_numpy(combined)
    return out.to(device)

# ------------------------------------------------------------------------------
# 感情ループ: 頭の動き・まばたきは通常ループと完全に同じで、表情だけが違うループ
#   → コマ番号をそのまま共有でき、感情が切り替わっても頭の位置は飛ばず表情だけが変わる。
#   顔座標は通常ループのものを流用（頭の位置が同じため）。
# ------------------------------------------------------------------------------
import json
EMOTION_NAMES = ("happy", "calm", "sad")
# 目を細める等も表情キーポイント（expression の eyes）で指定する（eye_open は目の調整機能を使う場合のみ有効）
# 値は 2026-10-03 に試し撮り（/api/expression_preview）で調整したもの
DEFAULT_EMOTION_PRESETS = {
    "happy": {"expression": {"smile": 0.9, "eyebrow": 3.0, "eyes": -3.0}},   # 笑顔＋目を少し細める
    "calm": {"expression": {"smile": 0.4, "eyes": -2.0}},                    # 控えめな微笑み
    "sad": {"expression": {"smile": -0.45, "eyebrow": -8.0, "eyes": -6.0}},  # 伏し目＋口角を少し下げる（強いとすねた顔に見える）
}
EMOTION_PRESETS_FILE = f"{DRIVE_DIR}/emotion_presets.json"
emotion_presets = dict(DEFAULT_EMOTION_PRESETS)
try:
    if os.path.exists(EMOTION_PRESETS_FILE):
        emotion_presets.update(json.load(open(EMOTION_PRESETS_FILE, encoding="utf-8")))
except Exception as e:
    print(f"⚠️ 感情プリセットの読み込みをスキップ: {e}")
emotion_cache = {}  # emotion -> {"frames": [...], "gpu": tensor}
# 少しずつ伸びる待機ループを、今のアバター（口パクの元）として使っている途中か。active の間は
# cached_frames・表情のコマが描けるたびに増え、口パクは描き終わったコマだけを使う（avail_frames）
stream_avatar = {"active": False}

def emotion_loop_path(emo):
    return f"/content/base_avatar_loop_{emo}.mp4"

def read_video_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames

def load_emotion_caches(use_drive=True):
    """保存済みの感情ループ（/content か Drive）を読み込む。通常ループとコマ数が違うもの（古いアバター用）は無視。
    use_drive=False: /content のものだけ（手元のアプリから顔を受け取ったとき。Drive には前の顔の表情がある）"""
    for emo in EMOTION_NAMES:
        path = emotion_loop_path(emo)
        drive_path = f"{DRIVE_DIR}/base_avatar_loop_{emo}.mp4"
        if use_drive and not os.path.exists(path) and os.path.exists(drive_path):
            shutil.copy(drive_path, path)
        if not os.path.exists(path):
            continue
        frames = read_video_frames(path)
        if len(frames) != len(cached_frames) or len(cached_frames) == 0:
            print(f"ℹ️ 感情ループ [{emo}] は現在のアバターと一致しないため使いません")
            continue
        emotion_cache[emo] = {"frames": frames, "gpu": precompute_face_tensor(frames, cached_coords)}
    if emotion_cache:
        print(f"✅ 感情ループ展開完了: {', '.join(sorted(emotion_cache))}")

def load_emotion_caches_bg():
    """/content の表情のループを1つずつ開いて、できたものから使う（会話を止めないよう、GPU の順番は入れるときだけ取る）"""
    t0, base = time.time(), cached_frames
    for emo in EMOTION_NAMES:
        path = emotion_loop_path(emo)
        if not os.path.exists(path):
            continue
        frames = read_video_frames(path)
        if base is not cached_frames:  # 開いている間に別の顔に替わった
            print("ℹ️ 表情を開いている間に顔が替わったので、やめます", flush=True)
            return
        if len(frames) != len(cached_frames) or len(cached_frames) == 0:
            print(f"ℹ️ 感情ループ [{emo}] は現在のアバターと一致しないため使いません")
            continue
        gpu = precompute_face_tensor(frames, cached_coords)
        with gpu_lock:
            if base is not cached_frames:
                return
            emotion_cache[emo] = {"frames": frames, "gpu": gpu}
    print(f"✅ 感情ループ展開完了: {', '.join(sorted(emotion_cache))}（{time.time() - t0:.0f}秒）", flush=True)


def build_emotion_loops(face_img_path, emotions=EMOTION_NAMES, progress=None):
    """現在のアバター写真から感情ループを生成（1つあたり LivePortrait 数分）"""
    for n, emo in enumerate(emotions, 1):
        if progress:
            progress(f"感情ループ生成中 {n}/{len(emotions)} ({emo})")
        # 作り直す表情の前の版を GPU から外してから作る（前の版を載せたままだと LivePortrait がメモリ不足で止まる。2026-12-12）
        with gpu_lock:
            emotion_cache.pop(emo, None)
        torch.cuda.empty_cache()
        preset = emotion_presets[emo]
        frames, fps = render_idle_loop_frames(face_img_path, expression=preset.get("expression"),
                                              eye_open=preset.get("eye_open", 1.0), tag=emo)
        if len(frames) != len(cached_frames):
            raise RuntimeError(f"感情ループ [{emo}] のコマ数 {len(frames)} が通常ループ {len(cached_frames)} と一致しません")
        h, w = frames[0].shape[:2]
        out = cv2.VideoWriter(emotion_loop_path(emo), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        for f in frames:
            out.write(f)
        out.release()
        try:
            shutil.copy(emotion_loop_path(emo), f"{DRIVE_DIR}/base_avatar_loop_{emo}.mp4")
        except Exception:
            pass
        gpu = precompute_face_tensor(frames, cached_coords)
        with gpu_lock:
            emotion_cache[emo] = {"frames": frames, "gpu": gpu}
        print(f"✅ 感情ループ [{emo}] 準備完了", flush=True)

# 既存キャッシュがあれば展開。手元のアプリが起動のときに顔を送ってきた（avatar_boot.json がある）ときは、
# 読み終わるまで立ち上げを止めないよう、あとで後ろで開く（boot_face。2026-12-17）
BOOT_FACE = os.path.exists("/content/avatar_boot.json") and os.path.exists("/content/base_avatar_loop.mp4")
if not BOOT_FACE:
    reload_avatar_cache()
    load_emotion_caches()

# ==============================================================================
# 4. アバター自動生成・切り替え関数 (setup_avatar)
# ==============================================================================
IDLE_LOOP_SEC = 8.0 if device == 'cpu' else 32.0  # 8 の倍数秒: 全周期が揃い、順再生で継ぎ目のないループになる
IDLE_LOOP_PAD = 25  # 前後1秒の余白（LivePortrait の平滑化の端の影響を切り落とす）

# LivePortrait の --flag_eye_retargeting は相対モーション時に「元画像＋目の変化」だけを使い、
# テンプレートの頭の動き・呼吸・表情をすべて捨てる。既定ではオフにして、まばたきは表情キーポイントで作る。
# 値は試し撮りで調整できるよう Drive の motion_settings.json で上書き可能
MOTION_SETTINGS_FILE = "/content/drive/MyDrive/lipsync_avatar/motion_settings.json"
motion_settings = {"eye_retargeting": False, "blink_eyes": -20.0}
try:
    if os.path.exists(MOTION_SETTINGS_FILE):
        import json as _json
        motion_settings.update(_json.load(open(MOTION_SETTINGS_FILE, encoding="utf-8")))
except Exception as e:
    print(f"⚠️ モーション設定の読み込みをスキップ: {e}")

def render_idle_loop_frames(face_img_path, expression=None, eye_open=1.0, tag="idle", duration=None):
    """待機モーション（＋任意の表情）を LivePortrait で動画化し、余白を除いたループのフレーム列と fps を返す。
    expression 以外（頭の動き・まばたき）は常に同じなので、表情違いのループ同士はコマ単位で頭の位置が一致する"""
    try:
        from procedural_motion import save_procedural_motion_template
    except ImportError:
        sys.path.append("/content/memorial-api")
        from procedural_motion import save_procedural_motion_template

    duration = duration or IDLE_LOOP_SEC
    pkl = f"/content/procedural_{tag}.pkl"
    use_retarget = bool(motion_settings.get("eye_retargeting"))
    save_procedural_motion_template(pkl, motion_type="idle", duration_sec=duration, fps=25,
                                    wrap_pad_frames=IDLE_LOOP_PAD, expression=expression, eye_open=eye_open,
                                    blink_eyes=None if use_retarget else motion_settings.get("blink_eyes", -20.0))

    lp_output_dir = os.path.join(LIVEPORTRAIT_DIR, "animations")
    os.makedirs(lp_output_dir, exist_ok=True)
    lp_cmd = [
        sys.executable, "inference.py",
        "-s", face_img_path,
        "-d", pkl,
        "--flag_relative_motion",
        "--flag_do_crop",
        "--driving_option", "expression-friendly",
    ]
    if use_retarget:
        lp_cmd.append("--flag_eye_retargeting")
    if device == 'cpu':
        lp_cmd.append("--flag_force_cpu")
        print("⚠️ CPUモードのため LivePortrait に --flag_force_cpu を適用します", flush=True)

    t0 = time.time()
    proc = subprocess.Popen(lp_cmd, cwd=LIVEPORTRAIT_DIR, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    output_lines = [line for line in proc.stdout]
    proc.wait()
    if proc.returncode != 0:
        full_err = "".join(output_lines[-20:])
        print(f"❌ LivePortrait 実行エラー:\n{full_err}")
        raise RuntimeError(f"LivePortraitエラー: {full_err}")

    # 出力名は「<元画像名>--<テンプレート名>.mp4」（並べて表示する *_concat.mp4 は除外）
    stem = os.path.splitext(os.path.basename(face_img_path))[0]
    out_mp4 = os.path.join(lp_output_dir, f"{stem}--procedural_{tag}.mp4")
    if not os.path.exists(out_mp4):
        cands = [os.path.join(lp_output_dir, f) for f in os.listdir(lp_output_dir)
                 if f.endswith(".mp4") and "concat" not in f]
        if not cands:
            raise RuntimeError("LivePortrait の動画生成結果 (.mp4) が見つかりませんでした。")
        out_mp4 = max(cands, key=os.path.getmtime)

    cap = cv2.VideoCapture(out_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError("LivePortrait動画の読み込みに失敗しました。")

    expected = int(duration * 25)
    if len(frames) >= expected + 2 * IDLE_LOOP_PAD:
        frames = frames[IDLE_LOOP_PAD:IDLE_LOOP_PAD + expected]
    print(f"✅ LivePortrait 生成完了 [{tag}] ({len(frames)} フレーム, {time.time() - t0:.0f}秒)", flush=True)
    return frames, fps

def setup_avatar(face_img_path):
    """
    静止画1枚から LivePortrait で待機ループ動画と顔座標キャッシュを全自動生成し、
    メモリ内のモデルキャッシュを即座に更新。ブラウザ待機用の avatar_idle.mp4 を返します。
    """
    t_start = time.time()
    print(f"\n🎨 [アバター自動セットアップ開始] 入力画像: {face_img_path}")

    try:
        if not os.path.exists(face_img_path):
            raise FileNotFoundError(f"入力顔画像が見つかりません: {face_img_path}")

        # 1. 外部動画不要！数式アルゴリズムから自律モーションテンプレートを作り LivePortrait で動画化
        print("🧠 [1/4] 数式アルゴリズムから自律待機モーション（呼吸・ゆらぎ・まばたき）を生成中...", flush=True)
        raw_frames, fps = render_idle_loop_frames(face_img_path)
        BASE_LOOP_VIDEO = "/content/base_avatar_loop.mp4"
        height, width = raw_frames[0].shape[:2]
        total_frames = len(raw_frames)
        print(f"🚀 [2/4] {total_frames / fps:.0f}秒のループ動画を作成中 ({total_frames}フレーム)...", flush=True)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(BASE_LOOP_VIDEO, fourcc, fps, (width, height))
        loop_frames = []
        for f in raw_frames:
            out.write(f)
            loop_frames.append(f)
        out.release()

        # 3. Wav2Lipの顔検出器で全フレームの顔座標をキャッシュ
        print(f"🚀 [3/4] 顔座標を計算・キャッシュ中 (全 {len(loop_frames)} フレーム)...", flush=True)
        import face_detection
        detector = face_detection.FaceAlignment(
            face_detection.LandmarksType._2D,
            flip_input=False,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )

        batch_size = 32
        coords = []
        pads = [0, 10, 0, 0]

        for i in range(0, len(loop_frames), batch_size):
            cur_end = min(i + batch_size, len(loop_frames))
            print(f"   🔍 顔検出進捗: {cur_end}/{len(loop_frames)} フレーム...", flush=True)
            batch_f = loop_frames[i:i + batch_size]
            preds = detector.get_detections_for_batch(np.array(batch_f))
            for j, det in enumerate(preds):
                if det is None:
                    coords.append(coords[-1] if coords else [0, height, 0, width])
                    continue
                s = det
                y1 = max(0, s[1] - pads[0])
                y2 = min(height, s[3] + pads[1])
                x1 = max(0, s[0] - pads[2])
                x2 = min(width, s[2] + pads[3])
                coords.append([int(y1), int(y2), int(x1), int(x2)])

        # face_detection は読み込み時に cudnn.benchmark をオンにする。オンのままだと、口パクで入力のコマ数が
        # 変わるたびに計算方法を探し直し、モデル計算が 0.05秒→0.5〜0.8秒に遅くなる（声のかたまりは毎回長さが違う）。
        # 顔検出が終わったらオフに戻す（2026-12-04 計測）
        del detector
        torch.backends.cudnn.benchmark = False

        CACHE_FILE = "/content/base_avatar_cache.npz"
        np.savez_compressed(CACHE_FILE, coords=np.array(coords), fps=fps)

        # 4. メモリ内キャッシュを即座に再読み込み
        print("🚀 [4/4] サーバーメモリのキャッシュを最新アバターに更新...", flush=True)
        with gpu_lock:  # 会話の口パク合成中にキャッシュを差し替えないよう、合成の合間に切り替える
            reload_avatar_cache(BASE_LOOP_VIDEO, CACHE_FILE)

        # 5. ブラウザ待機用の avatar_idle.mp4 を口パク動画と同じ画質で生成（切り替え時の見た目を一致させる）
        avatar_idle_path = make_idle_video("/content/avatar_idle.mp4")

        # 前のアバターの感情ループは新しい顔と合わないので片付ける（Drive 側は *_prev へ退避）
        for emo in EMOTION_NAMES:
            if os.path.exists(emotion_loop_path(emo)):
                os.remove(emotion_loop_path(emo))

        # Google Drive にもバックアップ保存（前のアバターは *_prev として1世代残す）
        try:
            emo_names = [f"base_avatar_loop_{emo}.mp4" for emo in EMOTION_NAMES]
            for name in ["base_avatar_loop.mp4", "base_avatar_cache.npz", "avatar_idle.mp4"] + emo_names:
                src = f"{DRIVE_DIR}/{name}"
                if os.path.exists(src):
                    base, ext = os.path.splitext(src)
                    shutil.copy(src, f"{base}_prev{ext}")
                    if name in emo_names:
                        os.remove(src)
            shutil.copy(BASE_LOOP_VIDEO, f"{DRIVE_DIR}/base_avatar_loop.mp4")
            shutil.copy(CACHE_FILE, f"{DRIVE_DIR}/base_avatar_cache.npz")
            shutil.copy(avatar_idle_path, f"{DRIVE_DIR}/avatar_idle.mp4")
        except Exception:
            pass

        print(f"✨ アバターセットアップ完了！ (所要時間: {time.time() - t_start:.2f}秒)\n")
        return avatar_idle_path
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n❌ [アバターセットアップ失敗]: {e}\n")
        raise gr.Error(f"Colabアバター生成エラー: {e}")


# ==============================================================================
# 5. 高速対話推論関数 (fast_process_pipeline)
# ==============================================================================
TALK_MAX_DIM = 400  # 口パク動画・待機動画の長辺（両者を同じ見た目にするため共通）

def encode_frames_to_mp4(frames, out_path, audio_path=None, shortest=True):
    """フレーム列を FFmpeg の標準入力へ流し込み mp4 化（口パク動画と待機動画で同じ画質設定を使う）"""
    orig_h, orig_w, _ = frames[0].shape
    scale = min(TALK_MAX_DIM / max(orig_h, orig_w), 1.0)
    target_w = int(orig_w * scale) // 2 * 2
    target_h = int(orig_h * scale) // 2 * 2

    if os.path.exists(out_path):
        os.remove(out_path)

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{target_w}x{target_h}",
        "-pix_fmt", "bgr24",
        "-r", str(cached_fps),
        "-i", "-",
    ]
    if audio_path:
        ffmpeg_cmd += ["-i", audio_path]
    ffmpeg_cmd += [
        "-c:v", "libx264",
        # Cloudflare の無料トンネルは受信が遅い（秒速30〜40KB程度）ため、動画を軽くして受け取り時間を縮める。
        # veryfast + crf30 + 音声48kbpsモノラルで従来比 約35%小さく、画質の差はほぼ分からない（2026-10-03 計測）
        "-preset", "veryfast",
        "-tune", "zerolatency",
        "-crf", "30",
        "-pix_fmt", "yuv420p",
    ]
    if audio_path:
        ffmpeg_cmd += ["-c:a", "aac", "-b:a", "48k", "-ac", "1", "-map", "0:v:0", "-map", "1:a:0"]
        if shortest:  # exact（コマ数＝声の長さ）のときは音を切らない
            ffmpeg_cmd += ["-shortest"]
    ffmpeg_cmd.append(out_path)

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for frame in frames:
        if scale < 1.0:
            frame = cv2.resize(frame, (target_w, target_h))
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    return target_w, target_h

def make_idle_video(out_path="/content/idle_for_browser.mp4", emotion=None):
    """口パク合成の元になっているループ動画を、口パク動画と同じ画質で書き出す（ブラウザの待機動画用）。
    emotion を指定するとその感情ループ（返事の後に感情の顔から通常の顔へゆっくり戻す演出に使う）"""
    if len(cached_frames) == 0:
        raise RuntimeError("アバターがセットアップされていません。")
    frames = emotion_cache[emotion]["frames"] if emotion else cached_frames
    encode_frames_to_mp4(frames, out_path)
    return out_path

_mouth_mask_cache = {}
# 口の絵（Wav2Lip は 96px）を顔の大きさに引き伸ばすとぼやける。引き伸ばしを LANCZOS にし、輪郭を少し強める量（0 で今まで通り）
MOUTH_SHARPEN = float(os.environ.get("MOUTH_SHARPEN", "0"))

def upscale_mouth(p, w, h):
    if MOUTH_SHARPEN <= 0:
        return cv2.resize(p, (w, h))
    p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(p, (0, 0), sigmaX=max(w / 96.0 * 0.8, 1.0))
    return cv2.addWeighted(p, 1.0 + MOUTH_SHARPEN, blur, -MOUTH_SHARPEN, 0)

def mouth_blend_mask(h, w):
    """顔ボックス内で口まわりだけを 1、目元より上を 0 とし、境目と左右・下端をぼかしたマスク (h, w, 1)"""
    key = (h, w)
    if key not in _mouth_mask_cache:
        m = np.zeros((h, w), np.float32)
        m[int(h * 0.55):, :] = 1.0  # 鼻の下あたりから下（Wav2Lip が生成するのは顔の下半分）
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=max(w * 0.06, 1), sigmaY=max(h * 0.06, 1))
        # ボックスの左右・下端は元の顔へ徐々に戻して貼り付けの継ぎ目を消す
        xs = np.minimum(np.arange(w), np.arange(w)[::-1]) / max(w * 0.08, 1)
        ys = np.arange(h)[::-1] / max(h * 0.04, 1)
        m *= np.clip(xs, 0, 1)[None, :] * np.clip(ys, 0, 1)[:, None]
        _mouth_mask_cache[key] = m[..., None]
    return _mouth_mask_cache[key]

def count_video_frames(audio_path, exact=False):
    """fast_process_pipeline がこの音声から作る動画のコマ数（区間をつなぐ開始コマの計算用。下と同じ数え方）"""
    if exact:
        return max(1, int(round(len(audio.load_wav(audio_path, 16000)) * cached_fps / 16000)))
    mel_len = max(audio.melspectrogram(audio.load_wav(audio_path, 16000)).shape[1], 16)
    mel_idx_multiplier = 80.0 / cached_fps
    i = 0
    while int(i * mel_idx_multiplier) + 16 <= mel_len:
        i += 1
    return i + 1

def avail_frames(emotion=None):
    """口パクに使えるコマ数。少しずつ伸びる待機ループ（stream）の途中は、描き終わったコマだけ（表情も同じ数まで）"""
    n = len(cached_frames)
    if stream_avatar["active"]:
        # 写真のまま話している間は表情のコマがまだない（表情なしで口パク）
        n = min([n] + [len(emotion_cache[e]["frames"]) for e in EMOTION_NAMES
                       if e in emotion_cache and len(emotion_cache[e]["frames"]) > 0])
    return n

def frame_mapper(n, idle_mode=""):
    """待機の再生位置 p（コマ、伸び続ける数）→ 使うコマの番号。
    idle_mode = "pp": 0..n-1 を行って戻る（画面がまだ伸びている途中）/ それ以外: 前に進むだけのループ"""
    if idle_mode == "pp":
        if n < 2:
            return lambda p: 0
        period = 2 * (n - 1)
        def f(p):
            q = int(p) % period
            return q if q < n else period - q
        return f
    return lambda p: int(p) % n

def fast_process_pipeline(face_img_path, audio_path, start_frame=0, out_path="/content/final_synced_output.mp4", emotion=None, ramp_in=0, exact=False, mux_audio=True, idle_n=0, idle_mode=""):
    """start_frame: ループ動画の何コマ目から合成を始めるか（区間をまたいで頭の動きを連続させる）
    emotion: 感情ループ（happy / calm / sad）を土台にする。未生成なら通常ループ
    ramp_in: 先頭の何コマで通常の顔から感情の顔へ徐々に移すか（返事の最初の区間で使い、表情の急変を防ぐ）
    exact: コマ数を声の長さちょうど（1コマ 1/fps 秒）にして、音を1つも切らない。
           ふつうの数え方だと最後の約0.13秒ぶんのコマが作られず、-shortest で声の最後が切れる。
           文の途中で区切る声のかたまり（案A）では、つなぎ目ごとに声が欠けて聞こえるため（2026-12-04）
    mux_audio: False なら声なしの動画を作る（口パクは Live の声で作り、変換した声はあとで合わせるとき。vc_live.py）
    idle_n, idle_mode: 画面の待機がいま使っているコマ数と再生のしかた（少しずつ伸びる待機ループのとき。
           画面はまだ届いていないコマを持たないので、その数の範囲で口パクを作る。2026-12-14）"""
    t_start = time.time()

    if gpu_face_tensor is None or len(cached_frames) == 0:
        raise RuntimeError("アバターがセットアップされていません。まずアバター画像をセットアップしてください。")
    emo = emotion_cache.get(emotion) if emotion else None
    if emo is not None and len(emo["frames"]) == 0:
        emo = None  # 表情のコマがまだ1つも描けていない
    src_frames = emo["frames"] if emo else cached_frames
    src_tensor = emo["gpu"] if emo else gpu_face_tensor

    wav = audio.load_wav(audio_path, 16000)
    mel = audio.melspectrogram(wav)
    if mel.shape[1] < 16:
        mel = np.pad(mel, ((0, 0), (0, 16 - mel.shape[1])), mode='constant')

    mel_chunks = []
    mel_idx_multiplier = 80.0 / cached_fps
    if exact:
        last = mel.shape[1] - 16
        for k in range(count_video_frames(audio_path, exact=True)):
            start_idx = min(int(k * mel_idx_multiplier), last)
            mel_chunks.append(mel[:, start_idx : start_idx + 16])
    else:
        i = 0
        while True:
            start_idx = int(i * mel_idx_multiplier)
            if start_idx + 16 > len(mel[0]):
                mel_chunks.append(mel[:, len(mel[0]) - 16:])
                break
            mel_chunks.append(mel[:, start_idx : start_idx + 16])
            i += 1

    num_frames = len(mel_chunks)
    total_cached = avail_frames()
    if idle_n > 0:
        total_cached = max(1, min(total_cached, int(idle_n)))
    fidx = frame_mapper(total_cached, idle_mode)
    start_frame = int(start_frame)
    full_frames = [src_frames[fidx(start_frame + idx)].copy() for idx in range(num_frames)]
    if emo and ramp_in > 0:
        # 頭の位置は通常ループと一致しているので、コマごとの重ね合わせで表情だけがなめらかに移る
        for idx in range(min(ramp_in, num_frames)):
            a = (idx + 1) / (ramp_in + 1)
            a = a * a * (3 - 2 * a)  # smoothstep（動き始めと終わりをゆっくり）
            neutral = cached_frames[fidx(start_frame + idx)]
            full_frames[idx] = cv2.addWeighted(neutral, 1.0 - a, full_frames[idx], a, 0)
    coords = [cached_coords[fidx(start_frame + idx)] for idx in range(num_frames)]

    t_gpu = time.time()
    t_fwd = t_cpu = t_blend = 0.0  # 推論の内訳（モデル計算・GPU→CPU・顔への貼り付け）
    for i in range(0, num_frames, wav2lip_batch_size):
        batch_mels = mel_chunks[i:i + wav2lip_batch_size]
        batch_c = coords[i:i + wav2lip_batch_size]
        cur_batch_len = len(batch_mels)

        indices = [fidx(start_frame + i + k) for k in range(cur_batch_len)]
        img_tensor = src_tensor[indices]
        mel_tensor = torch.FloatTensor(np.array(batch_mels)).unsqueeze(1).to(device)

        _t = time.time()
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                pred = model(mel_tensor, img_tensor)
        if device == 'cuda':
            torch.cuda.synchronize()
        t_fwd += time.time() - _t

        _t = time.time()
        pred = pred.float().cpu().numpy().transpose(0, 2, 3, 1) * 255.0
        t_cpu += time.time() - _t
        _t = time.time()

        for j, (p, (y1, y2, x1, x2)) in enumerate(zip(pred, batch_c)):
            idx = i + j
            p = upscale_mouth(p.astype(np.uint8), x2 - x1, y2 - y1)
            # 顔全体を貼ると 96px 由来のボケで目元まで変わるため、口まわり（下半分）だけをなじませて合成
            m = mouth_blend_mask(y2 - y1, x2 - x1)
            orig = full_frames[idx][y1:y2, x1:x2].astype(np.float32)
            full_frames[idx][y1:y2, x1:x2] = (p.astype(np.float32) * m + orig * (1.0 - m)).astype(np.uint8)
        t_blend += time.time() - _t

    gpu_sec = time.time() - t_gpu
    print(f"⚡ 推論の内訳: 準備 {t_gpu - t_start:.2f}秒 | モデル {t_fwd:.2f}秒 | GPU→CPU {t_cpu:.2f}秒 | 貼り付け {t_blend:.2f}秒 ({num_frames}コマ)")

    t_enc = time.time()
    final_mp4 = out_path
    target_w, target_h = encode_frames_to_mp4(full_frames, final_mp4, audio_path if mux_audio else None, shortest=not exact)
    enc_sec = time.time() - t_enc

    print(f"⚡ 推論: {gpu_sec:.2f}秒 | エンコード: {enc_sec:.2f}秒 ({target_w}x{target_h}) | 合計: {time.time() - t_start:.2f}秒")
    return final_mp4

# ==============================================================================
# 5.5. ウォームアップ（初回リクエストだけ librosa/CUDA の初期化で十数秒かかるのを起動時に済ませる）
# ==============================================================================
lips_warm = [False]  # 口パクの慣らしが済んだか。済むまでは手元のアプリに「使える」と言わない（最初の1回が77秒かかった。2026-12-17）

def warmup_pipeline():
    import wave
    warm_wav = "/content/warmup.wav"
    sr = 16000
    noise = (np.random.randn(int(sr * 1.5)) * 300).astype(np.int16)
    with wave.open(warm_wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(noise.tobytes())
    t0 = time.time()
    fast_process_pipeline(None, warm_wav)
    lips_warm[0] = True
    print(f"🔥 ウォームアップ完了 ({time.time() - t0:.2f}秒) - 初回の会話から高速に応答します", flush=True)

def warmup_after_avatar():
    """起動したときに顔がなかった（ボタンで起動した Colab）と、口パクの慣らし運転がされない。
    最初の返事の口パクが遅れ、待っている声の変換が時間切れになって読み上げの声で話した（2026-12-13）。顔が来たら慣らす"""
    try:
        with gpu_lock:
            warmup_pipeline()
    except Exception as e:
        print(f"⚠️ ウォームアップスキップ: {e}", flush=True)

if gpu_face_tensor is not None:
    try:
        warmup_pipeline()
    except Exception as e:
        print(f"⚠️ ウォームアップスキップ: {e}")
elif not BOOT_FACE:  # 顔が来るのを待つとき（顔を起動のときにもらったときは boot_face の慣らしに含まれる）
    def warmup_audio():
        """顔がまだないときも、声の読み込みと口の形の計算の最初の1回（約20秒）だけは先に済ませておく。
        顔が届いてからの慣らしが短くなり、早く話し始められる（2026-12-17）"""
        try:
            import wave
            t0 = time.time()
            p = "/content/warmup_audio.wav"
            with wave.open(p, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes((np.random.randn(24000) * 300).astype(np.int16).tobytes())
            audio.melspectrogram(audio.load_wav(p, 16000))
            print(f"🔥 声の読み込みの慣らし完了 ({time.time() - t0:.2f}秒)", flush=True)
        except Exception as e:
            print(f"⚠️ 声の読み込みの慣らしをスキップ: {e}", flush=True)
    import threading
    threading.Thread(target=warmup_audio, daemon=True).start()

# ==============================================================================
# 6. Gradio サーバー起動
# ==============================================================================
def _preload_streamer():
    """写真を選んだときにすぐ動き始められるよう、顔を動かすモデルを先に読み込んでおく（約15秒、裏で）"""
    try:
        time.sleep(5)
        with gpu_lock:
            get_streamer()
        print("✅ 顔を少しずつ動かす準備完了（LivePortrait を読み込みました）", flush=True)
    except Exception as e:
        print(f"⚠️ 顔を動かすモデルの先読みをスキップ: {e}", flush=True)

print(f"🚀 [4/4] Gradio サーバー起動中...（{time.time() - T_BOOT:.0f}秒）", flush=True)
with gr.Blocks() as demo:
    # 1. 対話動画生成 API
    with gr.Row():
        face_in = gr.Image(type="filepath", label="顔画像")
        audio_in = gr.Audio(type="filepath", label="音声")
        video_out = gr.Video(label="出力動画")
        btn_talk = gr.Button("対話生成")
        btn_talk.click(
            fn=fast_process_pipeline,
            inputs=[face_in, audio_in],
            outputs=video_out,
            api_name="process_pipeline"
        )

    # 2. アバター初期化・切替 API
    with gr.Row():
        avatar_img_in = gr.Image(type="filepath", label="新規アバター顔写真")
        avatar_video_out = gr.Video(label="生成された待機動画")
        btn_setup = gr.Button("アバター切替")
        btn_setup.click(
            fn=setup_avatar,
            inputs=[avatar_img_in],
            outputs=avatar_video_out,
            api_name="setup_avatar"
        )

# ==============================================================================
# 6.2. AivisSpeech Engine を Colab GPU で起動（音声合成もGPU化し、ローカルCPUの約1.5秒を短縮）
#      失敗してもサーバー本体には影響せず、ローカル側は従来どおり自前の AivisSpeech を使う
# ==============================================================================
import glob
import threading
import requests

AIVIS_DIR = "/content/AivisSpeech-Engine"
AIVIS_PORT = 10101
AIVIS_LOCAL_URL = f"http://127.0.0.1:{AIVIS_PORT}"
AIVIS_LOG = "/content/aivis_engine.log"
# ローカルで使っているモデル（まお。スピーカーID 888753760 = まお・ノーマル）。AivisHub から直接ダウンロードする
AIVIS_MODEL_UUIDS = os.environ.get("AIVIS_MODEL_UUIDS", "a59cb814-0083-4369-8542-f51a29e72af7").split(",")
AIVIS_WARM_SPEAKER = int(os.environ.get("AIVIS_WARM_SPEAKER", "888753760"))
aivis_state = {"ready": False, "detail": "未起動", "warm_synth_sec": None}

def aivis_setup_worker():
    # インストールは優先度を下げる（GPU 機の CPU は2つ。口パクの準備と取り合って、話し始めるのが遅れていた。2026-12-17）
    def step(msg):
        aivis_state["detail"] = msg
        print(f"🗣️ [GPU音声合成] {msg}", flush=True)
    try:
        t0 = time.time()
        step("uv をインストール中...")
        subprocess.run(["nice", "-n", "15", "pip", "install", "-q", "uv"], check=True)
        if not os.path.exists(AIVIS_DIR):
            step("AivisSpeech Engine を取得中...")
            subprocess.run(["nice", "-n", "15", "git", "clone", "-q", "--depth", "1",
                            "https://github.com/Aivis-Project/AivisSpeech-Engine.git", AIVIS_DIR], check=True)
        step("依存ライブラリをインストール中（Python 3.11 環境を作成）...")
        subprocess.run(["nice", "-n", "15", "uv", "sync", "--no-default-groups", "-q"], cwd=AIVIS_DIR, check=True)
        # AivisSpeech が Python 3.13 になり、GPUtil が使う distutils が無くて起動しない → setuptools の代わりを入れる
        subprocess.run(["nice", "-n", "15", "uv", "pip", "install", "-q", "--python", os.path.join(AIVIS_DIR, ".venv/bin/python"), "setuptools"],
                       cwd=AIVIS_DIR, check=True)

        # モデル配置（ソース実行時の保存先は AivisSpeech-Engine-Dev）
        model_dir = os.path.expanduser("~/.local/share/AivisSpeech-Engine-Dev/Models")
        os.makedirs(model_dir, exist_ok=True)
        for uuid in AIVIS_MODEL_UUIDS:
            dest = os.path.join(model_dir, f"{uuid.strip()}.aivmx")
            if not os.path.exists(dest):
                step(f"音声モデルをダウンロード中 ({uuid.strip()[:8]})...")
                subprocess.run(["nice", "-n", "15", "curl", "-sL", "-o", dest,
                                f"https://api.aivis-project.com/v1/aivm-models/{uuid.strip()}/download?model_type=AIVMX"], check=True)

        # onnxruntime-gpu が CUDA/cuDNN を見つけられるよう、Colab の torch 同梱 NVIDIA ライブラリを渡す
        env = os.environ.copy()
        nv_libs = glob.glob("/usr/local/lib/python3*/dist-packages/nvidia/*/lib")
        env["LD_LIBRARY_PATH"] = ":".join(nv_libs + [env.get("LD_LIBRARY_PATH", "")])
        step("エンジン起動中（初回は BERT モデル約650MBのダウンロードあり）...")
        log = open(AIVIS_LOG, "w")
        subprocess.Popen([os.path.join(AIVIS_DIR, ".venv/bin/python"), "run.py", "--use_gpu",
                          "--host", "127.0.0.1", "--port", str(AIVIS_PORT)],
                         cwd=AIVIS_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)

        for _ in range(300):
            try:
                if requests.get(f"{AIVIS_LOCAL_URL}/version", timeout=2).ok:
                    break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise RuntimeError(f"エンジンが起動しませんでした（ログ: {AIVIS_LOG}）")

        # ウォームアップ（初回合成はモデル読み込みを含むため2回測る）
        for _ in range(2):
            ts = time.time()
            aivis_synthesize("こんにちは、よろしくね。", AIVIS_WARM_SPEAKER)
            warm = time.time() - ts
        aivis_state["warm_synth_sec"] = round(warm, 3)
        aivis_state["ready"] = True
        step(f"準備完了（起動 {time.time() - t0:.0f}秒, 合成 {warm:.2f}秒/文）")
    except Exception as e:
        aivis_state["ready"] = False
        step(f"起動失敗（ローカルのCPU合成を使います）: {e}")

def aivis_synthesize(text, speaker, speed=1.22, pre=None, post=None, intonation=None):
    q = requests.post(f"{AIVIS_LOCAL_URL}/audio_query", params={"text": text, "speaker": speaker}, timeout=10)
    q.raise_for_status()
    query = q.json()
    query["speedScale"] = speed
    if intonation is not None:
        query["intonationScale"] = intonation  # 感情表現の強さ（1.0→重み1、2.0→重み10）
    if pre is not None:
        query["prePhonemeLength"] = pre
    if post is not None:
        query["postPhonemeLength"] = post
    s = requests.post(f"{AIVIS_LOCAL_URL}/synthesis", params={"speaker": speaker}, json=query, timeout=30)
    s.raise_for_status()
    return s.content

# ==============================================================================
# 6.5. ダイレクト超高速 API (FastAPI 直結ルート) の登録
# ==============================================================================
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse

# demo.app に登録したルートは demo.launch() 時に作り直される App に引き継がれず 404 になる。
# 独自の FastAPI にルートを登録し、Gradio をその上にマウントして起動する（ngrok モード時）
api_app = FastAPI()

# 会話を最優先にする（2026-12-14）: 話す動画を作っている間（窓口の受付から返すまで）と、その後しばらくは、
# 待機のコマを描くのを止める。待機のコマは1コマずつ描いているので、どこで止めても続きから描ける
TALK_PATHS = ("/api/generate", "/api/generate_from_text", "/api/generate_from_audio_vc")
talk_state = {"busy": 0, "last": 0.0}
TALK_GRACE_SEC = 1.5  # 返事の区間と区間の間（次の区間がすぐ来る）にも描き始めないように

@api_app.middleware("http")
async def talk_priority(request, call_next):
    if request.url.path not in TALK_PATHS:
        return await call_next(request)
    talk_state["busy"] += 1
    try:
        return await call_next(request)
    finally:
        talk_state["busy"] -= 1
        talk_state["last"] = time.time()

def wait_talk_quiet(job_id=None):
    """会話が終わってしばらくたつまで待つ。待った秒数を返す"""
    t0 = time.time()
    while talk_state["busy"] > 0 or time.time() - talk_state["last"] < TALK_GRACE_SEC:
        if job_id is not None and stream_job["id"] != job_id:
            break
        time.sleep(0.05)
    return time.time() - t0

@api_app.get("/api/idle_video")
def api_idle_video(emotion: str = ""):
    """ブラウザ用の待機動画（口パク合成の元と同一のループ・同一画質）。?emotion=happy 等で感情ループ"""
    if emotion and emotion not in emotion_cache:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"感情ループ {emotion} は未生成です")
    path = make_idle_video(f"/content/idle_for_browser_{emotion or 'normal'}.mp4", emotion or None)
    return FileResponse(
        path, media_type="video/mp4", filename="avatar_idle.mp4",
        headers={"X-Total-Frames": str(len(cached_frames)), "X-FPS": str(cached_fps)}
    )

@api_app.get("/api/tts_status")
def api_tts_status():
    # turn_support: 区間の並行依頼に対応 / emotions: 生成済みの感情ループ
    try:
        import vc_live
        vc = {"ready": vc_live.state["ready"], "detail": vc_live.state["detail"], "model_id": vc_live.state.get("model_id")}
    except Exception:
        vc = {"ready": False, "detail": "なし"}
    return {**aivis_state, "turn_support": True, "emotions": sorted(emotion_cache), "vc": vc, "lips_warm": lips_warm[0],
            "avatar": avatar_info(quick=True)}

# ------------------------------------------------------------------------------
# アバター（顔）の受け渡し: 手元のアプリが顔のファイルを持ち、Colab が起動し直しても作り直さず戻す（2026-12-12）
#   口パクの元（通常ループ＋顔の位置）と表情ごとのループ。作り直すと約12分、送れば数十秒
# ------------------------------------------------------------------------------
AVATAR_FILES = ["base_avatar_loop.mp4", "base_avatar_cache.npz"] + [f"base_avatar_loop_{e}.mp4" for e in EMOTION_NAMES]
_avatar_id_cache = {}

def avatar_id():
    """今の顔のファイルの中身から作る名札（手元の写しと同じかを比べる）。ファイルがなければ None"""
    import hashlib
    h, found = hashlib.sha1(), False
    for name in AVATAR_FILES:
        p = f"/content/{name}"
        if not os.path.exists(p):
            continue
        st = os.stat(p)
        key = (p, st.st_size, st.st_mtime)
        if _avatar_id_cache.get(p, (None,))[0] != key:
            fh = hashlib.sha1()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    fh.update(b)
            _avatar_id_cache[p] = (key, fh.hexdigest())
        h.update(f"{name}:{_avatar_id_cache[p][1]}\n".encode())
        found = True
    return h.hexdigest()[:16] if found else None

def avatar_info(quick=False):
    info = {"frames": len(cached_frames), "fps": cached_fps, "emotions": sorted(emotion_cache),
            # 少しずつ伸びる待機ループで顔を作っている途中も「作り直し中」（手元の古い顔の写しを送り返されないように）
            "busy": setup_job["state"] == "running" or stream_avatar["active"]}
    if not quick or not info["busy"]:
        info["id"] = avatar_id() if not info["busy"] else None
    if not quick:
        info["files"] = {n: os.path.getsize(f"/content/{n}") for n in AVATAR_FILES if os.path.exists(f"/content/{n}")}
        info["emotion_presets"] = emotion_presets
        info["motion_settings"] = motion_settings
    return info

@api_app.get("/api/avatar/info")
def api_avatar_info():
    return avatar_info()

@api_app.get("/api/avatar/file/{name}")
def api_avatar_file(name: str, offset: int = 0, size: int = 0):
    """顔のファイルを渡す。Cloudflare のトンネルは長い受け取りが切れるので、offset/size で少しずつ渡せる"""
    from fastapi import HTTPException, Response
    if name not in AVATAR_FILES or not os.path.exists(f"/content/{name}"):
        raise HTTPException(status_code=404, detail=f"{name} はありません")
    path = f"/content/{name}"
    total = os.path.getsize(path)
    if size <= 0:
        return FileResponse(path, headers={"X-Total-Size": str(total)})
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(size)
    return Response(data, media_type="application/octet-stream", headers={"X-Total-Size": str(total)})

@api_app.get("/api/numba_cache")
def api_numba_cache():
    """librosa などが初回に組み立てた結果（numba のキャッシュ）をまとめて渡す。Colab は毎回まっさらだが中身は同じなので、
    手元のアプリが保存して次の起動で送れば、最初の口パクの準備（約30秒）が数秒になる（2026-12-17）"""
    import glob, io, tarfile
    from fastapi import HTTPException
    from fastapi.responses import Response
    if not lips_warm[0]:
        raise HTTPException(status_code=409, detail="まだ組み立てていません")
    files = glob.glob("/usr/local/lib/python3*/dist-packages/**/__pycache__/*.nb[ic]", recursive=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in files:
            tar.add(f, arcname=f.lstrip("/"))
    return Response(buf.getvalue(), media_type="application/gzip", headers={"X-Count": str(len(files))})

@api_app.post("/api/avatar/restore")
def api_avatar_restore(files: list[UploadFile] = File(...), presets: str = Form("")):
    """手元のアプリから顔のファイルを受け取って、作り直さずにその顔へ切り替える"""
    from fastapi import HTTPException
    if setup_job["state"] == "running":
        raise HTTPException(status_code=409, detail="アバター生成中なので受け取れません")
    got = {f.filename: f for f in files if f.filename in AVATAR_FILES}
    if "base_avatar_loop.mp4" not in got or "base_avatar_cache.npz" not in got:
        raise HTTPException(status_code=400, detail="通常ループ（base_avatar_loop.mp4）と顔の位置（base_avatar_cache.npz）が必要です")
    tmp = "/content/avatar_restore_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for name, f in got.items():
        with open(f"{tmp}/{name}", "wb") as out:
            shutil.copyfileobj(f.file, out, 1 << 20)
    with gpu_lock:  # 会話の口パク合成の合間に切り替える
        emotion_cache.clear()
        torch.cuda.empty_cache()
        for name in AVATAR_FILES:  # 送られなかった表情は前の顔のものなので消す
            if os.path.exists(f"/content/{name}"):
                os.remove(f"/content/{name}")
        for name in got:
            shutil.move(f"{tmp}/{name}", f"/content/{name}")
        ok = reload_avatar_cache()
    shutil.rmtree(tmp, ignore_errors=True)
    if presets:
        try:
            emotion_presets.update({k: v for k, v in json.loads(presets).items() if k in EMOTION_NAMES})
        except Exception as e:
            print(f"⚠️ 表情の設定は受け取れませんでした: {e}")
    if not ok:
        raise HTTPException(status_code=500, detail="顔のファイルを読み込めませんでした")
    print(f"✅ 手元のアプリから顔を受け取りました（{len(cached_frames)} コマ。表情はこのあと後ろで開きます）", flush=True)

    def after():
        # 表情3つを開き終わるまで待つと、話し始めが約20秒遅れていた。ふつうの顔で先に話せるようにし、
        # 慣らしのあとで表情を1つずつ開く（開き終わるまでは ふつうの顔で口パク。2026-12-17）
        warmup_after_avatar()
        load_emotion_caches_bg()
    threading.Thread(target=after, daemon=True).start()
    return avatar_info()

# 1回の返答（turn）の区間は並行してリクエストされる。音声合成だけは区間順に行い、
# 各区間の開始コマ = 前の区間の終了コマ として頭の動きを連続させる。口パク合成は GPU を1本ずつ使う。
turn_states = {}
turn_states_lock = threading.Lock()
gpu_lock = threading.Lock()

def get_turn_state(turn_id, start_frame):
    with turn_states_lock:
        if turn_id not in turn_states:
            if len(turn_states) > 50:
                turn_states.clear()
            turn_states[turn_id] = {"cond": threading.Condition(), "next_index": 0, "next_frame": start_frame}
        return turn_states[turn_id]

@api_app.post("/api/generate_from_text")
def api_generate_from_text(
    text: str = Form(...),
    speaker: int = Form(AIVIS_WARM_SPEAKER),
    speed: float = Form(1.22),
    intonation: float = Form(1.0),
    pre_silence: float = Form(0.05),
    post_silence: float = Form(0.05),
    start_frame: int = Form(0),
    turn_id: str = Form(""),
    emotion: str = Form(""),
    ramp_in: int = Form(0),
    seg_index: int = Form(0),
    idle_n: int = Form(0),
    idle_mode: str = Form(""),
):
    """テキスト → GPU音声合成 → 口パク動画 を Colab 内で一括実行（音声のアップロード往復も不要）
    turn_id を指定すると、同じ返答の区間を並行で受け付け、区間順にコマ位置を連結する（start_frame は区間0のみ使用）"""
    if not aivis_state["ready"]:
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail=f"GPU音声合成は未準備: {aivis_state['detail']}")
    import wave as _wave
    t0 = time.time()
    temp_wav = f"/content/req_{turn_id or 'x'}_{seg_index}_{int(time.time() * 1000)}.wav"

    def synth_to_file():
        wav_bytes = aivis_synthesize(text, speaker, speed, pre_silence, post_silence, intonation)
        with open(temp_wav, "wb") as f:
            f.write(wav_bytes)
        with _wave.open(temp_wav) as w:
            return w.getnframes() / w.getframerate()

    if turn_id:
        st = get_turn_state(turn_id, start_frame)
        with st["cond"]:
            st["cond"].wait_for(lambda: st["next_index"] >= seg_index, timeout=15)
            try:
                duration = synth_to_file()
                my_start = st["next_frame"]
                st["next_frame"] = my_start + count_video_frames(temp_wav)
            finally:
                st["next_index"] = max(st["next_index"], seg_index + 1)
                st["cond"].notify_all()
    else:
        duration = synth_to_file()
        my_start = start_frame
    tts_sec = time.time() - t0

    out_mp4 = temp_wav.replace(".wav", ".mp4")
    try:
        with gpu_lock:
            mp4_path = fast_process_pipeline(None, temp_wav, my_start, out_mp4, emotion or None, ramp_in,
                                             idle_n=idle_n, idle_mode=idle_mode)
        print(f"⚡ [テキスト→動画 完了] 合成 {tts_sec:.2f}秒 | 合計 {time.time() - t0:.2f}秒: {text}", flush=True)
        from starlette.background import BackgroundTask
        return FileResponse(
            mp4_path, media_type="video/mp4", filename="final_output.mp4",
            headers={"X-Audio-Duration": f"{duration:.3f}", "X-TTS-Sec": f"{tts_sec:.3f}"},
            background=BackgroundTask(lambda: os.path.exists(mp4_path) and os.remove(mp4_path))
        )
    finally:
        if os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except Exception:
                pass

# 重い処理の窓口は async にしない（async 内で重い処理を直接実行すると、終わるまで
# サーバー全体が他のリクエストに応答しなくなる。通常の def なら別スレッドで実行される）
@api_app.post("/api/generate")
def api_generate(audio: UploadFile = File(...), start_frame: int = Form(0), emotion: str = Form(""), ramp_in: int = Form(0),
                 idle_n: int = Form(0), idle_mode: str = Form("")):
    t0 = time.time()
    temp_wav = f"/content/req_{int(time.time() * 1000)}.wav"
    with open(temp_wav, "wb") as f:
        f.write(audio.file.read())
    try:
        out_mp4 = temp_wav.replace(".wav", ".mp4")
        with gpu_lock:
            mp4_path = fast_process_pipeline(None, temp_wav, start_frame, out_mp4, emotion or None, ramp_in,
                                             idle_n=idle_n, idle_mode=idle_mode)
        print(f"⚡ [ダイレクトAPI動画生成完了] ({time.time() - t0:.2f}秒)", flush=True)
        from starlette.background import BackgroundTask
        return FileResponse(mp4_path, media_type="video/mp4", filename="final_output.mp4",
                            background=BackgroundTask(lambda: os.path.exists(mp4_path) and os.remove(mp4_path)))
    finally:
        if os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except Exception:
                pass

@api_app.post("/api/setup_avatar")
def api_setup_avatar(image: UploadFile = File(...)):
    t0 = time.time()
    temp_img = f"/content/face_{int(time.time() * 1000)}.jpg"
    with open(temp_img, "wb") as f:
        f.write(image.file.read())
    try:
        idle_path = setup_avatar(temp_img)
        print(f"🎉 [ダイレクトAPIアバター更新完了] ({time.time() - t0:.2f}秒)", flush=True)
        return FileResponse(idle_path, media_type="video/mp4", filename="avatar_idle.mp4")
    finally:
        if os.path.exists(temp_img):
            try:
                os.remove(temp_img)
            except Exception:
                pass

# アバター生成は約10分かかり、1回の HTTP リクエストで待つとトンネル経由で接続が切れることがある。
# 開始だけ受け付けて裏で実行し、進み具合は /api/setup_avatar_status で確認してもらう方式。
setup_job = {"state": "idle", "detail": "", "started": None, "elapsed": None}

def run_setup_job(temp_img, kind="full"):
    """kind: full = 通常ループ＋感情ループ / emotions = 感情ループだけ（現在のアバターに追加）"""
    def progress(msg):
        setup_job["detail"] = msg
        print(f"🎭 {msg}", flush=True)
    paused = False
    try:
        try:  # 声の変換サービスを止めて GPU のメモリを空ける（載せたままだと顔の動きがメモリ不足で止まる。2026-12-12）
            import vc_live
            paused = vc_live.pause()
        except Exception as e:
            print(f"ℹ️ 声の変換サービスを止められませんでした: {e}", flush=True)
        if kind == "full":
            with gpu_lock:  # 前のアバターの表情は使えなくなるので、先に GPU から外す
                emotion_cache.clear()
            torch.cuda.empty_cache()
            progress("通常ループ生成中")
            setup_avatar(temp_img)
        build_emotion_loops(temp_img, progress=progress)
        warmup_after_avatar()
        setup_job.update(state="done", detail="アバター生成完了" if kind == "full" else "感情ループ生成完了")
    except Exception as e:
        setup_job.update(state="error", detail=f"{type(e).__name__}: {e}")
    finally:
        setup_job["elapsed"] = round(time.time() - setup_job["started"], 1)
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        if paused:
            vc_live.resume()
        if os.path.exists(temp_img):
            try:
                os.remove(temp_img)
            except Exception:
                pass

def start_setup_job(image, kind):
    if setup_job["state"] == "running":
        from fastapi import HTTPException
        raise HTTPException(status_code=409, detail="アバター生成がすでに実行中です")
    temp_img = f"/content/face_{int(time.time() * 1000)}.jpg"
    with open(temp_img, "wb") as f:
        f.write(image.file.read())
    setup_job.update(state="running", detail="生成中", started=time.time(), elapsed=None)
    threading.Thread(target=run_setup_job, args=(temp_img, kind), daemon=True).start()
    return {"state": "running", "kind": kind}

@api_app.post("/api/setup_avatar_start")
def api_setup_avatar_start(image: UploadFile = File(...)):
    return start_setup_job(image, "full")

@api_app.post("/api/setup_emotions_start")
def api_setup_emotions_start(image: UploadFile = File(...)):
    """現在のアバター（同じ写真）に感情ループだけを追加生成。通常ループは作り直さない"""
    if len(cached_frames) == 0:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="先に通常のアバターを生成してください")
    return start_setup_job(image, "emotions")

# ------------------------------------------------------------------------------
# 少しずつ伸びる待機ループ（2026-12-14）
#   写真を受け取ったら、LivePortrait を読み込んだまま、ふつう・表情3つを1コマずつ順番に描く（lp_stream.py）。
#   描いたコマは JPEG でためておき、画面は /api/stream/frames で増えた分だけ受け取って、
#   今あるコマを行って戻って再生する（コマが増えるほど動きが長くなる）。
#   apply=1 のときは、その写真を今のアバター（口パクの元）にする:
#     まず送られた写真1枚で口パク → コマが描けるたびに口パクの元も増える → 全部そろったら今までと同じファイルに保存。
#   会話の間は描くのを止める（wait_talk_quiet）。
# ------------------------------------------------------------------------------
STREAM_NAMES = ("idle",) + EMOTION_NAMES
STREAM_JPEG_Q = int(os.environ.get("STREAM_JPEG_Q", "80"))
stream_job = {"id": 0, "state": "idle", "detail": "", "t0": None, "t_first": None, "t_done": None,
              "total": 0, "frames": {}, "sec_per_frame": None, "apply": False, "talk_wait": 0.0}
_streamer = [None]
_stream_det = [None]

def get_streamer():
    if _streamer[0] is None:
        sys.path.insert(0, "/content/memorial-api")
        import lp_stream
        bench = torch.backends.cudnn.benchmark
        _streamer[0] = lp_stream.Streamer(LIVEPORTRAIT_DIR, eye_retargeting=motion_settings.get("eye_retargeting"),
                                          pad=IDLE_LOOP_PAD)
        # LivePortrait は読み込み時に cudnn.benchmark をオンにする。口パクが遅くなるので元に戻す（setup_avatar と同じ理由）
        torch.backends.cudnn.benchmark = bench
    return _streamer[0]

def stream_face_box(frame):
    """口パク用の顔の位置（setup_avatar と同じ Wav2Lip の顔検出・同じ余白）。見つからなければ None"""
    if _stream_det[0] is None:
        import face_detection
        _stream_det[0] = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False,
                                                     device='cuda' if torch.cuda.is_available() else 'cpu')
        torch.backends.cudnn.benchmark = False  # 顔検出は読み込み時にオンにする（setup_avatar と同じ理由）
    det = _stream_det[0].get_detections_for_batch(np.array([frame]))[0]
    if det is None:
        return None
    h, w = frame.shape[:2]
    pads = [0, 10, 0, 0]
    return [int(max(0, det[1] - pads[0])), int(min(h, det[3] + pads[1])), int(max(0, det[0] - pads[2])), int(min(w, det[2] + pads[3]))]

def face_tensor_row(frame, box):
    y1, y2, x1, x2 = box
    face_crop = cv2.resize(frame[y1:y2, x1:x2], (img_size, img_size))
    masked = face_crop.copy()
    masked[img_size // 2:] = 0
    combined = np.concatenate((masked, face_crop), axis=2) / 255.0
    return torch.from_numpy(combined.transpose(2, 0, 1).astype(np.float32))

def stream_apply_photo(photo, total, job_id):
    """今のアバターを、送られた写真1枚に切り替える（まず写真のまま口パクできるように）。
    口パクの元の入れ物は全部のコマの分を先に GPU に用意して、描けるたびに埋める"""
    global cached_frames, cached_coords, cached_fps, gpu_face_tensor
    box = stream_face_box(photo)
    if box is None:
        raise RuntimeError("写真から口パク用の顔が見つかりませんでした")
    with gpu_lock:
        cached_frames, cached_coords, gpu_face_tensor = [], [], None
        emotion_cache.clear()
        release_memory()
        gpu = torch.zeros((total, 6, img_size, img_size), dtype=torch.float32, device=device)
        gpu[0] = face_tensor_row(photo, box).to(device)
        gpu_face_tensor = gpu
        cached_frames, cached_coords, cached_fps = [photo], [box], 25.0
        for emo in EMOTION_NAMES:
            emotion_cache[emo] = {"frames": [], "gpu": torch.zeros_like(gpu)}
        stream_avatar.update(active=True, photo=True, job=job_id)
    if not getattr(stream_apply_photo, "warmed", False):
        warmup_after_avatar()  # 起動したときに顔がなかったら、口パクの慣らしがまだ
        stream_apply_photo.warmed = True

def stream_add_round(k, rendered, job_id):
    """k コマ目を描き終えた（rendered: 表情名 → BGR）。口パクの元に足す（0コマ目は写真と入れ替え）"""
    global cached_frames
    if stream_avatar.get("job") != job_id:
        return  # 別の顔に替わった（今までの方式のアバター・手元からの顔の写し）
    box = stream_face_box(rendered["idle"])
    if box is None:  # 顔が見つからないコマは前のコマの位置を使う（setup_avatar と同じ）
        box = cached_coords[k - 1] if k > 0 else cached_coords[0]
    with gpu_lock:
        if stream_avatar.get("job") != job_id:
            return
        if k == 0:
            cached_frames[0] = rendered["idle"]
            cached_coords[0] = box
        else:
            cached_frames.append(rendered["idle"])
            cached_coords.append(box)
        gpu_face_tensor[k] = face_tensor_row(rendered["idle"], box).to(device)
        for emo in EMOTION_NAMES:
            emotion_cache[emo]["gpu"][k] = face_tensor_row(rendered[emo], box).to(device)
            emotion_cache[emo]["frames"].append(rendered[emo])
        stream_avatar["photo"] = False

def stream_save_avatar(fps=25.0):
    """全部そろったら、今までの作り方（setup_avatar・build_emotion_loops）と同じファイルに保存する"""
    def write(path, frames):
        h, w = frames[0].shape[:2]
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        for f in frames:
            out.write(f)
        out.release()
    BASE_LOOP_VIDEO = "/content/base_avatar_loop.mp4"
    CACHE_FILE = "/content/base_avatar_cache.npz"
    write(BASE_LOOP_VIDEO, cached_frames)
    np.savez_compressed(CACHE_FILE, coords=np.array(cached_coords), fps=fps)
    for emo in EMOTION_NAMES:
        write(emotion_loop_path(emo), emotion_cache[emo]["frames"])
    avatar_idle_path = make_idle_video("/content/avatar_idle.mp4")
    try:
        os.makedirs(DRIVE_DIR, exist_ok=True)
        for name in ["base_avatar_loop.mp4", "base_avatar_cache.npz", "avatar_idle.mp4"] + [f"base_avatar_loop_{e}.mp4" for e in EMOTION_NAMES]:
            src = f"{DRIVE_DIR}/{name}"
            if os.path.exists(src):
                base, ext = os.path.splitext(src)
                shutil.copy(src, f"{base}_prev{ext}")
        shutil.copy(BASE_LOOP_VIDEO, f"{DRIVE_DIR}/base_avatar_loop.mp4")
        shutil.copy(CACHE_FILE, f"{DRIVE_DIR}/base_avatar_cache.npz")
        shutil.copy(avatar_idle_path, f"{DRIVE_DIR}/avatar_idle.mp4")
        for emo in EMOTION_NAMES:
            shutil.copy(emotion_loop_path(emo), f"{DRIVE_DIR}/base_avatar_loop_{emo}.mp4")
    except Exception as e:
        print(f"⚠️ Drive への保存をスキップ: {e}", flush=True)

def run_stream_job(job_id, img_path, duration, apply):
    import lp_stream
    J = stream_job
    try:
        if apply:
            # 先に写真そのものを口パクの元にする（顔を動かすモデルの読み込み・写真の顔の調べに、
            # 起動直後は約1分かかる。その間も新しい顔で話せるように。2026-12-14）
            photo = cv2.imread(img_path)
            if photo is None:
                raise RuntimeError("写真を読めませんでした")
            h, w = photo.shape[:2]
            if max(h, w) > 1280:  # LivePortrait と同じ上限
                sc = 1280 / max(h, w)
                photo = cv2.resize(photo, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            photo = photo[: photo.shape[0] // 2 * 2, : photo.shape[1] // 2 * 2]
            stream_apply_photo(photo, int(round(duration * 25)), job_id)
            J["detail"] = "写真のまま話せます。顔を動かす準備中"
        else:
            J["detail"] = "顔を動かすモデルを読み込み中"
        st = get_streamer()
        J["detail"] = "写真の顔を調べています"
        with gpu_lock:
            st.set_source(img_path)
            for name in STREAM_NAMES:
                p = {} if name == "idle" else emotion_presets[name]
                st.add_loop(name, lp_stream.make_template(duration, IDLE_LOOP_PAD, expression=p.get("expression"),
                                                          eye_open=p.get("eye_open", 1.0), settings=motion_settings))
        total = st.n_frames("idle")
        if apply and total != int(round(duration * 25)):
            raise RuntimeError(f"コマ数が合いません（{total}）")
        J.update(total=total, detail="描いています")
        frames = J["frames"]  # この写真の入れ物（新しい写真が来ると入れ物ごと替わるので、前の写真のコマが混ざらない）
        t_draw = time.time()
        for k in range(total):
            rendered = {}
            for name in STREAM_NAMES:
                J["talk_wait"] = round(J["talk_wait"] + wait_talk_quiet(job_id), 1)  # 会話を優先
                if J["id"] != job_id:
                    return  # 新しい写真が来た
                with gpu_lock:  # 会話の口パクと順番に GPU を使う
                    rendered[name] = st.render(name, k)
            if J["id"] != job_id:
                return
            if apply:
                stream_add_round(k, rendered, job_id)
            for name in STREAM_NAMES:
                f = rendered[name]
                # 画面に出す大きさ（口パク動画と同じ長辺 TALK_MAX_DIM）にしてから送る。通信量が約半分になる
                h, w = f.shape[:2]
                sc = min(TALK_MAX_DIM / max(h, w), 1.0)
                if sc < 1.0:
                    f = cv2.resize(f, (int(w * sc) // 2 * 2, int(h * sc) // 2 * 2), interpolation=cv2.INTER_AREA)
                ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_Q])
                frames[name].append(jpg.tobytes())
            if J["t_first"] is None:
                J["t_first"] = round(time.time() - J["t0"], 2)
            J["sec_per_frame"] = round((time.time() - t_draw - J["talk_wait"]) / ((k + 1) * len(STREAM_NAMES)), 3)
        if apply and stream_avatar.get("job") == job_id:
            J["detail"] = "保存しています"
            with gpu_lock:
                stream_save_avatar()
                stream_avatar.update(active=False, job=None)
        J.update(state="done", detail="全部描き終わりました", t_done=round(time.time() - J["t0"], 1))
        print(f"✅ [少しずつ伸びる待機ループ] {total}コマ×{len(STREAM_NAMES)} 完了（最初のコマ {J['t_first']}秒、"
              f"全部 {J['t_done']}秒、会話に譲った {J['talk_wait']}秒）", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        if J["id"] == job_id:
            J.update(state="error", detail=f"{type(e).__name__}: {e}")
    finally:
        if os.path.exists(img_path):
            try:
                os.remove(img_path)
            except Exception:
                pass

@api_app.post("/api/stream/start")
def api_stream_start(image: UploadFile = File(...), duration: float = Form(0), apply: int = Form(0)):
    """apply=1: この写真を今のアバターにする（すぐ写真のまま話し、コマが描けるにつれて動きが伸びる）"""
    img = f"/content/stream_face_{int(time.time() * 1000)}.jpg"
    with open(img, "wb") as f:
        f.write(image.file.read())
    if apply and setup_job.get("state") == "running":
        from fastapi import HTTPException
        raise HTTPException(status_code=409, detail="今までの方式のアバター生成が実行中です")
    if not apply and stream_job.get("apply") and stream_job.get("state") == "running":
        from fastapi import HTTPException  # 試しのページから、本番の顔を作っている途中の仕事を止めないように
        raise HTTPException(status_code=409, detail="今のアバターの顔を作っている途中です。終わってから試してください")
    job_id = stream_job["id"] + 1
    stream_job.update(id=job_id, state="running", detail="受け取りました", t0=time.time(), t_first=None, t_done=None,
                      total=0, sec_per_frame=None, frames={n: [] for n in STREAM_NAMES}, apply=bool(apply), talk_wait=0.0)
    threading.Thread(target=run_stream_job, args=(job_id, img, duration or IDLE_LOOP_SEC, bool(apply)), daemon=True).start()
    return {"id": job_id}

@api_app.get("/api/stream/frames")
def api_stream_frames(id: int, have: str = "", limit: int = 40):
    """have: 表情ごとに、もう持っているコマ数（STREAM_NAMES の順にカンマ区切り）。増えた分を返す。
    id=0 なら今の仕事の様子だけ（画面を読み込み直したとき、続きから受け取るため）。
    返す形（文字に置きかえると 3割増えるので、JPEG をそのまま並べる）:
      先頭4バイト = 見出し(JSON) の長さ（ビッグエンディアン）、見出し、JPEG を表情の順・コマの順にそのまま連結。
      見出しの sizes[表情] = その表情の各 JPEG のバイト数"""
    import struct
    from fastapi.responses import Response
    J = stream_job
    head = {"id": J["id"], "state": "replaced" if (id and J["id"] != id) else J["state"], "apply": J["apply"]}
    body = []
    if J["id"] == id or id == 0:
        got = [int(x) for x in have.split(",") if x.strip().isdigit()] if (have and id) else [10 ** 9] * len(STREAM_NAMES)
        sizes = {}
        for i, name in enumerate(STREAM_NAMES):
            fr = J["frames"].get(name, [])
            start = got[i] if i < len(got) else 0
            part = fr[start:start + max(1, min(limit, 200))]
            sizes[name] = [len(b) for b in part]
            body += part
        head.update(detail=J["detail"], total=J["total"], names=list(STREAM_NAMES), sizes=sizes,
                    count={n: len(J["frames"].get(n, [])) for n in STREAM_NAMES},
                    elapsed=round(time.time() - J["t0"], 1) if J["t0"] else None, t_first=J["t_first"],
                    t_done=J["t_done"], sec_per_frame=J["sec_per_frame"], talk_wait=J["talk_wait"])
    hb = json.dumps(head, ensure_ascii=False).encode("utf-8")
    return Response(struct.pack(">I", len(hb)) + hb + b"".join(body), media_type="application/octet-stream")

@api_app.get("/api/emotion_presets")
def api_get_emotion_presets():
    return emotion_presets

@api_app.post("/api/emotion_presets")
def api_set_emotion_presets(presets: dict):
    """表情プリセットを更新（Colab 再起動なしで調整するため）。Drive にも保存し次回起動時に読み込む"""
    for emo, val in presets.items():
        if emo in EMOTION_NAMES:
            emotion_presets[emo] = val
    try:
        os.makedirs(DRIVE_DIR, exist_ok=True)
        json.dump(emotion_presets, open(EMOTION_PRESETS_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except Exception as e:
        print(f"⚠️ 感情プリセットの保存に失敗: {e}")
    return emotion_presets

@api_app.get("/api/motion_settings")
def api_get_motion_settings():
    return motion_settings

@api_app.post("/api/motion_settings")
def api_set_motion_settings(settings: dict):
    """待機モーションの設定（eye_retargeting / blink_eyes）を更新。Drive に保存し次回起動時も使う"""
    motion_settings.update({k: v for k, v in settings.items() if k in ("eye_retargeting", "blink_eyes")})
    try:
        os.makedirs(os.path.dirname(MOTION_SETTINGS_FILE), exist_ok=True)
        json.dump(motion_settings, open(MOTION_SETTINGS_FILE, "w", encoding="utf-8"), indent=1)
    except Exception as e:
        print(f"⚠️ モーション設定の保存に失敗: {e}")
    return motion_settings

preview_lock = threading.Lock()

@api_app.post("/api/expression_preview")
def api_expression_preview(image: UploadFile = File(...), preset: str = Form("{}")):
    """表情の試し撮り: 2秒の短いループを生成し、通常ループの顔と並べた PNG を返す（約30秒）"""
    p = json.loads(preset)
    temp_img = f"/content/preview_{int(time.time() * 1000)}.jpg"
    with open(temp_img, "wb") as f:
        f.write(image.file.read())
    try:
        with preview_lock:
            frames, _ = render_idle_loop_frames(temp_img, expression=p.get("expression"),
                                                eye_open=p.get("eye_open", 1.0), tag="preview", duration=2.0)
        # 左から: 現在の通常ループ / 試し撮り（0.4秒時点） / 試し撮り（まばたきで目を閉じる 1.28秒時点） / 試し撮り（1.8秒時点）
        shots = [frames[i] for i in (10, 32, 45) if i < len(frames)]
        ref = cached_frames[10] if len(cached_frames) > 10 else shots[0]
        if ref.shape != shots[0].shape:
            ref = cv2.resize(ref, (shots[0].shape[1], shots[0].shape[0]))
        out_png = temp_img.replace(".jpg", ".png")
        cv2.imwrite(out_png, np.hstack([ref] + shots))
        from starlette.background import BackgroundTask
        return FileResponse(out_png, media_type="image/png",
                            background=BackgroundTask(lambda: os.path.exists(out_png) and os.remove(out_png)))
    finally:
        if os.path.exists(temp_img):
            os.remove(temp_img)

@api_app.post("/api/mouth_sharpen")
def api_mouth_sharpen(value: float):
    """口元の輪郭を強める量を、起動し直さずに変える（試し撮りで比べるため）"""
    global MOUTH_SHARPEN
    MOUTH_SHARPEN = max(0.0, float(value))
    return {"mouth_sharpen": MOUTH_SHARPEN}

@api_app.get("/api/setup_avatar_status")
def api_setup_avatar_status():
    st = dict(setup_job)
    if st["state"] == "running":
        st["elapsed"] = round(time.time() - st["started"], 1)
    return st

# 声の学習（Style-Bert-VITS2 の追加学習）用 API。失敗してもサーバー本体には影響させない
try:
    if "/content/memorial-api" not in sys.path:
        sys.path.append("/content/memorial-api")
    import voice_lab
    voice_lab.register(api_app, AIVIS_LOCAL_URL, lambda: aivis_state["ready"])
    print("✅ 声の学習 API を登録しました (/api/voice/*)")
except Exception as e:
    print(f"⚠️ 声の学習 API の登録をスキップ: {e}")

# Gemini 4 Live の声 → Seed-VC（学習した声）→ 口パク。失敗してもサーバー本体には影響させない
try:
    import vc_live
    vc_live.register(api_app, fast_process_pipeline, gpu_lock, get_turn_state, count_video_frames)
    print("✅ 声変換 (Live → 学習した声) API を登録しました (/api/vc/*, /api/generate_from_audio_vc)")
except Exception as e:
    print(f"⚠️ 声変換 API の登録をスキップ: {e}")

# ==============================================================================
# 7. 高速トンネル (Cloudflare) ＆ URL自動クラウド同期
# ==============================================================================
import threading
import subprocess
import re
import requests

def ngrok_tunnel_worker(authtoken, domain):
    """ngrok の固定ドメインでトンネルを張る（起動のたびにURLが変わらない）"""
    print(f"📡 ngrok 固定トンネルをセットアップ中: https://{domain}", flush=True)
    ngrok_bin = "/usr/local/bin/ngrok"
    if not os.path.exists(ngrok_bin):
        try:
            subprocess.run(["curl", "-sL", "https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz", "-o", "/tmp/ngrok.tgz"], check=True)
            subprocess.run(["tar", "-xzf", "/tmp/ngrok.tgz", "-C", "/usr/local/bin"], check=True)
        except Exception as e:
            print(f"⚠️ ngrok インストール失敗: {e}")
            return

    # セルを止めて再実行した場合に前回の ngrok が残っていると固定ドメインが使用中で失敗するため片付ける
    subprocess.run(["pkill", "-f", "ngrok http"], check=False)
    time.sleep(1)

    try:
        proc = subprocess.Popen(
            [ngrok_bin, "http", "127.0.0.1:7860", "--url", f"https://{domain}",
             "--authtoken", authtoken, "--log", "stdout", "--log-format", "logfmt"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        for line in proc.stdout:
            if "started tunnel" in line:
                print("\n" + "=" * 60)
                print(f"⚡ 【ngrok 固定トンネル起動完了】: https://{domain}")
                print("（URLは毎回同じなので、ローカル側の設定変更は不要です）")
                print("=" * 60 + "\n", flush=True)
            elif "lvl=eror" in line or "ERR_NGROK" in line:
                print(f"⚠️ ngrok エラー: {line.strip()}", flush=True)
    except Exception as e:
        print(f"⚠️ ngrok 起動失敗: {e}")

# ノートブック側で NGROK_AUTHTOKEN / NGROK_DOMAIN が設定されていれば固定URLの ngrok、なければ従来の Cloudflare
NGROK_AUTHTOKEN = os.environ.get("NGROK_AUTHTOKEN", "").strip()
NGROK_DOMAIN = os.environ.get("NGROK_DOMAIN", "").strip().removeprefix("https://").rstrip("/")
# トンネルの種類: 既定は Cloudflare（無料・通信量上限なし）。ngrok の無料枠は月の通信量に上限があり、
# 2026-10-03 に使い切ったため。TUNNEL_MODE=ngrok で従来の固定ドメインに戻せる
TUNNEL_MODE = os.environ.get("TUNNEL_MODE", "cloudflare").strip().lower()
# URL を受け渡す ntfy の合言葉。指定がなければ ngrok の合鍵から作る（ノートブックの変更不要・推測されにくい）
import hashlib
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "").strip() or (
    "memorial-" + hashlib.sha256(NGROK_AUTHTOKEN.encode()).hexdigest()[:24] if NGROK_AUTHTOKEN else "")
USE_MOUNTED_APP = (TUNNEL_MODE == "ngrok" and NGROK_AUTHTOKEN and NGROK_DOMAIN) or bool(NTFY_TOPIC)
if TUNNEL_MODE == "ngrok" and NGROK_AUTHTOKEN and NGROK_DOMAIN:
    threading.Thread(target=ngrok_tunnel_worker, args=(NGROK_AUTHTOKEN, NGROK_DOMAIN), daemon=True).start()
elif not EARLY_TUNNEL:  # 最初に張っていなければ（ntfy の合言葉を ngrok の合鍵から作るとき）ここで張る
    threading.Thread(target=cloudflare_tunnel_worker, args=(NTFY_TOPIC or None,), daemon=True).start()

def sync_url_worker():
    sync_endpoints = [
        "https://api.cl1p.net/kaeru510-memorial"
    ]
    print("📡 URL自動同期ワーカー開始...")
    for _ in range(40):  # 最大80秒待機
        time.sleep(2)
        url = getattr(demo, "share_url", None)
        if url:
            for ep in sync_endpoints:
                try:
                    requests.post(ep, data=url.strip(), timeout=5)
                except Exception:
                    pass
            print("\n" + "=" * 60)
            print(f"📡 【URL自動同期完了】最新URLをクラウドに送信しました！")
            print(f"👉 URL: {url}")
            print(f"（ローカルPC側で自動検出されるため、コピペ不要です）")
            print("=" * 60 + "\n")
            break
        else:
            time.sleep(1)

def boot_face():
    """起動のときにもらった顔を、アプリの立ち上げと並べて開く → 慣らし → 表情を後ろで"""
    t0 = time.time()
    try:
        boot = json.load(open("/content/avatar_boot.json", encoding="utf-8"))
        emotion_presets.update({k: v for k, v in (boot.get("emotion_presets") or {}).items() if k in EMOTION_NAMES})
        motion_settings.update({k: v for k, v in (boot.get("motion_settings") or {}).items() if k in ("eye_retargeting", "blink_eyes")})
    except Exception as e:
        print(f"⚠️ 顔の設定は読めませんでした: {e}", flush=True)
    with gpu_lock:
        ok = reload_avatar_cache()
    if not ok:
        for name in AVATAR_FILES:  # 残しておくと手元のアプリが「同じ顔がある」と思って送り直さない
            if os.path.exists(f"/content/{name}"):
                os.remove(f"/content/{name}")
        print("⚠️ 起動のときにもらった顔を開けませんでした（手元のアプリが送り直します）", flush=True)
        return
    print(f"✅ 起動のときにもらった顔を開きました（{len(cached_frames)} コマ、{time.time() - t0:.0f}秒）", flush=True)
    warmup_after_avatar()
    load_emotion_caches_bg()

if BOOT_FACE:
    threading.Thread(target=boot_face, daemon=True).start()

if os.environ.get("AIVIS_ON_COLAB", "1") == "1":
    threading.Thread(target=aivis_setup_worker, daemon=True).start()
threading.Thread(target=_preload_streamer, daemon=True).start()

if USE_MOUNTED_APP:
    # 固定URL / URL受け渡しあり の運用: ダイレクトAPI(/api/*) と Gradio(/) を同じポート 7860 で提供（gradio.live 共有リンクは不要）
    import uvicorn
    app = gr.mount_gradio_app(api_app, demo, path="/", allowed_paths=["/content"], show_error=True)
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
else:
    # 従来運用: gradio.live 共有リンク + クラウド同期（この場合ダイレクトAPIは使えず Gradio 経由になる）
    threading.Thread(target=sync_url_worker, daemon=True).start()
    demo.launch(share=True, debug=True, show_error=True, allowed_paths=["/content"])


