"""
vc_service.py - Seed-VC の声変換サービス（Colab の Seed-VC 専用環境 Python 3.10 で動かす）

colab_server.py が別プロセスで起動し、127.0.0.1:7870 で待ち受ける。
Gemini 4 Live の声のかたまり（1〜3秒）を一度に変換して返す（細切れのリアルタイム変換は口パクと GPU を取り合って途切れるため使わない）。
設定は 2026-12-03 の比較で決めたもの: 変換6回・見本6秒・寄せる強さ0（voice_data/work/compare_live_20261203/結果.md）

python vc_service.py <seed-vc のフォルダ> <学習したモデル .pth> <見本 wav> [port]
  POST /convert  本体 = wav のバイト列 → 変換した wav（22050Hz, 16bit）。ヘッダ X-VC-Sec に変換時間
                 ヘッダ X-Ctx-Sec = 先頭の何秒が直前の声（文脈）か。文脈ごと変換して、その部分を捨てて返す
  GET  /status   {"ready": true, ...}
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np

SVC_DIR, CKPT, REF_WAV = sys.argv[1:4]
PORT = int(sys.argv[4]) if len(sys.argv) > 4 else 7870
CONFIG = "configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml"
STEPS, CFG, PROMPT_SEC = 6, 0.0, 6.0

os.chdir(SVC_DIR)
sys.path.insert(0, SVC_DIR)
import librosa
import soundfile as sf
import torch

spec = importlib.util.spec_from_file_location("rtgui", os.path.join(SVC_DIR, "real-time-gui.py"))
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)  # GUI 部分は if __name__ == "__main__" の中なので読み込まれない
rt.device = torch.device("cuda")
model_set = rt.load_models(SimpleNamespace(checkpoint_path=CKPT, config_path=CONFIG, fp16=True))
SR = model_set[-1]["sampling_rate"]
ZC = SR // 50
ref = librosa.load(REF_WAV, sr=SR)[0]
lock = threading.Lock()


def convert(x):
    """かたまり全体を一度に変換（最後に 20ms の無音を足すのは、custom_infer が末尾 0 コマだと空を返すため）"""
    n = int(np.ceil(len(x) / ZC)) * ZC
    x = np.pad(x, (0, n - len(x) + ZC))
    x16 = librosa.resample(x, orig_sr=SR, target_sr=16000)
    with lock, contextlib.redirect_stdout(io.StringIO()):
        w = rt.custom_infer(model_set, ref, REF_WAV, torch.from_numpy(x16).cuda(), len(x16), 0, 1, n // ZC,
                            STEPS, CFG, PROMPT_SEC, 0.0)
    return w.float().cpu().numpy()


convert(np.zeros(SR, dtype=np.float32))  # 準備運転（初回は遅い）


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/status":
            self._send(200, json.dumps({"ready": True, "sr": SR, "steps": STEPS, "cfg": CFG, "prompt_sec": PROMPT_SEC,
                                        "ckpt": os.path.basename(CKPT)}).encode(), "application/json")
        else:
            self._send(404, b"", "text/plain")

    def do_POST(self):
        if self.path != "/convert":
            return self._send(404, b"", "text/plain")
        try:
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=SR)
            ctx = int(round(float(self.headers.get("X-Ctx-Sec", "0")) * SR))
            t = time.time()
            y = convert(x)[ctx:len(x)]  # 直前の声（文脈）の部分を捨てて、かたまりの部分だけ
            sec = time.time() - t
            buf = io.BytesIO()
            sf.write(buf, np.clip(y, -1, 1), SR, format="WAV", subtype="PCM_16")
            self._send(200, buf.getvalue(), "audio/wav", {"X-VC-Sec": f"{sec:.3f}"})
        except Exception as e:
            self._send(500, f"{type(e).__name__}: {e}".encode(), "text/plain")


print(f"🎙️ Seed-VC 声変換サービス 起動: 127.0.0.1:{PORT}（{os.path.basename(CKPT)}）", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
