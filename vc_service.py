"""
vc_service.py - Seed-VC の声変換サービス（Colab の Seed-VC 専用環境 Python 3.10 で動かす）

colab_server.py が別プロセスで起動し、127.0.0.1:7870 で待ち受ける。
Gemini 4 Live の声のかたまり（1〜3秒）を一度に変換して返す（細切れのリアルタイム変換は口パクと GPU を取り合って途切れるため使わない）。

変換のしかたは settings.json（モデルと一緒に main.py が送る）で決める:
  なし           : 今までの小さいモデル（real-time-gui の custom_infer、変換6回・見本6秒・寄せる強さ0。2026-12-03 の比較で決めたもの）
  {"mode": "fast", "config": "...yml", "steps": 6, "cfg": 0.7, "prompt_sec": 15}
                 : 見本の声の準備（読み取り・話し手の特徴）を起動時に1回だけ行い、かたまりごとには元の声の読み取りと計算だけ。
                   大きいモデル（whisper_small_wavenet）の G 用（2026-12-10。inference.py は毎回見本を準備し直して遅かった）

python vc_service.py <seed-vc のフォルダ> <学習したモデル .pth> <見本 wav> [port] [settings.json]
  POST /convert  本体 = wav のバイト列 → 変換した wav（モデルのサンプリング周波数, 16bit）。ヘッダ X-VC-Sec に変換時間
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
SETTINGS_PATH = sys.argv[5] if len(sys.argv) > 5 else ""
S = {"mode": "rt", "config": "configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml", "steps": 6, "cfg": 0.0, "prompt_sec": 6.0}
if SETTINGS_PATH and os.path.exists(SETTINGS_PATH):
    S.update(json.load(open(SETTINGS_PATH, encoding="utf-8")))
STEPS, CFG, PROMPT_SEC = int(S["steps"]), float(S["cfg"]), float(S["prompt_sec"])

os.chdir(SVC_DIR)
sys.path.insert(0, SVC_DIR)
sys.argv = [sys.argv[0]]  # inference.py が読み込み時に引数を読まないように
import librosa
import soundfile as sf
import torch
import torchaudio

dev = torch.device("cuda")
lock = threading.Lock()

if S["mode"] == "fast":
    import inference as I
    model, semantic_fn, _f0_fn, vocoder_fn, campplus, mel_fn, mel_args = I.load_models(
        SimpleNamespace(f0_condition=False, checkpoint=CKPT, config=S["config"], fp16=True))
    SR = mel_args["sampling_rate"]

    with torch.no_grad():  # 見本の声の準備（1回だけ）
        _ref = torch.tensor(librosa.load(REF_WAV, sr=SR)[0][: int(SR * PROMPT_SEC)]).float().to(dev)[None]
        _r16 = torchaudio.functional.resample(_ref, SR, 16000)
        _mel2 = mel_fn(_ref)
        _feat2 = torchaudio.compliance.kaldi.fbank(_r16, num_mel_bins=80, dither=0, sample_frequency=16000)
        _style2 = campplus((_feat2 - _feat2.mean(0, keepdim=True)).unsqueeze(0))
        _prompt = model.length_regulator(semantic_fn(_r16), ylens=torch.LongTensor([_mel2.size(2)]).to(dev),
                                         n_quantizers=3, f0=None)[0]

    @torch.no_grad()
    def convert(x):
        s = torch.from_numpy(x).float().to(dev)[None]
        with lock:
            s_alt = semantic_fn(torchaudio.functional.resample(s, SR, 16000))
            mel = mel_fn(s)
            cond = model.length_regulator(s_alt, ylens=torch.LongTensor([mel.size(2)]).to(dev), n_quantizers=3, f0=None)[0]
            cat = torch.cat([_prompt, cond], dim=1)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                vc = model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(dev), _mel2, _style2, None, STEPS,
                                         inference_cfg_rate=CFG)
                vc = vc[:, :, _mel2.size(-1):]
            return vocoder_fn(vc.float()).squeeze().float().cpu().numpy()
else:
    spec = importlib.util.spec_from_file_location("rtgui", os.path.join(SVC_DIR, "real-time-gui.py"))
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)  # GUI 部分は if __name__ == "__main__" の中なので読み込まれない
    rt.device = dev
    model_set = rt.load_models(SimpleNamespace(checkpoint_path=CKPT, config_path=S["config"], fp16=True))
    SR = model_set[-1]["sampling_rate"]
    ZC = SR // 50
    ref = librosa.load(REF_WAV, sr=SR)[0]

    def convert(x):
        """かたまり全体を一度に変換（最後に 20ms の無音を足すのは、custom_infer が末尾 0 コマだと空を返すため）"""
        n = int(np.ceil(len(x) / ZC)) * ZC
        x = np.pad(x, (0, n - len(x) + ZC))
        x16 = librosa.resample(x, orig_sr=SR, target_sr=16000)
        with lock, contextlib.redirect_stdout(io.StringIO()):
            w = rt.custom_infer(model_set, ref, REF_WAV, torch.from_numpy(x16).cuda(), len(x16), 0, 1, n // ZC,
                                STEPS, CFG, PROMPT_SEC, 0.0)
        return w.float().cpu().numpy()


# 準備運転: 実際に来る長さ（直前の声＋かたまり＋はみ出しで 0.3〜4.6秒）をひと通り変換しておく。
# 1.5秒だけでは、起動直後の本番のかたまりが 4秒以上かかって時間切れになった（2026-12-10、G）
_rng = np.random.default_rng(0)
for _sec in [1.5, 1.5] + [0.3 + 0.3 * k for k in range(15)]:
    convert((_rng.standard_normal(int(_sec * SR)) * 0.05).astype(np.float32))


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
            self._send(200, json.dumps({"ready": True, "sr": SR, "mode": S["mode"], "config": os.path.basename(S["config"]),
                                        "steps": STEPS, "cfg": CFG, "prompt_sec": PROMPT_SEC, "id": S.get("id"),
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


print(f"🎙️ Seed-VC 声変換サービス 起動: 127.0.0.1:{PORT}（{os.path.basename(CKPT)}, {S['mode']}, "
      f"{os.path.basename(S['config'])}, 変換{STEPS}回, 見本{PROMPT_SEC:g}秒, cfg{CFG:g}）", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
