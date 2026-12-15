"""
vc_service.py - Seed-VC の声変換サービス（Colab の Seed-VC 専用環境 Python 3.10 で動かす）

colab_server.py が別プロセスで起動し、127.0.0.1:7870 で待ち受ける。
Gemini 4 Live の声のかたまり（1〜3秒）を一度に変換して返す（細切れのリアルタイム変換は口パクと GPU を取り合って途切れるため使わない）。

変換のしかたは settings.json（モデルと一緒に main.py が送る）で決める:
  なし           : 今までの小さいモデル（real-time-gui の custom_infer、変換6回・見本6秒・寄せる強さ0。2026-12-03 の比較で決めたもの）
  {"mode": "fast", "config": "...yml", "steps": 6, "cfg": 0.7, "prompt_sec": 15}
                 : 見本の声の準備（読み取り・話し手の特徴）を起動時に1回だけ行い、かたまりごとには元の声の読み取りと計算だけ。
                   大きいモデル（whisper_small_wavenet）の G 用（2026-12-10。inference.py は毎回見本を準備し直して遅かった）
  {"mode": "v2", "steps": 25, "cfg": 0.0, "prompt_sec": 15}
                 : Seed-VC V2 の声の質だけ（2d、2026-12-12）。モデル = 学習した CFM（V2_CFM.pth）。出力は 22050Hz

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
DEFAULTS = {"mode": "rt", "config": "configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml", "steps": 6, "cfg": 0.0, "prompt_sec": 6.0}
S = dict(DEFAULTS)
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

    @torch.no_grad()
    def prepare_ref():
        """見本の声の準備（起動時と差し替えのときに1回だけ）"""
        global _mel2, _style2, _prompt
        _ref = torch.tensor(librosa.load(REF_WAV, sr=SR)[0][: int(SR * PROMPT_SEC)]).float().to(dev)[None]
        _r16 = torchaudio.functional.resample(_ref, SR, 16000)
        _mel2 = mel_fn(_ref)
        _feat2 = torchaudio.compliance.kaldi.fbank(_r16, num_mel_bins=80, dither=0, sample_frequency=16000)
        _style2 = campplus((_feat2 - _feat2.mean(0, keepdim=True)).unsqueeze(0))
        _prompt = model.length_regulator(semantic_fn(_r16), ylens=torch.LongTensor([_mel2.size(2)]).to(dev),
                                         n_quantizers=3, f0=None)[0]

    def load_weights():
        """学習した重みだけを読み直す（土台のモデル・聞き取り・声の部品はそのまま）"""
        from modules.commons import load_checkpoint
        load_checkpoint(model, None, CKPT, load_only_params=True, ignore_modules=[], is_distributed=False)
        for k in model:
            model[k].eval()

    prepare_ref()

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
elif S["mode"] == "v2":
    # Seed-VC V2 の声の質だけ（話し方の部分 AR は使わない）。CKPT = 学習した CFM。2d の形（2026-12-12）
    from hydra.utils import instantiate
    from omegaconf import DictConfig
    import yaml
    vcw = instantiate(DictConfig(yaml.safe_load(open("configs/v2/vc_wrapper.yaml", "r"))))
    # zero_shot: 学習しないで、Seed-VC の元の重みと見本の声だけで変換する（仮の声。2026-12-13）
    vcw.load_checkpoints(cfm_checkpoint_path=None if S.get("zero_shot") else CKPT)  # AR は使わないが、読み込みの都合で元の重みを読む
    vcw.to(dev).eval()
    SR = vcw.sr

    @torch.no_grad()
    def prepare_ref():
        """見本の声の準備（起動時と差し替えのときに1回だけ）"""
        global _mel2, _style2, _prompt
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _ref = torch.tensor(librosa.load(REF_WAV, sr=SR)[0][: int(SR * min(PROMPT_SEC, 25))]).float().to(dev)[None]
            _r16 = torchaudio.functional.resample(_ref, SR, 16000)
            _mel2 = vcw.mel_fn(_ref)
            _style2 = vcw.compute_style(_r16)
            _prompt = vcw.cfm_length_regulator(vcw._process_content_features(_r16, is_narrow=False),
                                               ylens=torch.LongTensor([_mel2.size(2)]).to(dev))[0]

    def load_weights():
        """学習した CFM だけを読み直す（同じ形のモデルなので、そのまま上書きできる）"""
        vcw.load_checkpoints(cfm_checkpoint_path=None if S.get("zero_shot") else CKPT)
        vcw.to(dev).eval()

    prepare_ref()

    @torch.no_grad()
    def convert(x):
        s = torch.from_numpy(x).float().to(dev)[None]
        with lock:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                idx = vcw._process_content_features(torchaudio.functional.resample(s, SR, 16000), is_narrow=False)
                mel_len = vcw.mel_fn(s).size(2)
                cond = vcw.cfm_length_regulator(idx, ylens=torch.LongTensor([mel_len]).to(dev))[0]
            cat = torch.cat([_prompt, cond], dim=1)
            with torch.autocast(device_type="cuda", dtype=torch.float32):  # V2 は CFM を float32 で動かす作り
                vc = vcw.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(dev), _mel2, _style2, STEPS,
                                       inference_cfg_rate=[CFG, CFG])
            vc = vc[:, :, _mel2.size(-1):cat.size(1)]
            return vcw.vocoder(vc.float()).squeeze().float().cpu().numpy()
else:
    spec = importlib.util.spec_from_file_location("rtgui", os.path.join(SVC_DIR, "real-time-gui.py"))
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)  # GUI 部分は if __name__ == "__main__" の中なので読み込まれない
    rt.device = dev
    model_set = rt.load_models(SimpleNamespace(checkpoint_path=CKPT, config_path=S["config"], fp16=True))
    SR = model_set[-1]["sampling_rate"]
    ZC = SR // 50
    ref = librosa.load(REF_WAV, sr=SR)[0]
    load_weights = prepare_ref = None  # この形は差し替えに対応しない（立ち上げ直す）

    def convert(x):
        """かたまり全体を一度に変換（最後に 20ms の無音を足すのは、custom_infer が末尾 0 コマだと空を返すため）"""
        n = int(np.ceil(len(x) / ZC)) * ZC
        x = np.pad(x, (0, n - len(x) + ZC))
        x16 = librosa.resample(x, orig_sr=SR, target_sr=16000)
        with lock, contextlib.redirect_stdout(io.StringIO()):
            w = rt.custom_infer(model_set, ref, REF_WAV, torch.from_numpy(x16).cuda(), len(x16), 0, 1, n // ZC,
                                STEPS, CFG, PROMPT_SEC, 0.0)
        return w.float().cpu().numpy()


def swap():
    """止めずに声を差し替える（2026-12-15）。同じ形（mode・config）のモデルのときだけ。
    立ち上げ直すと土台のモデルの読み込みからやり直しで約1分かかっていた。成功なら None、できなければ理由"""
    global STEPS, CFG, PROMPT_SEC
    new = dict(DEFAULTS)
    if SETTINGS_PATH and os.path.exists(SETTINGS_PATH):
        new.update(json.load(open(SETTINGS_PATH, encoding="utf-8")))
    if load_weights is None or new["mode"] != S["mode"] or new.get("config") != S.get("config"):
        return "形の違うモデル"
    with lock:  # 差し替えの間の変換は待たせる
        S.clear()
        S.update(new)
        STEPS, CFG, PROMPT_SEC = int(S["steps"]), float(S["cfg"]), float(S["prompt_sec"])
        load_weights()
        prepare_ref()
    convert((np.random.default_rng(0).standard_normal(int(1.5 * SR)) * 0.05).astype(np.float32))  # 動くか確かめる
    return None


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
        if self.path == "/swap":
            try:
                t = time.time()
                why = swap()
                if why:
                    return self._send(409, why.encode(), "text/plain")
                print(f"🎙️ 声を差し替えました（{time.time() - t:.1f}秒, {S.get('id')}）", flush=True)
                return self._send(200, json.dumps({"ok": True, "sec": time.time() - t}).encode(), "application/json")
            except Exception as e:  # 途中で失敗したら中身が混ざっているかもしれない → 呼んだ側が立ち上げ直す
                return self._send(500, f"{type(e).__name__}: {e}".encode(), "text/plain")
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
