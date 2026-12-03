"""
vc_stream_eval.py - Seed-VC のリアルタイム変換を、実際の流れと同じ細切れ処理で再現して測る

Seed-VC の real-time-gui.py の音声コールバック（マイク入力 → 0.18 秒ずつ変換 → SOLA でつなぐ）を
マイクなしで再現する。1切れごとの変換時間（GPU）を測り、つないだ音声を保存する。
Seed-VC 専用の環境（vc_lab.py が作る）で動かす。

python vc_stream_eval.py <seed-vc のフォルダ> <checkpoint（空なら事前学習モデル）> <入力wavのフォルダ> <見本wav> <出力フォルダ>
"""
import contextlib
import glob
import importlib.util
import io
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

SVC_DIR, CKPT, SRC_DIR, REF_WAV, OUT_DIR = sys.argv[1:6]
CONFIG = "configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml"
# Seed-VC の説明書の推奨値（リアルタイム用の小さいモデル）
P = dict(diffusion_steps=10, inference_cfg_rate=0.7, max_prompt_length=3.0, block_time=0.18,
         crossfade_time=0.04, extra_time_ce=2.5, extra_time=0.5, extra_time_right=0.02)
P.update(json.loads(os.environ.get("VC_PARAMS", "{}")))  # 設定を変えて試すとき（例: {"diffusion_steps": 6}）

os.chdir(SVC_DIR)
sys.path.insert(0, SVC_DIR)
import librosa
import soundfile as sf
import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location("rtgui", os.path.join(SVC_DIR, "real-time-gui.py"))
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)  # GUI 部分は if __name__ == "__main__" の中なので読み込まれない
rt.device = torch.device("cuda")
model_set = rt.load_models(SimpleNamespace(checkpoint_path=CKPT or None, config_path=CONFIG if CKPT else None, fp16=True))
sr = model_set[-1]["sampling_rate"]
ref = librosa.load(REF_WAV, sr=sr)[0]

zc = sr // 50
r = lambda t: int(np.round(t * sr / zc)) * zc
block, cross = r(P["block_time"]), r(P["crossfade_time"])
sola_buf, sola_search = min(cross, 4 * zc), zc
extra, extra_right = r(P["extra_time_ce"]), r(P["extra_time_right"])
block16 = 320 * block // zc
skip_head, skip_tail = extra // zc, extra_right // zc
return_length = (block + sola_buf + sola_search) // zc
fade_in = (torch.sin(0.5 * np.pi * torch.linspace(0.0, 1.0, steps=sola_buf, device="cuda")) ** 2)
fade_out = 1 - fade_in
algo_delay = P["block_time"] + P["crossfade_time"] + P["extra_time_right"] + 0.01  # GUI の Algorithm delay と同じ式


def convert(path):
    n = extra + cross + sola_search + block + extra_right
    inp = torch.zeros(n, device="cuda")
    inp_res = torch.zeros(320 * n // zc, device="cuda")
    sola_b = torch.zeros(sola_buf, device="cuda")
    src = librosa.load(path, sr=sr)[0]
    tail = int(np.ceil((extra_right + cross + 2 * block) / block)) * block  # 最後まで出し切るための無音
    src = np.concatenate([src, np.zeros(tail + (-len(src)) % block, dtype=np.float32)])
    outs, times = [], []
    for i in range(0, len(src), block):
        indata = src[i:i + block]
        inp[:-block] = inp[block:].clone()
        inp[-block:] = torch.from_numpy(indata).cuda()
        inp_res[:-block16] = inp_res[block16:].clone()
        inp_res[-320 * (block // zc + 1):] = torch.from_numpy(
            librosa.resample(inp[-block - 2 * zc:].cpu().numpy(), orig_sr=sr, target_sr=16000)[320:]).cuda()
        torch.cuda.synchronize()
        t = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            w = rt.custom_infer(model_set, ref, REF_WAV, inp_res, block16, skip_head, skip_tail, return_length,
                                P["diffusion_steps"], P["inference_cfg_rate"], P["max_prompt_length"],
                                P["extra_time_ce"] - P["extra_time"])
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        w = w.float()
        conv_in = w[None, None, :sola_buf + sola_search]
        nom = F.conv1d(conv_in, sola_b[None, None, :])
        den = torch.sqrt(F.conv1d(conv_in ** 2, torch.ones(1, 1, sola_buf, device="cuda")) + 1e-8)
        off = int(torch.argmax(nom[0, 0] / den[0, 0]).item())
        w = w[off:].clone()
        w[:sola_buf] = w[:sola_buf] * fade_in + sola_b * fade_out
        sola_b[:] = w[block:block + sola_buf]
        outs.append(w[:block].float().cpu().numpy())
    return np.concatenate(outs), times


os.makedirs(OUT_DIR, exist_ok=True)
files = sorted(glob.glob(os.path.join(SRC_DIR, "*.wav")))
files = [f for f in files if os.path.abspath(f) != os.path.abspath(REF_WAV)]
convert(files[0])  # 準備運転（GPU の初回は遅いので測らない）
res = []
for f in files:
    out, times = convert(f)
    name = os.path.splitext(os.path.basename(f))[0]
    sf.write(os.path.join(OUT_DIR, name + ".flac"), librosa.resample(out, orig_sr=sr, target_sr=16000), 16000)
    res.append(dict(name=name, chunk_ms=[round(t * 1000, 1) for t in times]))
    print(f"{name}: 1切れ 中央値 {np.median(times) * 1000:.0f} ms / 最大 {max(times) * 1000:.0f} ms", flush=True)
allt = np.concatenate([r_["chunk_ms"] for r_ in res])
summary = dict(params=P, algo_delay_s=round(algo_delay, 3), block_ms=P["block_time"] * 1000,
               chunk_ms_median=float(np.median(allt)), chunk_ms_p90=float(np.percentile(allt, 90)),
               chunk_ms_max=float(allt.max()), keeps_up=bool(np.percentile(allt, 90) < P["block_time"] * 1000),
               late_ratio=float(np.mean(allt > P["block_time"] * 1000)),  # 間に合わなかった切れの割合（途切れ）
               gpu=torch.cuda.get_device_name(0), files=res)
json.dump(summary, open(os.path.join(OUT_DIR, "times.json"), "w"), ensure_ascii=False, indent=1)
print(f"まとめ: 1切れ 中央値 {summary['chunk_ms_median']:.0f} ms（切れの長さ {P['block_time'] * 1000:.0f} ms）"
      f" → 遅れ {algo_delay * 1000:.0f} ms ＋ 変換時間", flush=True)
