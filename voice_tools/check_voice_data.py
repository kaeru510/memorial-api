"""
check_voice_data.py - 声の学習に入れる前のデータの確かめと、学習した声の確かめ（準備のページから呼ぶ。2026-12-12）

  python voice_tools/check_voice_data.py data <作業フォルダ>
      from_video.py --pick のあとのフォルダ（dataset/、ref.wav、顔の候補_*.jpg）を見て、
      声の長さ・雑音・音割れ・ほかの人の声の混ざり・顔の大きさ を ○△✕ で返す。
      ほかの人の声らしい文は dataset_外した/ へ移す（学習に入れない）。
  python voice_tools/check_voice_data.py test <変換した声.wav> <元の声.wav> <本人の見本.wav>
      学習した声が本人に似ているか（声の特徴 ECAPA の近さ）を、変換する前の声と比べて返す。

結果は最後の行に JSON で出す。levels: ok / warn / ng。ng の項目があれば学習に進めない（声の項目だけ。顔は声と別）。
目安の数字は、RAVDESS の俳優の動画と、それに雑音を混ぜた・短く切った・小さくした動画で決めた（2026-12-12）。
"""
import glob
import json
import os
import shutil
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ECAPA_DIR = os.path.join(HERE, "..", "voice_data", "work", "ecapa")

# 目安（RAVDESS と、それを悪くした動画で決めた）
LEN_OK, LEN_WARN = 120.0, 60.0      # 本人の声の合計（秒）
SNR_OK, SNR_WARN = 25.0, 17.0       # 声の大きさと静かな所の差（dB、文ごとの中央値）。山田さんの家での録音44個（この声で 2d を学習）が 30、スタジオ 58、雑音を混ぜると 18〜22
CLIP_OK, CLIP_WARN = 0.0005, 0.005  # 音割れしたサンプルの割合
MIX_THR = 0.45                      # 文の声の特徴が本人の平均からこれより遠ければ、ほかの人の声として外す
MIX_OK, MIX_WARN = 0.10, 0.30       # 外した文の割合
FACE_OK, FACE_WARN = 200, 100       # 顔の高さ（画素）
SIM_OK, SIM_WARN = 0.60, 0.45       # 学習した声と本人の見本の近さ


def level(v, ok, warn, higher_better=True):
    if higher_better:
        return "ok" if v >= ok else "warn" if v >= warn else "ng"
    return "ok" if v <= ok else "warn" if v <= warn else "ng"


def snr_db(x, sr):
    f = int(0.03 * sr)
    e = np.array([np.sqrt(np.mean(x[i:i + f] ** 2)) + 1e-7 for i in range(0, len(x) - f, f)])
    if len(e) < 5:
        return 0.0
    db = 20 * np.log10(e)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def encoder():
    from from_video import load_encoder
    return load_encoder(ECAPA_DIR)


def emb(enc, x, sr):
    import torch
    from math import gcd
    from scipy.signal import resample_poly
    if sr != 16000:
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g)
    with torch.no_grad():
        e = enc.encode_batch(torch.from_numpy(x[None].astype(np.float32))).squeeze().cpu().numpy()
    return e / np.linalg.norm(e)


def check_data(outdir):
    ds = os.path.join(outdir, "dataset")
    files = sorted(glob.glob(os.path.join(ds, "*.wav")))
    if not files:
        return {"checks": [{"key": "length", "name": "本人の声の長さ", "level": "ng", "value": "0秒",
                            "msg": "本人の声が取り出せませんでした。本人がもっと話している動画を入れてください"}]}
    enc = encoder()
    clips = []
    for f in files:
        x, sr = sf.read(f, dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        clips.append((f, x, sr))
    E = np.stack([emb(enc, x, sr) for _, x, sr in clips])
    center = E.mean(0)
    center /= np.linalg.norm(center)
    sims = E @ center
    removed = [c for c, s in zip(clips, sims) if s < MIX_THR]
    kept = [c for c, s in zip(clips, sims) if s >= MIX_THR]
    if removed:
        out = os.path.join(outdir, "dataset_外した")
        os.makedirs(out, exist_ok=True)
        for f, _, _ in removed:
            shutil.move(f, os.path.join(out, os.path.basename(f)))
    total = sum(len(x) / sr for _, x, sr in kept)
    snr = float(np.median([snr_db(x, sr) for _, x, sr in kept])) if kept else 0.0
    clip = float(np.mean(np.concatenate([np.abs(x) > 0.99 for _, x, _ in kept]))) if kept else 0.0
    mix = len(removed) / len(clips)

    checks = [
        {"key": "length", "name": "本人の声の長さ", "level": level(total, LEN_OK, LEN_WARN), "value": f"{total:.0f}秒（{len(kept)}文）",
         "msg": {"ok": "十分です", "warn": f"少なめです。{LEN_OK:.0f}秒以上あると似やすくなります（もう1本足すと良い）",
                 "ng": f"足りません。本人の声が{LEN_WARN:.0f}秒以上入った動画を足してください"}},
        {"key": "noise", "name": "雑音・音楽", "level": level(snr, SNR_OK, SNR_WARN), "value": f"{snr:.0f} dB",
         "msg": {"ok": "声がはっきり録れています", "warn": "雑音や音楽がやや多めです。静かな所の動画があれば、そちらが良い",
                 "ng": "雑音や音楽が多すぎます。雑音が声に入ってしまうので、静かな所の動画にしてください"}},
        {"key": "clip", "name": "音割れ", "level": level(clip, CLIP_OK, CLIP_WARN, higher_better=False), "value": f"{clip * 100:.2f}%",
         "msg": {"ok": "音割れはありません", "warn": "少し音割れがあります", "ng": "音割れが多く、声がにごります。別の動画にしてください"}},
        {"key": "mix", "name": "ほかの人の声の混ざり", "level": level(mix, MIX_OK, MIX_WARN, higher_better=False),
         "value": f"{len(removed)}文を外しました（{mix * 100:.0f}%）",
         "msg": {"ok": "本人の声だけになっています", "warn": "ほかの人の声らしい文が多めでした（外してあります）。選んだ人が合っているか見本で確かめてください",
                 "ng": "声が混ざりすぎて、本人の声を分けきれません。本人が1人で話している場面の多い動画にしてください"}},
    ]
    for c in checks:
        c["msg"] = c["msg"][c["level"]]
    return {"checks": checks, "face": check_faces(outdir), "clips": len(kept), "seconds": round(total, 1)}


def check_faces(outdir):
    import cv2
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    best, shape = 0, None
    for f in sorted(glob.glob(os.path.join(outdir, "顔の候補_*.jpg"))):
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        shape = img.shape
        faces = det.detectMultiScale(img, 1.1, 5, minSize=(40, 40))
        if len(faces):
            best = max(best, int(max(h for _, _, _, h in faces)))
    lv = level(best, FACE_OK, FACE_WARN) if best else "ng"
    msg = {"ok": "顔が大きく映っています", "warn": "顔が小さめで、口元がぼやけやすいです。顔が大きく映った写真か動画があれば、そちらが良い",
           "ng": "顔が見つからないか、小さすぎます。顔写真を別に入れてください"}[lv]
    size = f"顔の高さ {best}画素" + (f"（動画 {shape[1]}×{shape[0]}）" if shape else "")
    return {"key": "face", "name": "顔の大きさ", "level": lv, "value": size, "msg": msg}


def check_test(conv, src, ref):
    enc = encoder()
    e = {}
    for k, p in (("conv", conv), ("src", src), ("ref", ref)):
        x, sr = sf.read(p, dtype="float32")
        e[k] = emb(enc, x.mean(1) if x.ndim > 1 else x, sr)
    sim, base = float(e["conv"] @ e["ref"]), float(e["src"] @ e["ref"])
    lv = level(sim, SIM_OK, SIM_WARN)
    msg = {"ok": "本人の声に近くなっています。聞いて確かめてください",
           "warn": "本人の声に少し近づきましたが、まだ遠めです。聞いて違和感があれば、本人の声が多い動画を足してください",
           "ng": "本人の声に近づいていません。選んだ人が合っているか、データを見直してください"}[lv]
    return {"key": "sim", "name": "本人の声との近さ", "level": lv, "value": f"{sim:.2f}（変換前 {base:.2f}）", "msg": msg,
            "sim": round(sim, 3), "base": round(base, 3)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "data":
        res = check_data(sys.argv[2])
    else:
        res = check_test(*sys.argv[2:5])
    print(json.dumps(res, ensure_ascii=False))
