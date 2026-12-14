"""
from_video.py - ふだんの様子を撮った動画1本から、本人の声（声の学習用）と顔写真の候補を取り出す

  1. 動画の音を、声の特徴（ECAPA）で話している人ごとに分ける
  2. 人ごとに 見本_人N.wav を書き出す（家族が聞いて、本人がどれかを選ぶ）
  3. --pick N を付けて流し直すと、その人の声を学習用の文（1.5〜12秒）に切り出し、見本の声 ref.wav も作る
  4. 動画のコマから、顔が大きく正面に映ってぶれていないものを 顔の候補_1〜3.jpg に書き出す

使い方:
  python voice_tools/from_video.py <動画> <出力フォルダ>            … 人ごとに分けて見本を作る
  python voice_tools/from_video.py <動画> <出力フォルダ> --pick 0   … 人0 の声を学習用に切り出す
必要: ffmpeg、speechbrain（ECAPA）、torchaudio、soundfile、opencv-python
（2026-12-04 試しの会話 2人・3人の4本で、集めた声への他人の混ざり 0%、本人の声のうち集めた割合 65〜81%）
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

SR = 16000          # 人を見分けるときの音
WIN, HOP = 1.5, 0.5  # 声の特徴を出す窓（秒）
THR, ABSORB = 0.45, 0.4  # まとめる近さ／小さなまとまりを大きなまとまりへ入れる近さ（試しの会話で決めた）
FRAME = 0.03
VOICE_K = 2.0   # 声ありとする大きさ（静かな所の何倍）
EDGE = 0.05     # 人が替わる境目で削る長さ（秒）
GAP = 0.4       # これ以上の無音で区切る（秒）


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def extract_audio(video, path, sr):
    run(["ffmpeg", "-y", "-i", video, "-vn", "-ac", "1", "-ar", str(sr), path])
    return sf.read(path, dtype="float32")[0]


def voiced_mask(a, sr):
    f = int(FRAME * sr)
    e = np.array([np.sqrt(np.mean(a[i:i + f] ** 2)) for i in range(0, len(a) - f, f)])
    m = np.repeat(e > np.percentile(e, 20) * VOICE_K, f)[:len(a)]
    return np.pad(m, (0, len(a) - len(m)))


def load_encoder(savedir):
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    return EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=savedir,
                                          run_opts={"device": "cuda" if _cuda() else "cpu"}, local_strategy=LocalStrategy.COPY)


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def embed(enc, a, starts):
    import torch
    W = int(WIN * SR); out = []
    for i in range(0, len(starts), 64):
        xs = torch.from_numpy(np.stack([a[s:s + W] for s in starts[i:i + 64]]))
        with torch.no_grad():
            out.append(enc.encode_batch(xs).squeeze(1).cpu().numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def cluster(e):
    """平均どうしが近いものから順にまとめ、近さが THR を下回ったら止める。小さなまとまりは近い大きなまとまりへ"""
    groups = [[i] for i in range(len(e))]
    cent = [e[i] for i in range(len(e))]
    while len(groups) > 1:
        C = np.stack(cent); C = C / np.linalg.norm(C, axis=1, keepdims=True)
        s = C @ C.T; np.fill_diagonal(s, -1)
        i, j = np.unravel_index(np.argmax(s), s.shape)
        if s[i, j] < THR:
            break
        groups[i] += groups[j]; cent[i] = e[groups[i]].mean(0)
        del groups[j]; del cent[j]
    lab = np.zeros(len(e), int)
    for k, g in enumerate(groups):
        lab[g] = k
    sizes = np.bincount(lab)
    big = [k for k in range(len(sizes)) if sizes[k] >= max(3, 0.05 * len(e))]
    C = {k: e[lab == k].mean(0) for k in big}
    for k in range(len(sizes)):
        if k in big or sizes[k] == 0 or not big:
            continue
        c = e[lab == k].mean(0)
        sims = {b: float(c @ C[b] / np.linalg.norm(C[b]) / np.linalg.norm(c)) for b in big}
        b = max(sims, key=sims.get)
        lab[lab == k] = b if sims[b] > ABSORB else -1
    # 話している長さの順に 0, 1, 2 … と番号を付け直す
    order = sorted({int(k) for k in lab if k >= 0}, key=lambda k: -np.sum(lab == k))
    remap = {k: n for n, k in enumerate(order)}
    return np.array([remap.get(int(k), -1) for k in lab])


def speaker_segments(a, voiced, starts, lab):
    """窓のラベルをコマ（30ms）ごとの多数決にし、同じ人が続く声の区間（秒）にする。人が替わる境目は EDGE 秒ずつ削る"""
    f = int(FRAME * SR); n = len(a) // f
    votes = {}
    for s, k in zip(starts, lab):
        if k < 0:
            continue
        for t in range(s // f, min(n, (s + int(WIN * SR)) // f)):
            votes.setdefault(t, []).append(k)
    who = np.full(n, -1)
    for t, v in votes.items():
        if voiced[t * f]:
            who[t] = np.bincount(v).argmax()
    # 文の頭と終わりは窓に入らず誰か決まらないので、1秒以内にある一番近い決まったコマの人にする
    lab_t = np.where(who >= 0)[0]
    if len(lab_t):
        for t in range(n):
            if who[t] < 0 and voiced[t * f]:
                j = np.searchsorted(lab_t, t)
                near = [lab_t[x] for x in (j - 1, j) if 0 <= x < len(lab_t)]
                best = min(near, key=lambda u: abs(u - t))
                if abs(best - t) * FRAME <= 1.0:
                    who[t] = who[best]
    segs, t = [], 0
    while t < n:
        if who[t] < 0:
            t += 1; continue
        k, u, gap = who[t], t, 0
        while u < n and gap < int(GAP / FRAME):  # GAP 秒以上の無音か、別の人で区切る
            if who[u] == k:
                gap = 0
            elif who[u] >= 0:
                break
            else:
                gap += 1
            u += 1
        end = u - gap
        segs.append((int(k), t * FRAME + EDGE, end * FRAME - EDGE))
        t = u
    return [(k, s, e) for k, s, e in segs if e - s >= 1.0]


def split_long(s, e, maxlen=12.0):
    out = []
    while e - s > maxlen:
        out.append((s, s + maxlen * 0.8)); s += maxlen * 0.8
    out.append((s, e))
    return out


def has_moving_picture(video):
    """動く絵があるか。mp3 などのジャケット画像（attached_pic）は絵に数えない"""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                        "stream=codec_type:stream_disposition=attached_pic", "-of", "csv=p=0", video],
                       capture_output=True, text=True, timeout=60)
    return any(l.strip().startswith("video") and not l.strip().endswith(",1") for l in r.stdout.splitlines())


def face_candidates(video, outdir, n=3, times=None):
    """0.5秒おきにコマを見て、顔が大きく・真ん中にあり・ぶれていないものを選ぶ（同じ場面からは1枚）。
    times（秒の並び）を渡すと、その時刻のコマだけを見る。本人を選んだときは、本人が話し始める少し前を渡す
    （その人の顔が映っていて、口が閉じていることが多い。2人の動画で相手の顔が選ばれていた、2026-12-10）"""
    import cv2
    # 音声だけのファイル（wav・mp3・m4a など）には絵がない。cv2 に渡すと終わらずに回り続けたので、先に確かめる（2026-12-14）
    if not has_moving_picture(video):
        return []
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * 0.5)))
    want = None if times is None else {int(round(t * fps)) for t in times if t >= 0}
    cands, i = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if (i % step == 0) if want is None else (i in want):
            ok, img = cap.retrieve()
            if ok:
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = det.detectMultiScale(g, 1.1, 5, minSize=(80, 80))
                if len(faces) == 1:
                    x, y, w, h = faces[0]
                    sharp = cv2.Laplacian(g[y:y + h, x:x + w], cv2.CV_64F).var()
                    H, W = g.shape
                    center = 1 - abs((x + w / 2) / W - 0.5) - abs((y + h / 2) / H - 0.45)
                    cands.append((w * h / (W * H) * np.log1p(sharp) * max(center, 0.1), i / fps, img))
        i += 1
    cap.release()
    cands.sort(key=lambda c: -c[0])
    picked = []
    gap = 3.0 if want is None else 0.5
    for c in cands:
        if all(abs(c[1] - p[1]) > gap for p in picked):
            picked.append(c)
        if len(picked) == n:
            break
    for k, (score, t, img) in enumerate(picked, 1):
        # cv2.imwrite は Windows で日本語の入ったパスに書けず、何も言わずに失敗するので、バイト列にしてから書く
        ok, buf = cv2.imencode(".jpg", img)
        if ok:
            with open(os.path.join(outdir, f"顔の候補_{k}.jpg"), "wb") as fh:
                fh.write(buf.tobytes())
    return [{"file": f"顔の候補_{k}.jpg", "time_sec": round(t, 1), "score": round(float(s), 4)} for k, (s, t, _) in enumerate(picked, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("outdir")
    ap.add_argument("--pick", type=int, default=None, help="本人の番号（見本_人N.wav の N）")
    ap.add_argument("--ecapa-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "voice_data", "work", "ecapa"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    a = extract_audio(args.video, os.path.join(args.outdir, "_音16k.wav"), SR)
    hi = extract_audio(args.video, os.path.join(args.outdir, "_音44k.wav"), 44100)
    voiced = voiced_mask(a, SR)
    W = int(WIN * SR)
    starts = [s for s in range(0, len(a) - W, int(HOP * SR)) if voiced[s:s + W].mean() > 0.6]
    if len(starts) < 5:
        sys.exit("声がほとんど見つかりませんでした")
    enc = load_encoder(args.ecapa_dir)
    lab = cluster(embed(enc, a, starts))
    segs = speaker_segments(a, voiced, starts, lab)
    people = {}
    for k in sorted({k for k, _, _ in segs}):
        mine = [(s, e) for kk, s, e in segs if kk == k]
        people[k] = {"seconds": round(sum(e - s for s, e in mine), 1), "segments": len(mine)}
        # 見本: 長い区間から合わせて約10秒
        buf = []
        for s, e in sorted(mine, key=lambda x: -(x[1] - x[0])):
            buf.append(hi[int(s * 44100):int(e * 44100)]); buf.append(np.zeros(int(0.3 * 44100), np.float32))
            if sum(len(b) for b in buf) > 10 * 44100:
                break
        sf.write(os.path.join(args.outdir, f"見本_人{k}.wav"), np.concatenate(buf), 44100)
    if args.pick is None:
        info = {"people": people, "faces": face_candidates(args.video, args.outdir)}
    else:
        mine = [(s, e) for kk, s, e in segs if kk == args.pick]
        before = [s - d for s, _ in mine for d in (0.2, 0.4, 0.6)]  # 本人が話し始める少し前
        info = {"people": people, "faces": face_candidates(args.video, args.outdir, times=before)}
        ds = os.path.join(args.outdir, "dataset"); os.makedirs(ds, exist_ok=True)
        n = 0
        for s, e in mine:
            for s2, e2 in split_long(s, e):
                if e2 - s2 >= 1.5:
                    n += 1
                    sf.write(os.path.join(ds, f"v_{n:03d}.wav"), hi[int(s2 * 44100):int(e2 * 44100)], 44100)
        # 見本の声: 長い区間から順につないで15秒（6秒だと声の高さがずれる。2026-12-10 の試験）
        ref = np.concatenate([hi[int(s * 44100):int(e * 44100)] for s, e in sorted(mine, key=lambda x: x[0] - x[1])])
        sf.write(os.path.join(args.outdir, "ref.wav"), ref[: 15 * 44100], 44100)
        info["dataset"] = {"pick": args.pick, "clips": n, "seconds": people[args.pick]["seconds"]}
    json.dump(info, open(os.path.join(args.outdir, "結果.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for f in ("_音16k.wav", "_音44k.wav"):
        os.remove(os.path.join(args.outdir, f))
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
