"""
video_to_voice.py - ふだんの様子の動画1本から、アバターの声と顔を1回で用意する（手作業をなくす）

  1回目: python voice_tools/video_to_voice.py <動画> <作業フォルダ>
         → 話している人ごとに 見本_人N.wav と 顔の候補 を書き出す。家族が聞いて、本人が何番かを選ぶ
  2回目: python voice_tools/video_to_voice.py <動画> <作業フォルダ> --pick N [--face 1] [--steps 1000]
         → 本人の声を学習用の文に切り出し、Colab に送って声を学習（Seed-VC V2 の声の質、2d の形）、
           終わればそのまま学習した声で話す。--face を付けると、続けてその顔の候補でアバター（口パク・待機の動き）も作り直す

Colab はアプリのサーバー（colab_server.py）が動いていること。URL は .env の NTFY_TOPIC から受け取る（--colab で指定も可）。
学習したモデルは Colab と Google Drive に置き、手元には設定（voice_data/seedvc_live/settings.json）だけを書く。
"""
import argparse
import io
import json
import os
import subprocess
import sys
import time
import zipfile

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
H = {"ngrok-skip-browser-warning": "true"}


def colab_url(arg):
    if arg:
        return arg.rstrip("/")
    env = dict(l.strip().split("=", 1) for l in open(os.path.join(ROOT, ".env"), encoding="utf-8") if "=" in l and not l.startswith("#"))
    topic = os.environ.get("NTFY_TOPIC") or env.get("NTFY_TOPIC")
    r = requests.get(f"https://ntfy.sh/{topic}/json", params={"poll": "1", "since": "12h"}, timeout=10)
    msgs = [json.loads(l) for l in r.text.splitlines() if l.strip()]
    urls = [m.get("message", "").strip() for m in msgs if m.get("event") == "message" and m.get("message", "").startswith("https://")]
    if not urls:
        sys.exit("Colab の URL が見つかりません（Colab のサーバーを起動してから。--colab で指定もできます）")
    return urls[-1].rstrip("/")


def wait(url, path, done_states=("done", "error"), every=15, limit=3600):
    t0, last = time.time(), None
    while time.time() - t0 < limit:
        time.sleep(every)
        try:
            st = requests.get(url + path, headers=H, timeout=20).json()
        except Exception as e:
            print(f"  （確認に失敗、続けます: {type(e).__name__}）")
            continue
        if st.get("detail") != last:
            print(f"  {time.time() - t0:5.0f}秒 {st.get('detail')}", flush=True)
            last = st.get("detail")
        if st.get("state") in done_states:
            return st
    return {"state": "error", "detail": "時間切れ"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("outdir")
    ap.add_argument("--pick", type=int)
    ap.add_argument("--face", type=int, help="アバターに使う顔の候補の番号（顔の候補_N.jpg）")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--colab")
    a = ap.parse_args()

    cmd = [sys.executable, os.path.join(HERE, "from_video.py"), a.video, a.outdir] + (["--pick", str(a.pick)] if a.pick is not None else [])
    print("1. 動画から声と顔を取り出しています...", flush=True)
    subprocess.run(cmd, check=True)
    info = json.load(open(os.path.join(a.outdir, "結果.json"), encoding="utf-8"))
    if a.pick is None:
        print("\n話している人ごとに分けました。見本を聞いて、本人の番号を --pick に入れて流し直してください:")
        for k, p in info["people"].items():
            print(f"  人{k}: {p.get('seconds', 0):.0f}秒  → {os.path.join(a.outdir, f'見本_人{k}.wav')}（{p.get('segments', 0)}区間）")
        print(f"顔の候補: {a.outdir} の 顔の候補_*.jpg（--face に番号）")
        return

    url = colab_url(a.colab)
    ds = os.path.join(a.outdir, "dataset")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in sorted(os.listdir(ds)):
            z.write(os.path.join(ds, f), f)
        z.write(os.path.join(a.outdir, "ref.wav"), "ref.wav")
    print(f"2. 声の文 {info['dataset']['clips']}個（{info['dataset']['seconds']:.0f}秒）を Colab に送って学習します（{url}）", flush=True)
    r = requests.post(url + "/api/vc/train", files={"data": ("data.zip", buf.getvalue(), "application/zip")},
                      data={"steps": str(a.steps)}, headers=H, timeout=600)
    r.raise_for_status()
    run_id = r.json()["id"]
    st = wait(url, "/api/vc/train_status")
    if st.get("state") != "done":
        sys.exit(f"声の学習に失敗しました: {st.get('detail')}")
    vdir = os.path.join(ROOT, "voice_data", "seedvc_live")
    os.makedirs(vdir, exist_ok=True)
    json.dump({"id": run_id, "mode": "v2", "steps": 6, "cfg": 0.0, "prompt_sec": 15, "ctx_sec": 2.0, "first_seg": [1.8, 2.2],
               "model_on_colab": True, "video": os.path.basename(a.video), "clips": info["dataset"]["clips"]},
              open(os.path.join(vdir, "settings.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"✅ 声の学習が終わり、アプリは学習した声（{run_id}）で話します")
    if a.face:  # 学習と同時だと GPU を取り合うので、声のあとに
        face = os.path.join(a.outdir, f"顔の候補_{a.face}.jpg")
        print(f"3. 顔の候補_{a.face} でアバターを作り直します（T4 で約25分）", flush=True)
        with open(face, "rb") as f:
            requests.post(url + "/api/setup_avatar_start", files={"image": ("face.jpg", f, "image/jpeg")}, headers=H, timeout=60).raise_for_status()
        st = wait(url, "/api/setup_avatar_status", limit=3000)
        print("✅ アバターもできました" if st.get("state") == "done" else f"⚠️ アバター: {st.get('detail')}")


if __name__ == "__main__":
    main()
