"""vc_download.py - Colab で今使っている声（model.pth・ref.wav・settings.json）を手元に持ち帰る
1. アプリのボタンで起動した Colab なら、Colab の窓口（colab_launch）から直接受け取る（約10MB/秒、352MB で約35秒）
2. そうでなければトンネル経由。Cloudflare のトンネルは受け取りが遅く（約0.06MB/秒）、長い1回の受け取りは
   途中で切れる（2026-12-12、58MB で切れた）ので、16MB ずつ受け取り、切れたらその分だけ取り直す。"""
import os
import shutil
import time

import requests

CHUNK = 16 * 1024 * 1024
NAMES = ("model.pth", "ref.wav", "settings.json")


def download_file(url, name, dest, headers=None, tries=6, endpoint="/api/vc/file"):
    part = dest + ".part"
    with open(part, "wb") as f:
        off, total = 0, None
        while total is None or off < total:
            for k in range(tries):
                try:
                    r = requests.get(f"{url}{endpoint}/{name}", params={"offset": off, "size": CHUNK},
                                     headers=headers or {}, timeout=120)
                    r.raise_for_status()
                    total = int(r.headers["X-Total-Size"])
                    if len(r.content) != min(CHUNK, total - off):
                        raise IOError(f"{len(r.content)} バイトしか届きませんでした")
                    break
                except Exception:
                    if k == tries - 1:
                        raise
                    time.sleep(3 * (k + 1))
            f.write(r.content)
            off += len(r.content)
    os.replace(part, dest)


def download_direct(name, dest, folder="content/vc"):
    """Colab の窓口から /<folder>/<name> を受け取る。できなければ False"""
    try:
        import urllib.request
        import colab_launch
        if not colab_launch.ready()[0] or colab_launch.RUNTIME_ID not in colab_launch._runtimes():
            return False
        ci = colab_launch.call("get_runtime", {"name": f"runtimes/{colab_launch.RUNTIME_ID}"})["connectionInfo"]
        rq = urllib.request.Request(f"{ci['url'].rstrip('/')}/files/{folder}/{name}",
                                    headers={"X-Colab-Runtime-Proxy-Token": ci["token"]})
        with urllib.request.urlopen(rq, timeout=600) as r, open(dest + ".part", "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        os.replace(dest + ".part", dest)
        return True
    except Exception as e:
        print(f"ℹ️ Colab の窓口から受け取れませんでした（トンネルで受け取ります）: {e}", flush=True)
        return False


def download_all(url, dest_dir, headers=None):
    os.makedirs(dest_dir, exist_ok=True)
    for name in NAMES:
        dest = os.path.join(dest_dir, name)
        if not download_direct(name, dest):
            download_file(url.rstrip("/"), name, dest, headers)
