"""
avatar_pack.py - アバターを1つのファイル（ZIP）に書き出す・読み込む（別の PC で同じアバターを動かすため。2026-12-12）

書き出すもの（アバターの中身）:
  face/face.jpg                 顔の写真
  face/colab/                   口パクの元（通常ループ・顔の位置・表情ごとのループ）。Colab で約12分かけて作ったもの
  face/idle/                    ブラウザで流す待機動画
  voice/                        学習した声（model.pth・ref.wav・settings.json）
  persona/                      人柄（persona.json）・家族（people.json）・会話の記憶（logs/）
  manifest.json                 中身の一覧（ファイルごとの大きさと sha256）

読み込むと: 中身を確かめる → 今の中身を voice_data/avatar_backups/<日時>/ に写す → 入れ替える
→ Colab がつながっていれば顔と声を送る（顔は作り直さないので数十秒）。つながっていなければ、つないだときに送る。

顔の写し（voice_data/avatar_colab/）: Colab の顔のファイルの手元の写し。Colab を起動し直すと Colab の顔は消える
（ボタンで起動した Colab には Drive がない）ので、Colab の顔がこの写しと違えば送り直す（声のモデルと同じ考え方）。
"""
import hashlib
import json
import os
import shutil
import threading
import time
import zipfile

import requests
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

import vc_download

FORMAT, VERSION = "memorial-avatar", 1
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "voice_data")
COPY_DIR = os.environ.get("AVATAR_COPY_DIR", os.path.join(DATA, "avatar_colab"))
EXPORT_DIR = os.environ.get("AVATAR_EXPORT_DIR", os.path.join(DATA, "exports"))
BACKUP_DIR = os.environ.get("AVATAR_BACKUP_DIR", os.path.join(DATA, "avatar_backups"))
EMOTIONS = ("happy", "calm", "sad")
COLAB_FILES = ["base_avatar_loop.mp4", "base_avatar_cache.npz"] + [f"base_avatar_loop_{e}.mp4" for e in EMOTIONS]
IDLE_FILES = ["avatar_idle.mp4"] + [f"avatar_idle_{e}.mp4" for e in EMOTIONS]
VOICE_FILES = ["model.pth", "ref.wav", "settings.json"]

router = APIRouter()
CFG = {}  # main.py から: get_url, headers, vc_dir, upload_model, static_dir, face_path, brain_dir, set_idle, on_brain_changed
job = {"state": "idle", "kind": None, "detail": "", "file": None, "summary": None, "t": None}
_lock = threading.Lock()
_sync = {"busy": 0, "tried": set(), "running": False}
# 顔の写しを書き換える作業（見回りの受け取り・送り、読み込み）は1つずつ。同時に走ると作業用フォルダがぶつかる（2026-12-13 の試験で起きた）
_copy_lock = threading.Lock()


def init(**kw):
    CFG.update(kw)


# ------------------------------------------------------------------------------------------
# 顔の写しと Colab の顔をそろえる
# ------------------------------------------------------------------------------------------
class busy:
    """アバターを作り直している間は、写しと Colab の顔をそろえない（作りかけの顔を戻してしまうため）"""
    def __enter__(self):
        _sync["busy"] += 1

    def __exit__(self, *a):
        _sync["busy"] -= 1


def files_id(folder):
    """Colab の avatar_id() と同じ計算。同じ中身なら同じ名札になる"""
    h, found = hashlib.sha1(), False
    for name in COLAB_FILES:
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            continue
        fh = hashlib.sha1()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                fh.update(b)
        h.update(f"{name}:{fh.hexdigest()}\n".encode())
        found = True
    return h.hexdigest()[:16] if found else None


def copy_info():
    try:
        return json.load(open(os.path.join(COPY_DIR, "avatar.json"), encoding="utf-8"))
    except Exception:
        return None


def fetch_copy(url):
    """Colab の今の顔を手元の写しに持ち帰る"""
    h = CFG.get("headers") or {}
    info = requests.get(f"{url}/api/avatar/info", headers=h, timeout=60).json()
    if not info.get("frames"):
        raise RuntimeError("Colab に顔がまだありません")
    tmp = COPY_DIR + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for name in info.get("files", {}):
        dest = os.path.join(tmp, name)
        if not vc_download.download_direct(name, dest, folder="content"):
            vc_download.download_file(url, name, dest, h, endpoint="/api/avatar/file")
    if files_id(tmp) != info.get("id"):  # 窓口が別の Colab のものだった、など
        for name in info.get("files", {}):
            vc_download.download_file(url, name, os.path.join(tmp, name), h, endpoint="/api/avatar/file")
        if files_id(tmp) != info.get("id"):
            raise RuntimeError("持ち帰った顔のファイルが Colab のものと一致しません")
    keep = {k: info.get(k) for k in ("frames", "fps", "emotions", "emotion_presets", "motion_settings", "id")}
    keep["saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(keep, open(os.path.join(tmp, "avatar.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    shutil.rmtree(COPY_DIR, ignore_errors=True)
    os.replace(tmp, COPY_DIR)
    print(f"💾 Colab の顔を手元に写しました（{keep['frames']} コマ、表情: {keep['emotions']}）", flush=True)
    return keep


def push_copy(url):
    """手元の写しを Colab に送り、その顔に切り替えてもらう（作り直さない）"""
    info = copy_info() or {}
    opened = [open(os.path.join(COPY_DIR, n), "rb") for n in COLAB_FILES if os.path.exists(os.path.join(COPY_DIR, n))]
    try:
        files = [("files", (os.path.basename(f.name), f, "application/octet-stream")) for f in opened]
        t = time.time()
        r = requests.post(f"{url}/api/avatar/restore", files=files,
                          data={"presets": json.dumps(info.get("emotion_presets") or {}, ensure_ascii=False)},
                          headers=CFG.get("headers") or {}, timeout=900)
    finally:
        for f in opened:
            f.close()
    if not r.ok:
        raise RuntimeError(f"Colab が受け取りませんでした: HTTP {r.status_code} {r.text[:200]}")
    got = r.json()
    print(f"📤 手元の顔を Colab に送りました（{time.time() - t:.0f}秒、{got.get('frames')} コマ、表情: {got.get('emotions')}）", flush=True)
    if CFG.get("set_idle") and got.get("frames"):
        CFG["set_idle"](got["frames"], got.get("fps", 25.0))
    return got


def check_colab(url, status):
    """main.py の Colab の見回り（15秒おき）から呼ぶ。status は /api/tts_status の avatar"""
    if not url or not status or _sync["busy"] or status.get("busy") or _sync["running"] or job["state"] == "running":
        return
    have = copy_info()
    if have and status.get("id") == have.get("id"):
        return
    key = (url, have.get("id") if have else None, status.get("id"))
    if key in _sync["tried"]:  # 失敗したものは同じ組み合わせで何度も繰り返さない
        return
    _sync["tried"].add(key)

    def work():
        _sync["running"] = True
        try:
            with _copy_lock:
                now = copy_info()
                if (now or {}).get("id") != (have or {}).get("id") or job["state"] == "running":
                    return  # 待っている間に読み込みなどで写しが変わった。次の見回りで考え直す
                if have:
                    push_copy(url)
                elif status.get("frames"):
                    fetch_copy(url)
        except Exception as e:
            print(f"⚠️ 顔の写しと Colab をそろえられませんでした: {e}", flush=True)
        finally:
            _sync["running"] = False
    threading.Thread(target=work, daemon=True).start()


def refresh_copy_after_setup():
    """アバターを作り直した直後に呼ぶ。古い顔の写しはすぐ消し（見回りが古い顔を送り返さないように）、
    新しい顔の写しは裏で受け取る（トンネル経由だと数分かかるので返事を待たせない）"""
    shutil.rmtree(COPY_DIR, ignore_errors=True)
    _sync["busy"] += 1

    def work():
        try:
            with _copy_lock:
                fetch_copy(CFG["get_url"]())
        except Exception as e:
            print(f"⚠️ 新しい顔を手元に写せませんでした（次の見回りでもう一度）: {e}", flush=True)
        finally:
            _sync["busy"] -= 1
    threading.Thread(target=work, daemon=True).start()


# ------------------------------------------------------------------------------------------
# 書き出し
# ------------------------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def current_items():
    """(ZIP の中の名前, 手元のファイル) の一覧"""
    items = []
    add = lambda arc, p: os.path.exists(p) and items.append((arc, p))
    add("face/face.jpg", CFG["face_path"])
    for n in COLAB_FILES + ["avatar.json"]:
        add(f"face/colab/{n}", os.path.join(COPY_DIR, n))
    for n in IDLE_FILES:
        add(f"face/idle/{n}", os.path.join(CFG["static_dir"], n))
    for n in VOICE_FILES:
        add(f"voice/{n}", os.path.join(CFG["vc_dir"], n))
    b = CFG["brain_dir"]
    add("persona/persona.json", os.path.join(b, "persona.json"))
    add("persona/people.json", os.path.join(b, "people.json"))
    add("persona/shared_memory.json", os.path.join(b, "shared_memory.json"))  # ホームで見せてもらった思い出（2026-12-15）
    logs = os.path.join(b, "logs")
    if os.path.isdir(logs):
        for n in sorted(os.listdir(logs)):
            if n.endswith(".jsonl"):
                add(f"persona/logs/{n}", os.path.join(logs, n))
    return items


def summarize(names, avatar, people):
    return {
        "顔": "あり" if "face/face.jpg" in names else "なし",
        "口パクの元": f"{avatar.get('frames')} コマ" if avatar else "なし",
        "表情": "・".join({"happy": "うれしい", "calm": "おだやか", "sad": "かなしい"}.get(e, e)
                          for e in (avatar or {}).get("emotions") or []) or "なし",
        "学習した声": "あり" if "voice/model.pth" in names else "なし（読み上げの声）",
        "人柄": "あり" if "persona/persona.json" in names else "なし",
        "家族": "・".join(p.get("name", "?") for p in people.values()) if people else "なし",
        "会話の記憶": f"{sum(1 for n in names if n.startswith('persona/logs/'))} 人分",
    }


def export_worker(name):
    try:
        with _copy_lock:
            if not copy_info():
                job["detail"] = "Colab から顔を受け取っています..."
                fetch_copy(CFG["get_url"]())
        if CFG.get("sync_idle"):  # 待機動画は画面を開いたときにしか受け取らないので、最新にしてから入れる
            job["detail"] = "待機動画を最新にしています..."
            try:
                CFG["sync_idle"]()
            except Exception as e:
                print(f"ℹ️ 待機動画は手元のものを使います（Colab から受け取れませんでした: {e}）", flush=True)
        items = current_items()
        names = [a for a, _ in items]
        need = ["face/face.jpg", "face/colab/base_avatar_loop.mp4", "face/colab/base_avatar_cache.npz", "face/idle/avatar_idle.mp4"]
        miss = [n for n in need if n not in names]
        if miss:
            raise RuntimeError(f"足りないものがあります: {', '.join(miss)}")
        files = {}
        for i, (arc, p) in enumerate(items, 1):
            job["detail"] = f"確かめています {i}/{len(items)}"
            files[arc] = {"size": os.path.getsize(p), "sha256": sha256(p)}
        people = json.load(open(os.path.join(CFG["brain_dir"], "people.json"), encoding="utf-8")) \
            if "persona/people.json" in names else {}
        avatar = copy_info()
        manifest = {"format": FORMAT, "version": VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "avatar": {k: avatar.get(k) for k in ("frames", "fps", "emotions", "id")},
                    "summary": summarize(names, avatar, people), "files": files}
        os.makedirs(EXPORT_DIR, exist_ok=True)
        out = os.path.join(EXPORT_DIR, name)
        with zipfile.ZipFile(out + ".part", "w") as z:
            z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
            for i, (arc, p) in enumerate(items, 1):
                job["detail"] = f"まとめています {i}/{len(items)}"
                small = arc.endswith((".json", ".jsonl"))
                z.write(p, arc, compress_type=zipfile.ZIP_DEFLATED if small else zipfile.ZIP_STORED)
        os.replace(out + ".part", out)
        job.update(state="done", detail=f"書き出しました（{os.path.getsize(out) / 1e6:.0f} MB）", file=out,
                   summary=manifest["summary"])
        print(f"📦 アバターを書き出しました: {out}", flush=True)
    except Exception as e:
        job.update(state="error", detail=f"書き出せませんでした: {e}")


# ------------------------------------------------------------------------------------------
# 読み込み
# ------------------------------------------------------------------------------------------
def check_zip(path):
    """中身を確かめる。問題があれば例外。戻り値は manifest"""
    with zipfile.ZipFile(path) as z:
        try:
            m = json.loads(z.read("manifest.json"))
        except KeyError:
            raise RuntimeError("アバターのファイルではありません（manifest.json がない）")
        except ValueError:
            raise RuntimeError("アバターのファイルではありません（manifest.json が読めない）")
        if not isinstance(m, dict) or m.get("format") != FORMAT or not isinstance(m.get("files"), dict):
            raise RuntimeError("アバターのファイルではありません")
        if m.get("version", 0) > VERSION:
            raise RuntimeError(f"新しい版（{m.get('version')}）のファイルです。アプリを新しくしてください")
        allowed = (["face/face.jpg"] + [f"face/colab/{n}" for n in COLAB_FILES + ["avatar.json"]]
                   + [f"face/idle/{n}" for n in IDLE_FILES] + [f"voice/{n}" for n in VOICE_FILES]
                   + ["persona/persona.json", "persona/people.json", "persona/shared_memory.json"])
        for arc, meta in m["files"].items():
            ok = arc in allowed or (arc.startswith("persona/logs/") and arc.endswith(".jsonl")
                                    and "/" not in arc[len("persona/logs/"):] and ".." not in arc)
            if not ok:
                raise RuntimeError(f"知らないファイルが入っています: {arc}")
            h = hashlib.sha256()
            try:
                with z.open(arc) as f:
                    for b in iter(lambda: f.read(1 << 20), b""):
                        h.update(b)
            except KeyError:  # 一覧にあるのに ZIP の中にない（途中で切れたファイルなど）
                raise RuntimeError(f"{arc} がありません（ファイルが途中で切れている恐れがあります）")
            if not isinstance(meta, dict) or h.hexdigest() != meta.get("sha256"):
                raise RuntimeError(f"{arc} が壊れています（中身が一覧と合いません）")
        for need in ("face/face.jpg", "face/colab/base_avatar_loop.mp4", "face/colab/base_avatar_cache.npz"):
            if need not in m["files"]:
                raise RuntimeError(f"{need} がありません")
    return m


def install_targets():
    """(ZIP の中の名前 → 今の場所) の一覧（会話の記憶 logs/ と顔の写しは別に入れ替える）"""
    b = CFG["brain_dir"]
    targets = {"face/face.jpg": CFG["face_path"]}
    targets.update({f"face/idle/{n}": os.path.join(CFG["static_dir"], n) for n in IDLE_FILES})
    targets.update({f"voice/{n}": os.path.join(CFG["vc_dir"], n) for n in VOICE_FILES})
    targets.update({f"persona/{n}": os.path.join(b, n) for n in ("persona.json", "people.json", "shared_memory.json")})
    return targets


def logs_dir():
    return os.path.join(CFG["brain_dir"], "logs")


def backup_current():
    dest = os.path.join(BACKUP_DIR, time.strftime("%Y%m%d_%H%M%S"))
    for arc, p in current_items():
        d = os.path.join(dest, *arc.split("/"))
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(p, d)
    return dest


def import_worker(path):
    try:
        job["detail"] = "中身を確かめています..."
        m = check_zip(path)
        if _copy_lock.locked():
            job["detail"] = "Colab との顔の受け渡しが終わるのを待っています..."
        with _copy_lock:
            _import(path, m)
    except Exception as e:
        job.update(state="error", detail=f"読み込めませんでした: {e}")


def _import(path, m):
    job["detail"] = "今のアバターを写しに残しています..."
    backup = backup_current()
    job["detail"] = "入れ替えています..."
    b = CFG["brain_dir"]
    targets = install_targets()
    with zipfile.ZipFile(path) as z:
        # 顔の写しはまるごと入れ替え（前の顔の表情が残らないように）
        tmp = COPY_DIR + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for n in COLAB_FILES + ["avatar.json"]:
            if f"face/colab/{n}" in m["files"]:
                with z.open(f"face/colab/{n}") as src, open(os.path.join(tmp, n), "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
        shutil.rmtree(COPY_DIR, ignore_errors=True)
        os.replace(tmp, COPY_DIR)
        # 会話の記憶もまるごと入れ替え（前の人の記憶は写しにだけ残る）
        logs = os.path.join(b, "logs")
        shutil.rmtree(logs, ignore_errors=True)
        os.makedirs(logs, exist_ok=True)
        for arc in m["files"]:
            dest = targets.get(arc) or (os.path.join(logs, arc.split("/")[-1]) if arc.startswith("persona/logs/") else None)
            if not dest:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(arc) as src, open(dest + ".part", "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            os.replace(dest + ".part", dest)
        # 中にないもの（人柄・家族・声）は前のものを残さない
        for arc, dest in targets.items():
            if arc.startswith(("persona/", "voice/")) and arc not in m["files"] and os.path.exists(dest):
                os.remove(dest)
    if CFG.get("on_brain_changed"):
        CFG["on_brain_changed"]()
    av = m.get("avatar") or {}
    if CFG.get("set_idle") and av.get("frames"):
        CFG["set_idle"](av["frames"], av.get("fps") or 25.0)
    sent = []
    try:
        url = CFG["get_url"]()
        requests.get(f"{url}/api/tts_status", headers=CFG.get("headers") or {}, timeout=10).raise_for_status()
    except Exception:
        url = None
    if url:
        job["detail"] = "Colab に顔を送っています..."
        try:
            push_copy(url)
            sent.append("顔")
        except Exception as e:  # 手元の入れ替えは済んでいる。顔は次の見回りでもう一度送る
            print(f"⚠️ 読み込んだ顔を Colab に送れませんでした（見回りでもう一度送ります）: {e}", flush=True)
        if "voice/model.pth" in m["files"] and CFG.get("upload_model"):
            job["detail"] = "Colab に声を送っています..."
            CFG["upload_model"](url)
            sent.append("声")
    where = (f"Colab に{'と'.join(sent)}を送りました" if len(sent) == 2 or (sent and "voice/model.pth" not in m["files"])
             else "Colab をつないだときに顔と声を送ります")
    job.update(state="done", detail=f"読み込みました。{where}。前のアバターは {backup} にあります",
               summary=m.get("summary"), backup=backup)
    print(f"📥 アバターを読み込みました（前のものは {backup}）", flush=True)


# ------------------------------------------------------------------------------------------
# 窓口
# ------------------------------------------------------------------------------------------
def start(kind, target, arg):
    with _lock:
        if job["state"] == "running":
            raise HTTPException(409, "いま書き出し・読み込みの途中です")
        if _sync["busy"]:
            raise HTTPException(409, "アバターを作っている途中です。終わってからにしてください")
        job.update(state="running", kind=kind, detail="始めています...", file=None, summary=None, t=time.time())
    threading.Thread(target=target, args=(arg,), daemon=True).start()
    return dict(job)


@router.post("/api/avatar/export")
def api_export(name: str = ""):
    # ファイル名はモデルの名前（2026-12-15。読み出すときの名前になる）。ファイル名に使えない文字は _ に
    safe = "".join("_" if c in '\\/:*?"<>|' else c for c in name.strip())[:40] or "アバター"
    return start("export", export_worker, f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}.zip")


@router.get("/api/avatar/export/file")
def api_export_file():
    if job["kind"] != "export" or job["state"] != "done" or not job["file"] or not os.path.exists(job["file"]):
        raise HTTPException(404, "書き出したファイルがありません")
    return FileResponse(job["file"], filename=os.path.basename(job["file"]), media_type="application/zip")


@router.post("/api/avatar/import")
def api_import(file: UploadFile = File(...)):
    if job["state"] == "running":
        raise HTTPException(409, "いま書き出し・読み込みの途中です")
    os.makedirs(os.path.join(DATA, "imports"), exist_ok=True)
    path = os.path.join(DATA, "imports", time.strftime("%Y%m%d_%H%M%S") + ".zip")
    with open(path, "wb") as out:
        shutil.copyfileobj(file.file, out, 1 << 20)
    try:
        zipfile.ZipFile(path).close()
    except Exception:
        os.remove(path)
        raise HTTPException(400, "ZIP のファイルではありません")
    return start("import", import_worker, path)


@router.get("/api/avatar/state")
def api_state():
    have = copy_info()
    names = [a for a, _ in current_items()]
    people = {}
    try:
        people = json.load(open(os.path.join(CFG["brain_dir"], "people.json"), encoding="utf-8"))
    except Exception:
        pass
    return {"job": job, "now": summarize(names, have, people), "copy": bool(have),
            "syncing": _sync["running"]}
