"""models.py - モデル（アバター1人分: 顔・声・人柄・会話の記憶・家族）の一覧（2026-12-15 山田さん: ホームでモデルを切り替える）

今使っているモデルは、今まで通りの場所（face.jpg・顔の写し・待機動画・seedvc_live・brain/）にある。ほかのプログラムはそのまま動く。
一覧は voice_data/models/<id>/ に、書き出しの ZIP と同じ並び（face/・voice/・persona/）で置く。名前などは meta.json、今のモデルは current.json。

切り替え = 今の場所の中身を今のモデルのフォルダに写す → 選んだモデルのフォルダの中身を今の場所に入れる → 裏で GPU に顔と声を送る。
学習画面にいる間は切り替えない（学習画面の 戻る は、入ったときの中身に戻すため）。
読み出し（設定）: 書き出した ZIP の中身と顔を見せて確かめてから、一覧に足す（今のモデルは替えない。山田さんの選択）。
"""
import json
import os
import re
import secrets
import shutil
import threading
import time
import uuid
import zipfile

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

import avatar_pack

router = APIRouter()
CFG = {}  # main.py から: base_dir, learn_active, after_install（idle の数・人柄の読み直し）, push_face, upload_voice, colab_url
_lock = threading.RLock()  # 学習画面に入る処理・待機動画の受け取りと共用（同じ処理の中で重ねて取ってよい）
state = {"face_pending": False, "sending": None, "gen": 0}  # gen = 切り替えの番号（古い切り替えの送り終わりを数えない）


def init(**kw):
    CFG.update(kw)
    CFG["root"] = os.path.join(kw["base_dir"], "voice_data", "models")
    CFG["imports"] = os.path.join(kw["base_dir"], "voice_data", "imports")


def _dir(mid):
    if not mid or "/" in mid or "\\" in mid or ".." in mid:
        raise HTTPException(400, "モデルの名前が正しくありません")
    return os.path.join(CFG["root"], mid)


def _read(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def current_id():
    return _read(os.path.join(CFG["root"], "current.json"), {}).get("id")


def _set_current(mid):
    _write(os.path.join(CFG["root"], "current.json"), {"id": mid})


def _meta(mid):
    return _read(os.path.join(_dir(mid), "meta.json"), {})


def _new_id():
    return time.strftime("m%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:4]


def list_models():
    root = CFG["root"]
    out = []
    if os.path.isdir(root):
        for mid in sorted(os.listdir(root)):
            m = _read(os.path.join(root, mid, "meta.json"), None)
            if m is None:
                continue
            out.append({"id": mid, "name": m.get("name") or "名前なし", "created": m.get("created", ""),
                        "voice": os.path.exists(os.path.join(root, mid, "voice", "model.pth"))})
    out.sort(key=lambda x: x["created"])
    return out


# ------------------------------------------------------------------------------------------
# 今の場所 ⇔ モデルのフォルダ
# ------------------------------------------------------------------------------------------
def _same(a, b):
    """同じファイルか（写すときに時刻も写すので、大きさと時刻で見る。声のモデルは 338MB あり、毎回写さない）"""
    try:
        sa, sb = os.stat(a), os.stat(b)
    except OSError:
        return False
    return sa.st_size == sb.st_size and int(sa.st_mtime) == int(sb.st_mtime)


def _replace(src, dest):
    """dest を src の中身にする。使用中（GPU に送っている途中など）で替えられなければ少し待つ"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    shutil.copy2(src, part)
    for _ in range(20):
        try:
            os.replace(part, dest)
            return
        except PermissionError:
            time.sleep(0.5)
    os.remove(part)
    raise HTTPException(409, "声や顔のファイルを使っている最中です。少し待ってから、もう一度選んでください")


def _remove(path):
    for _ in range(20):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.5)
    raise HTTPException(409, "声や顔のファイルを使っている最中です。少し待ってから、もう一度選んでください")


def _slot_files(slot):
    """フォルダの中のモデルのファイル（ZIP の中の名前で）"""
    names = []
    for top in ("face", "voice", "persona"):
        base = os.path.join(slot, top)
        for dp, _, fs in os.walk(base):
            for f in fs:
                if not f.endswith((".part", ".tmp")):
                    names.append(os.path.relpath(os.path.join(dp, f), slot).replace("\\", "/"))
    return names


def save_active(mid=None, name=None):
    """今の場所の中身を、モデルのフォルダに写す（変わったファイルだけ）"""
    mid = mid or current_id()
    if not mid:
        return None
    slot = _dir(mid)
    items = avatar_pack.current_items()
    want = set()
    for arc, p in items:
        want.add(arc)
        dest = os.path.join(slot, *arc.split("/"))
        if not _same(p, dest):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(p, dest + ".part")
            os.replace(dest + ".part", dest)
    for arc in _slot_files(slot):
        if arc not in want:
            os.remove(os.path.join(slot, *arc.split("/")))
    meta = _meta(mid) if os.path.exists(os.path.join(slot, "meta.json")) else {"created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if name:
        meta["name"] = name
    meta.setdefault("name", "アバター")
    meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _write(os.path.join(slot, "meta.json"), meta)
    return mid


def _install(mid):
    """モデルのフォルダの中身を、今の場所に入れる（ないものは今の場所からも消す）。
    全部入れるか、何も変えないか（2026-12-15: 声のファイルが送信中で使用中のとき、顔だけ入れたところで 409 で止まり、
    今のモデルの名前のまま中身が混ざった → 次の切り替えでその混ざった中身を前のモデルに保存してしまった）"""
    slot = _dir(mid)
    have = set(_slot_files(slot))
    targets = avatar_pack.install_targets()
    with avatar_pack._copy_lock:
        # 1) 変えるファイルを先に全部どかす（使用中ならここで失敗する → どかした分を戻して、何も変えずに 409）
        moved = []  # (dest, old)
        todo = []   # (src or None, dest)
        for arc, dest in targets.items():
            src = os.path.join(slot, *arc.split("/"))
            if arc in have:
                if not _same(src, dest):
                    todo.append((src, dest))
            elif arc.startswith(("persona/", "voice/")) and os.path.exists(dest):
                todo.append((None, dest))  # 人柄・家族・声がないモデルなら、前のモデルのものを残さない
        def undo():
            for dest, old in reversed(moved):
                try:
                    if os.path.exists(dest):
                        os.remove(dest)
                    os.replace(old, dest)
                except OSError as e:
                    print(f"⚠️ 切り替えを元に戻せなかったファイル: {dest}（控え {old}）: {e}", flush=True)
        try:
            for _src, dest in todo:
                if os.path.exists(dest):
                    old = dest + ".old"
                    if os.path.exists(old):
                        os.remove(old)
                    for k in range(20):
                        try:
                            os.replace(dest, old)
                            break
                        except PermissionError:
                            if k == 19:
                                raise
                            time.sleep(0.5)
                    moved.append((dest, old))
            # 2) 新しいものを入れる
            for src, dest in todo:
                if src:
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    shutil.copy2(src, dest + ".part")
                    os.replace(dest + ".part", dest)
        except Exception as e:
            undo()
            if isinstance(e, PermissionError):
                raise HTTPException(409, "声や顔のファイルを使っている最中です。少し待ってから、もう一度選んでください")
            raise
        for _dest, old in moved:
            try:
                os.remove(old)
            except OSError:
                pass
        # 顔の写し（顔の名札 avatar.json ごと入れ替え。前の顔の表情が残らないように）
        copy_dir = avatar_pack.COPY_DIR
        tmp = copy_dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for n in avatar_pack.COLAB_FILES + ["avatar.json"]:
            src = os.path.join(slot, "face", "colab", n)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(tmp, n))
        shutil.rmtree(copy_dir, ignore_errors=True)
        os.replace(tmp, copy_dir)
        # 会話の記憶はまるごと入れ替え
        logs = avatar_pack.logs_dir()
        shutil.rmtree(logs, ignore_errors=True)
        os.makedirs(logs, exist_ok=True)
        for arc in have:
            if arc.startswith("persona/logs/") and arc.endswith(".jsonl"):
                shutil.copy2(os.path.join(slot, *arc.split("/")), os.path.join(logs, arc.split("/")[-1]))
    state["gen"] += 1
    state["face_pending"] = True  # GPU にまだ前の顔がある（待機動画を GPU から取ってこない）
    state["need_idle"] = not any(a.startswith("face/idle/") for a in have)  # 待機動画のないモデル（顔を送ったら GPU から取ってくる）
    av = avatar_pack.copy_info() or {}
    if CFG.get("after_install"):
        CFG["after_install"](av)


def _send_to_gpu(mid, gen):
    """裏で GPU に顔と声を送る（声は 338MB あり1〜2分）。送っている間にまた切り替えられたら、この切り替えの分はやめる"""
    try:
        _send(mid, gen)
    finally:
        if state["gen"] == gen:
            state["sending"] = None


def _send(mid, gen):
    """顔と声を同時に送る（2026-12-15: 顔の約8秒を待ってから声を入れ替えていたのをやめる）"""
    url = CFG["colab_url"]()
    latest = lambda: state["gen"] == gen
    voice = None
    if url and not (CFG.get("voice_on_gpu") and CFG["voice_on_gpu"]()):  # GPU にもう同じ声があれば送らない
        def send_voice():
            try:
                if latest():
                    CFG["upload_voice"](url)
            except Exception as e:
                print(f"⚠️ 切り替えた声を GPU に送れませんでした: {e}", flush=True)
        voice = threading.Thread(target=send_voice, daemon=True)
        voice.start()
    state["sending"] = "顔と声" if voice else "顔"
    try:
        if url:
            with avatar_pack.busy(), avatar_pack._copy_lock:  # 見回りと同時に送らない
                if not latest():
                    return
                CFG["push_face"](url)
        if not latest():
            return
        state["face_pending"] = False
        if url and state.get("need_idle") and CFG.get("sync_idle"):
            CFG["sync_idle"]()
            state["need_idle"] = False
            with _lock:
                if current_id() == mid:
                    save_active(mid)
            print("🔄 待機動画のないモデルだったので、GPU から受け取ってモデルに入れました", flush=True)
    except Exception as e:
        print(f"⚠️ 切り替えた顔を GPU に送れませんでした（見回りがもう一度送ります）: {e}", flush=True)
        if latest():
            state["face_pending"] = False
    finally:
        if voice:
            if latest():
                state["sending"] = "声"
            voice.join()


def ensure_library():
    """はじめて使うとき: 今のアバターを最初のモデルとして一覧に入れる"""
    if current_id() and os.path.isdir(_dir(current_id())):  # もうある（待機動画の受け取りの間も待たせない）
        return
    with _lock:
        if current_id() and os.path.isdir(_dir(current_id())):
            return
        mid = _new_id()
        save_active(mid, "アバター")
        _set_current(mid)
        print(f"📚 今のアバターを最初のモデルとして一覧に入れました（{mid}）", flush=True)


def after_learn_save(mode, name=""):
    """学習画面の 保存 のあと: 新しく作った → 一覧に足して今のモデルに。育てた → 今のモデルのフォルダを新しく"""
    with _lock:
        if mode == "new":
            mid = _new_id()
            save_active(mid, name.strip() or "新しいアバター")
            _set_current(mid)
            if CFG.get("preload"):
                CFG["preload"]()  # 新しいモデルの声も GPU の置き場へ
            return mid
        save_active(name=name.strip() or None)
        return current_id()


# ------------------------------------------------------------------------------------------
# 窓口
# ------------------------------------------------------------------------------------------
def _view():
    cur = current_id()
    ms = list_models()
    for m in ms:
        m["current"] = m["id"] == cur
        m["face_url"] = f"/api/models/{m['id']}/face"
    return {"current": cur, "models": ms, "learning": bool(CFG["learn_active"]()), "sending": state["sending"]}


@router.get("/api/models")
def api_models():
    ensure_library()
    return _view()


@router.get("/api/models/{mid}/face")
def api_model_face(mid: str):
    p = os.path.join(_dir(mid), "face", "face.jpg")
    if mid == current_id() and os.path.exists(CFG["face_img"]):
        p = CFG["face_img"]  # 今のモデルは今の顔（学習画面で替えたばかりのものも）
    if not os.path.exists(p):
        p = CFG["mannequin_img"]
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


class SwitchRequest(BaseModel):
    id: str


@router.post("/api/models/switch")
def api_switch(req: SwitchRequest):
    with _lock:  # 学習画面に入る処理もこの鍵を使う（入っている途中に切り替えない）
        if CFG["learn_active"]():
            raise HTTPException(409, "学習の画面を閉じてから切り替えてください")
        if not os.path.isdir(_dir(req.id)) or not os.path.exists(os.path.join(_dir(req.id), "meta.json")):
            raise HTTPException(404, "そのモデルはありません")
        cur = current_id()
        if req.id == cur:
            return _view()
        t = time.time()
        with avatar_pack.busy():  # 写している間に見回りが顔を送り合わないように
            save_active(cur)
            _install(req.id)
        _set_current(req.id)
        print(f"🔁 モデルを {_meta(req.id).get('name')} に切り替えました（{time.time() - t:.1f}秒）", flush=True)
    threading.Thread(target=_send_to_gpu, args=(req.id, state["gen"]), daemon=True).start()
    t = time.time_ns()  # 切り替えるたびに違う名前（同じ秒だとブラウザが前の動画を使い回した）
    return {**_view(), "idle_video_url": f"/static/avatar_idle.mp4?t={t}",
            "emotion_video_urls": {e: f"/static/avatar_idle_{e}.mp4?t={t}"
                                   for e in avatar_pack.EMOTIONS
                                   if os.path.exists(os.path.join(CFG["static_dir"], f"avatar_idle_{e}.mp4"))}}


class RenameRequest(BaseModel):
    id: str
    name: str


@router.post("/api/models/rename")
def api_rename(req: RenameRequest):
    name = req.name.strip()[:40]
    if not name:
        raise HTTPException(400, "名前を入れてください")
    with _lock:
        meta = _meta(req.id)
        if not meta:
            raise HTTPException(404, "そのモデルはありません")
        meta["name"] = name
        _write(os.path.join(_dir(req.id), "meta.json"), meta)
    return _view()


@router.post("/api/models/import")
def api_import_check(file: UploadFile = File(...)):
    """読み出し 1: ファイルの中身を確かめて、顔と中身を見せる（まだ一覧に足さない）"""
    os.makedirs(CFG["imports"], exist_ok=True)
    token = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    path = os.path.join(CFG["imports"], token + ".zip")
    with open(path, "wb") as out:
        shutil.copyfileobj(file.file, out, 1 << 20)
    try:
        m = avatar_pack.check_zip(path)
        with zipfile.ZipFile(path) as z, open(os.path.join(CFG["imports"], token + "_face.jpg"), "wb") as f:
            f.write(z.read("face/face.jpg"))
    except zipfile.BadZipFile:
        os.remove(path)
        raise HTTPException(400, "モデルのファイル（書き出した ZIP）を選んでください")
    except RuntimeError as e:
        os.remove(path)
        raise HTTPException(400, str(e))
    name = re.sub(r"_\d{8}_\d{6}$", "", os.path.splitext(os.path.basename(file.filename or ""))[0])  # 書き出した日時を外す
    return {"token": token, "summary": m.get("summary") or {}, "created": m.get("created", ""),
            "face_url": f"/api/models/import/{token}/face", "name": "" if name == "アバター" else name}


@router.get("/api/models/import/{token}/face")
def api_import_face(token: str):
    p = os.path.join(CFG["imports"], os.path.basename(token) + "_face.jpg")
    if not os.path.exists(p):
        raise HTTPException(404, "ありません")
    return FileResponse(p, media_type="image/jpeg")


class ImportConfirm(BaseModel):
    token: str
    name: str = ""


@router.post("/api/models/receive")
def api_receive(request: Request, file: UploadFile = File(...), name: str = Form("")):
    """アバター生成のアプリから、作ったモデルを受け取って使う（2026-12-16 おじいちゃんのアプリ用。send_model.py が送る）。
    合言葉（app.env の ADMIN_TOKEN）が合うときだけ。話すだけのアプリでも受け付ける（main.py の TALK_ONLY_BLOCK の例外）。
    入れ替えるのは 顔・声・人柄 だけ。家族の登録と会話の記録・思い出は、このアプリのものを残す
    （アバター生成での試験の会話を持ち込まない。家族の登録がまだなければ、送られてきたものを使う）。
    新しいモデルとして一覧に足してから切り替えるので、前のモデルは一覧に残る"""
    want = os.environ.get("ADMIN_TOKEN", "")
    if not want or not secrets.compare_digest(request.headers.get("X-Admin-Token", ""), want):
        raise HTTPException(403, "合言葉が違います")
    os.makedirs(CFG["imports"], exist_ok=True)
    path = os.path.join(CFG["imports"], time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6] + ".zip")
    with open(path, "wb") as out:
        shutil.copyfileobj(file.file, out, 1 << 20)
    try:
        try:
            m = avatar_pack.check_zip(path)
        except (RuntimeError, zipfile.BadZipFile) as e:
            raise HTTPException(400, f"アバターのファイルとして読めません: {e}")
        mine = ("persona/logs/", "persona/shared_memory.json", "persona/people.json")  # このアプリに残すもの
        with _lock:
            if CFG["learn_active"]():
                raise HTTPException(409, "学習の画面を閉じてから送ってください")
            ensure_library()
            cur = current_id()
            save_active(cur)
            cur_slot = _dir(cur)
            mid = _new_id()
            slot = _dir(mid)
            keep_people = os.path.exists(os.path.join(cur_slot, "persona", "people.json"))
            with zipfile.ZipFile(path) as z:
                for arc in m["files"]:
                    if arc.startswith(mine) and not (arc == "persona/people.json" and not keep_people):
                        continue
                    dest = os.path.join(slot, *arc.split("/"))
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with z.open(arc) as src, open(dest, "wb") as out:
                        shutil.copyfileobj(src, out, 1 << 20)
            for arc in _slot_files(cur_slot):  # 家族の登録・会話の記録・思い出は今のモデルから
                if arc.startswith(mine) and (arc != "persona/people.json" or keep_people):
                    dest = os.path.join(slot, *arc.split("/"))
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    shutil.copy2(os.path.join(cur_slot, *arc.split("/")), dest)
            _write(os.path.join(slot, "meta.json"), {"name": name.strip()[:40] or "送られてきたアバター",
                                                      "created": time.strftime("%Y-%m-%d %H:%M:%S"), "from": m.get("created", "")})
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    print(f"📥 アバター生成からモデルを受け取りました: {name}（{mid}、家族の登録は{'このアプリのもの' if keep_people else '送られてきたもの'}）", flush=True)
    return api_switch(SwitchRequest(id=mid))


@router.post("/api/models/import/confirm")
def api_import_confirm(req: ImportConfirm):
    """読み出し 2: 確かめたファイルを、新しいモデルとして一覧に足す（今のモデルは替えない）"""
    path = os.path.join(CFG["imports"], os.path.basename(req.token) + ".zip")
    if not os.path.exists(path):
        raise HTTPException(404, "読み出すファイルが見つかりません。もう一度選んでください")
    m = avatar_pack.check_zip(path)
    with _lock:
        mid = _new_id()
        slot = _dir(mid)
        with zipfile.ZipFile(path) as z:
            for arc in m["files"]:
                dest = os.path.join(slot, *arc.split("/"))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with z.open(arc) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
        _write(os.path.join(slot, "meta.json"), {"name": req.name.strip()[:40] or "読み出したアバター",
                                                  "created": time.strftime("%Y-%m-%d %H:%M:%S"), "from": m.get("created", "")})
    for p in (path, os.path.join(CFG["imports"], os.path.basename(req.token) + "_face.jpg")):
        try:
            os.remove(p)
        except OSError:
            pass
    print(f"📥 モデルを一覧に足しました: {req.name}（{mid}）", flush=True)
    if CFG.get("preload"):
        CFG["preload"]()  # 読み出したモデルの声を GPU の置き場へ先に送っておく
    return {**_view(), "added": mid}
