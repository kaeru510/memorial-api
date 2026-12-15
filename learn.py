"""学習画面（2026-12-15 山田さんの新しい画面）

ホームは話すだけ。姿・声・人柄を変えるのは学習画面の中だけにする。
学習画面に入ったときの 顔・声・人柄 を控え（voice_data/learn/ckpt）に写しておき、
  戻る = 控えに戻す（学習画面でしたことを全部取り消す）
  保存 = そのまま使う（控えは「保存する前の版」として最後の3つだけ残す）
学習画面の中で変えたものは、今まで通りその場でアバターに出る（変わっていく様子を見ながら育てる）。

流れ: はじめ（今のを育てる / 新しく作る）→ 誰（自分 / ほかの人）→ 入れる。
今がマネキンのときは、はじめを出さずに 新しく作る から（山田さんの決定）。
新しく作る は 顔をマネキン・声を読み上げの声・人柄を空 にしてから始める（今のものは控えにある）。
"""
import hashlib
import json
import os
import shutil
import threading
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import brain
import models
import prep
import undo_log

router = APIRouter()
CFG = {}
_lock = threading.Lock()

# 保存できる線（バーのどこを越えたら保存できるか）。声は本人の声を学習して使い始めたら（100）
LINES = {"look": 30, "voice": 100, "persona": 15}


def init(**kw):
    """main.py から: base_dir, face_img, copy_dir, vc_dir, face_change, install_face_pack, start_face_stream,
    mannequin_pack, mannequin_img, colab_url, upload_voice, progress, trial_active"""
    CFG.update(kw)
    CFG["dir"] = os.path.join(kw["base_dir"], "voice_data", "learn")
    CFG["ckpt"] = os.path.join(CFG["dir"], "ckpt")
    CFG["state"] = os.path.join(CFG["dir"], "state.json")


def state():
    try:
        with open(CFG["state"], encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"active": False}


def _save_state(s):
    os.makedirs(CFG["dir"], exist_ok=True)
    tmp = CFG["state"] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    os.replace(tmp, CFG["state"])


def _sig(path):
    """ファイルの中身の印（同じ中身か比べる）。なければ None"""
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return None


def _voice_sig(vc_dir):
    return _sig(os.path.join(vc_dir, "model.pth"))


def _same_face(a, b):
    return _sig(a) == _sig(b)


def is_mannequin():
    return not os.path.exists(CFG["face_img"]) or _same_face(CFG["face_img"], CFG["mannequin_img"])


def _stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def _unique(prefix):
    """控えの置き場所（同じ秒に2回でもぶつからない名前）"""
    base = os.path.join(CFG["dir"], f"{prefix}{_stamp()}")
    p, i = base, 1
    while os.path.exists(p):
        p, i = f"{base}_{i}", i + 1
    return p


def _keep_old(prefix, keep=3):
    """控えの古いもの（prefix_YYYYmmdd_...）は最後の keep 個だけ残す"""
    names = sorted(n for n in os.listdir(CFG["dir"]) if n.startswith(prefix))
    for n in names[:-keep]:
        shutil.rmtree(os.path.join(CFG["dir"], n), ignore_errors=True)


def _progress_view(s=None):
    s = s or state()
    p = CFG["progress"]()
    ok = {k: p[k] >= v for k, v in LINES.items()}
    return {**s, "lines": LINES, "ok": ok, "can_save": s.get("active", False) and all(ok.values()),
            "mannequin": is_mannequin(), "look": p["look"], "voice": p["voice"], "persona": p["persona"],
            "detail": p["detail"], "drawing": p.get("drawing", False), "rec": prep.rec_view() if s.get("active") else None}


@router.get("/api/learn/state")
def learn_state():
    return _progress_view()


@router.post("/api/learn/start")
def learn_start():
    """学習画面に入る: 今の顔・声・人柄を控えに写す（まだ何も変えない）"""
    models.ensure_library()
    # モデルの切り替えと同時に走らせない（切り替えの途中の顔を控えに写してしまった。2026-12-15 試験）
    with _lock, models._lock:
        s = state()
        if s.get("active") and os.path.isdir(CFG["ckpt"]):
            return _progress_view(s)  # 前に入ったまま（準備のページから戻ってきた など）
        models.save_active()  # 今のモデルのフォルダを最新に（学習で変えても、一覧の前の版はそのまま）
        ck = CFG["ckpt"]
        if os.path.isdir(ck):
            shutil.rmtree(ck)
        os.makedirs(ck)
        prep.clear_recordings()  # インタビューの録画は、この学習画面の分だけ使う
        with CFG["face_change"]():  # 顔を替えている最中に写さない
            if os.path.exists(CFG["face_img"]):
                shutil.copy(CFG["face_img"], os.path.join(ck, "face.jpg"))
            if os.path.isdir(CFG["copy_dir"]):
                shutil.copytree(CFG["copy_dir"], os.path.join(ck, "copy"))
        if os.path.isdir(CFG["vc_dir"]):
            shutil.copytree(CFG["vc_dir"], os.path.join(ck, "voice"))
        pb = brain.persona_bytes()
        if pb is not None:
            with open(os.path.join(ck, "persona.json"), "wb") as f:
                f.write(pb)
        s = {"active": True, "started": _stamp(), "mode": "", "who": "", "step": "choose"}
        res = {}
        if is_mannequin():  # 今がマネキンなら 新しく作る に決まり（山田さんの決定）。声・人柄も空から
            res = _reset_all()
            s.update(mode="new", step="who", reset_done=True)
        _save_state(s)
        print(f"🎓 学習画面に入りました（控え: 顔 {os.path.isdir(os.path.join(ck, 'copy'))}・声 {os.path.isdir(os.path.join(ck, 'voice'))}・人柄 {pb is not None}）")
        return {**_progress_view(s), **res}


class StepRequest(BaseModel):
    mode: str = ""   # new / continue
    who: str = ""    # self / other
    step: str = ""   # choose / who / work


@router.post("/api/learn/step")
def learn_step(req: StepRequest):
    """選んだことを残す（準備のページへ行って戻ってきても続きから）。新しく作る を選んだら まっさらにする"""
    with _lock:
        s = state()
        if not s.get("active"):
            raise HTTPException(409, "学習画面に入っていません")
        res = {}
        if req.mode == "new" and not s.get("reset_done"):
            res = _reset_all()
            s["reset_done"] = True
        for k in ("mode", "who", "step"):
            if getattr(req, k):
                s[k] = getattr(req, k)
        _save_state(s)
    return {**_progress_view(s), **res}


def _reset_all():
    """新しく作る: 顔はマネキン・声は読み上げの声・人柄は空に（どれも控えにある）"""
    res = {}
    if os.path.isdir(CFG["vc_dir"]):
        # 控えに同じものがあるので、今の声は外してよい（読み上げの声に戻る）。2026-12-15 試験: 起動直後に声を GPU へ
        # 送っている最中で model.pth が使用中だと rmtree が途中で止まる → フォルダごと rename（全部移るか何も起きないか）。
        # 移せなければ、顔・人柄にも触らずに知らせる
        gone = _unique("外した声_")
        for _ in range(10):
            try:
                os.rename(CFG["vc_dir"], gone)
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise HTTPException(409, "声のファイルを GPU に送っている最中です。2分ほど待ってから、もう一度押してください")
        shutil.rmtree(gone, ignore_errors=True)
    if not is_mannequin():
        CFG["install_face_pack"](CFG["mannequin_pack"], CFG["mannequin_img"])
        res["idle_video_url"] = f"/static/avatar_idle.mp4?t={int(time.time())}"
    brain.reset_persona()
    print("🎓 新しく作る: 顔はマネキン・声は読み上げ・人柄は空にしました")
    return res


@router.post("/api/learn/cancel")
def learn_cancel():
    """戻る: 学習画面でしたことを全部取り消して、入る前の顔・声・人柄に戻す"""
    with _lock:
        s = state()
        ck = CFG["ckpt"]
        if not s.get("active") or not os.path.isdir(ck):
            _save_state({"active": False})
            return {"message": "学習画面を閉じました", "changed": []}
        if CFG["trial_active"]():
            raise HTTPException(409, "声の学習・試しの最中です。終わるまで待ってから戻ってください")
        prep.clear_recordings()
        changed, res = [], {}
        # 声（一番先に。使用中で移せなければ、何も変えずに知らせる）
        vc, old_vc = CFG["vc_dir"], os.path.join(ck, "voice")
        if _voice_sig(vc) != (_voice_sig(old_vc) if os.path.isdir(old_vc) else None):
            if os.path.isdir(vc):  # 学習画面で作った声も消さずに残す
                bdir = os.path.join(CFG["base_dir"], "voice_data", "avatar_backups")
                os.makedirs(bdir, exist_ok=True)
                try:
                    os.rename(vc, os.path.join(bdir, f"seedvc_live_取り消し_{_stamp()}"))
                except OSError:
                    raise HTTPException(409, "声のファイルを GPU に送っている最中です。2分ほど待ってから、もう一度押してください")
            if os.path.isdir(old_vc):
                shutil.copytree(old_vc, vc)
                url = CFG["colab_url"]()
                if url:
                    threading.Thread(target=CFG["upload_voice"], args=(url,), daemon=True).start()
            changed.append("声")
        # 人柄
        old_p = None
        if os.path.exists(os.path.join(ck, "persona.json")):
            with open(os.path.join(ck, "persona.json"), "rb") as f:
                old_p = f.read()
        if brain.persona_bytes() != old_p:
            brain.restore_persona(old_p)
            changed.append("人柄")
        # 顔
        old_face, old_copy = os.path.join(ck, "face.jpg"), os.path.join(ck, "copy")
        if not os.path.exists(old_face):
            old_face, old_copy = CFG["mannequin_img"], CFG["mannequin_pack"]
        if not _same_face(CFG["face_img"], old_face) or (os.path.isdir(old_copy) and not os.path.isdir(CFG["copy_dir"])):
            if os.path.isdir(old_copy):  # 描き終わっていた顔: 写しを送るだけ（数十秒）
                CFG["install_face_pack"](old_copy, old_face)
                res["idle_video_url"] = f"/static/avatar_idle.mp4?t={int(time.time())}"
            else:  # 描きかけだった顔: 写真から描き直す
                with open(old_face, "rb") as f:
                    res["stream_id"] = CFG["start_face_stream"](f.read())[0]
            changed.append("顔")
        os.rename(ck, _unique("取り消した_"))
        _keep_old("取り消した_")
        if s.get("started"):  # 学習画面の間の変更の ↶ の記録は、もう戻したので消す（残すと ↶ で取り消した中身に戻せてしまう）
            for e in undo_log.drop_since(s["started"]):
                b = e.get("backup") or ""
                if e.get("kind") == "voice" and os.path.basename(b).startswith("seedvc_live_前_") and os.path.isdir(b):
                    shutil.rmtree(b, ignore_errors=True)  # 声の控えは 338MB ある。中身は学習画面に入る前の声（控えにある）と同じ
            brain.drop_history_since(s["started"])
        _save_state({"active": False})
        print(f"🎓 学習画面を取り消しました: {'・'.join(changed) or '変更なし'}")
        msg = (f"学習を始める前に戻しました（{'・'.join(changed)}）" if changed else "学習画面を閉じました（変えたものはありません）")
        if "声" in changed:
            msg += "。声は GPU に届くまでの約2分、読み上げの声で話します"
        return {"message": msg, "changed": changed, **res}


class SaveRequest(BaseModel):
    name: str = ""  # モデルの名前（新しく作ったときは一覧に新しいモデルとして足す。2026-12-15）


@router.post("/api/learn/save")
def learn_save(req: SaveRequest | None = None):
    """保存: 学習画面で育てたものをそのまま使う。入る前の版は控えとして残す"""
    with _lock:
        v = _progress_view()
        if not v.get("active"):
            raise HTTPException(409, "学習画面に入っていません")
        if not v["can_save"]:
            names = {"look": "姿", "voice": "声", "persona": "人柄"}
            raise HTTPException(409, "まだ線を越えていないもの: " + "・".join(names[k] for k, ok in v["ok"].items() if not ok))
        if os.path.isdir(CFG["ckpt"]):
            os.rename(CFG["ckpt"], _unique("保存する前_"))
            _keep_old("保存する前_")
        mode = state().get("mode")
        mid = models.after_learn_save("new" if mode == "new" else "grow", (req.name if req else "") or "")
        if prep.S.get("auto") and mid:  # 録画からの学習の途中で保存した（新しく作ったなら、学習した声は新しいモデルのもの）
            prep.S["model"] = mid
        _save_state({"active": False})
        print(f"🎓 学習したものを保存しました（モデル {mid}）")
        return {"message": "保存しました。ホームの話し相手が新しくなりました"}
