"""send_model.py - アバター生成で作った今のモデルを、話すだけのアプリ（おじいちゃん）に送る（2026-12-16）

送り先は keep_app.ps1 と同じ app.env（PORT・NAME・APP_PASSWORD・ADMIN_TOKEN）。同じ PC の中だけで送る。
流れ: 今のモデルを書き出す（avatar_pack の書き出しと同じ ZIP）→ 送り先の /api/models/receive に合言葉付きで渡す
→ 送り先が新しいモデルとして一覧に足して切り替える（顔・声・人柄だけ。家族の登録と会話の記録は送り先のものを残す）。
"""
import os
import threading
import time

import requests
from fastapi import APIRouter, HTTPException

import avatar_pack
import paths

router = APIRouter()
ENV_FILES = [p for p in os.environ.get("SEND_TARGETS", r"C:\dev\grandpa\app.env").split(";") if p]
CFG = {}  # main.py から: model_name（今のモデルの名前）
state = {"state": "idle", "detail": "", "target": None}
_lock = threading.Lock()


def init(**kw):
    CFG.update(kw)


def _read_env(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            t = line.strip()
            if t and not t.startswith("#") and "=" in t:
                k, v = t.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def targets():
    out = []
    for p in ENV_FILES:
        if not os.path.exists(p):
            continue
        e = _read_env(p)
        if e.get("PORT") and e.get("ADMIN_TOKEN") and os.path.abspath(e.get("MEMORIAL_DATA", "")) != paths.DATA:
            out.append({"id": os.path.basename(os.path.dirname(p)), "name": e.get("NAME") or os.path.basename(os.path.dirname(p)),
                        "port": int(e["PORT"]), "password": e.get("APP_PASSWORD", "a"), "token": e["ADMIN_TOKEN"]})
    return out


def _worker(t, name):
    try:
        state["detail"] = "今のモデルを書き出しています..."
        avatar_pack.start("export", avatar_pack.export_worker, f"send_{time.strftime('%Y%m%d_%H%M%S')}.zip")
        t0 = time.time()
        while avatar_pack.job["state"] == "running":
            if time.time() - t0 > 900:
                raise RuntimeError("書き出しが終わりませんでした")
            state["detail"] = avatar_pack.job.get("detail") or state["detail"]
            time.sleep(1)
        if avatar_pack.job["state"] != "done" or not avatar_pack.job.get("file"):
            raise RuntimeError(avatar_pack.job.get("detail") or "書き出しに失敗しました")
        path = avatar_pack.job["file"]
        state["detail"] = f"{t['name']} のアプリに送っています..."
        with open(path, "rb") as f:
            r = requests.post(f"http://127.0.0.1:{t['port']}/api/models/receive", auth=("a", t["password"]),
                              headers={"X-Admin-Token": t["token"]}, data={"name": name},
                              files={"file": (os.path.basename(path), f, "application/zip")}, timeout=600)
        try:
            os.remove(path)  # 送るためだけの書き出し（控えは送り先の一覧に残る）
        except OSError:
            pass
        if not r.ok:
            try:
                why = r.json().get("detail")
            except ValueError:
                why = r.text[:200]
            raise RuntimeError(f"{t['name']} のアプリが受け取りませんでした: {why}")
        state.update(state="done", detail=f"{t['name']} のアプリで {name} を使い始めました（前のモデルも一覧に残っています）")
        print(f"📤 {name} を {t['name']} のアプリに送りました", flush=True)
    except Exception as e:
        state.update(state="error", detail=f"送れませんでした: {getattr(e, 'detail', None) or e}")
        print(f"⚠️ モデルを送れませんでした: {e}", flush=True)


@router.get("/api/send/targets")
def api_targets():
    return {"targets": [{"id": t["id"], "name": t["name"]} for t in targets()], **state}


@router.post("/api/send/{tid}")
def api_send(tid: str):
    t = next((t for t in targets() if t["id"] == tid), None)
    if not t:
        raise HTTPException(404, "その送り先はありません")
    with _lock:
        if state["state"] == "running":
            raise HTTPException(409, "いま送っている途中です")
        state.update(state="running", detail="始めています...", target=tid)
    threading.Thread(target=_worker, args=(t, CFG["model_name"]()), daemon=True).start()
    return dict(state)
