"""
undo_log.py - ↶ 1つ前に戻す の記録（顔・声。2026-12-14）

顔や声を変えるたびに、前のものの控えの場所を1行書いておく。
↶ は 顔・声・人柄 のうち一番新しい変更を1つ戻す（人柄の前の版は brain の persona_history にある）。
時刻は "YYYYmmdd_HHMMSS"（persona_history のファイル名の先頭と同じ形）で、文字のまま比べて新しい方を選ぶ。
"""
import json
import os
import threading
import time

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice_data", "undo_log.json")
KEEP = 30
_lock = threading.Lock()


def stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def _read():
    try:
        return json.load(open(LOG, encoding="utf-8"))
    except Exception:
        return []


def _write(entries):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    tmp = LOG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=1)
    os.replace(tmp, LOG)


def push(kind, label, **data):
    """kind: face / voice。label: 戻すと何に戻るか（画面の確かめに出す）"""
    with _lock:
        entries = _read()
        entries.append({"kind": kind, "t": stamp(), "label": label, **data})
        _write(entries[-KEEP:])


def latest():
    entries = _read()
    return entries[-1] if entries else None


def drop_since(t):
    """t（"YYYYmmdd_HHMMSS"）より後の記録を消して、消した記録を返す（学習画面の 戻る で、その間の変更をなかったことにする）"""
    with _lock:
        entries = _read()
        keep = [e for e in entries if e.get("t", "") < t]
        if len(keep) != len(entries):
            _write(keep)
        return [e for e in entries if e.get("t", "") >= t]


def drop(entry):
    """戻し終わった（または控えが消えていて戻せない）記録を消す"""
    with _lock:
        entries = _read()
        if entry in entries:
            entries.remove(entry)
            _write(entries)
