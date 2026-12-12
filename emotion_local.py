"""
emotion_local.py - 相手の発言から、返事の顔の感情（happy / calm / sad / normal）を手元の CPU で一瞬で決める

Gemini（3.5 Flash Lite）での判定は 0.8〜4.3秒かかり 1.2秒で打ち切るので多くが normal になり、無料枠も使っていた。
文の意味を数字にする小さなモデル（multilingual-e5-small）で、例文（emotion_examples.json）のうち近い5つの多数決にする。
例文を作るのに使わなかった30文で 25/30 が一致、1文 約3ミリ秒（2026-12-12、voice_data/work/emotion_1212）。
例文を足せば賢くなる（家族との会話で外れたものを足していく）。
"""
import json
import os
import threading

import numpy as np

MODEL = "intfloat/multilingual-e5-small"
K = 5
_HERE = os.path.dirname(os.path.abspath(__file__))
_state = {}
_lock = threading.Lock()


def _load():
    with _lock:
        if _state:
            return _state
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        mdl = AutoModel.from_pretrained(MODEL).eval()

        def emb(xs):
            b = tok(["query: " + x for x in xs], padding=True, truncation=True, return_tensors="pt")
            with torch.no_grad():
                h = mdl(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1)
            return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).numpy()

        ex = json.load(open(os.path.join(_HERE, "emotion_examples.json"), encoding="utf-8"))
        _state.update(emb=emb, X=emb([e["text"] for e in ex]), y=[e["emotion"] for e in ex])
        return _state


def prewarm():
    """起動時に読み込んでおく（最初の発言で待たないように）"""
    threading.Thread(target=_load, daemon=True).start()


def classify(message: str) -> str:
    message = (message or "").strip()
    if not message:
        return "normal"
    s = _load()
    sim = s["X"] @ s["emb"]([message])[0]
    votes = {}
    for j in np.argsort(-sim)[:K]:
        votes[s["y"][j]] = votes.get(s["y"][j], 0.0) + float(sim[j])
    return max(votes, key=votes.get)
