"""
voice_id.py - 声で話すの1言から、話している家族を見分ける（アバターの 耳。2026-12-16）

  - 声の特徴: ECAPA（speechbrain。動画から声を集める道具 from_video.py と同じモデル、voice_data/work/ecapa）
  - 学習はしない。家族の声の特徴を brain/people.json の voices に覚えて、近さ（cos）で比べるだけ。録音は残さない
  - 声を覚えるのは、カメラに1人だけ映っていて顔で誰か分かった直後の言葉だけ（ほかの人の声を覚えないように）
  - カメラに何人も映っているとき、1言ごとに声で話し手を選ぶ（人間も、目をつぶっていても声で家族が分かる）
"""
import io
import os
import threading

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ECAPA_DIR = os.path.join(BASE_DIR, "voice_data", "work", "ecapa")
SR = 16000
SAME = 0.30      # 同じ人とみなす近さ。本物の2人の声（2.5秒ずつ）で 同じ人 0.27〜0.58（真ん中 0.41）、違う人 -0.07〜0.13（12/16）
                 # 合成の声（AivisSpeech のコハクとまお）は違う人でも 0.67〜0.85 で見分けられない（試験には本物の声を使う）
MARGIN = 0.10    # 2番目に近い人とこれ以上離れていなければ、どちらとも言わない
MIN_SEC = 1.0    # これより短い声では見分けない
MAX_VOICES = 12
ADD_BELOW = 0.90

_lock = threading.Lock()
_enc = None


def _encoder():
    global _enc
    with _lock:
        if _enc is None:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy
            _enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=ECAPA_DIR,
                                                  run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
        return _enc


def features(wav_bytes):
    """wav（画面が送る 16kHz の1言）から声の特徴。短すぎる・静かすぎるときは None"""
    import soundfile as sf
    import torch
    a, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if a.ndim > 1:
        a = a.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        a = resample_poly(a, SR, sr).astype(np.float32)
    # 声のあるところだけ（30ms ごとの大きさが、静かなところの2倍より大きい）
    f = int(0.03 * SR)
    if len(a) < f * 10:
        return None
    e = np.sqrt(np.mean(a[:len(a) // f * f].reshape(-1, f) ** 2, axis=1))
    keep = np.repeat(e > max(np.percentile(e, 20) * 2.0, 1e-3), f)
    v = a[:len(keep)][keep]
    if len(v) < MIN_SEC * SR:
        return None
    enc = _encoder()
    with _lock, torch.no_grad():
        x = enc.encode_batch(torch.from_numpy(v[None, :])).squeeze().cpu().numpy()
    return x / (np.linalg.norm(x) + 1e-9)


def who(feat, people):
    """(見分けた id か None, 近さ, 一番近い人の id)。近さが足りない・2人目と近すぎるときは 見分けた id は None"""
    scores = []
    for pid, p in people.items():
        vs = p.get("voices") or []
        if vs:
            scores.append((float(np.max(np.asarray(vs, np.float32) @ feat)), pid))
    if not scores:
        return None, None, None
    scores.sort(reverse=True)
    best, pid = scores[0]
    second = scores[1][0] if len(scores) > 1 else -1.0
    return (pid if best >= SAME and best - second >= MARGIN else None), round(best, 3), pid


def add_voice(person, feat):
    vs = person.get("voices") or []
    if vs and float(np.max(np.asarray(vs, np.float32) @ feat)) >= ADD_BELOW:
        return False
    vs.append([round(float(v), 4) for v in feat])
    if len(vs) > MAX_VOICES:
        del vs[1]
    person["voices"] = vs
    return True
