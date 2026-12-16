"""
face_id.py - カメラの1コマから、話しかけている人を見分ける（アバターの 目。2026-12-16）

  - 顔を見つける: YuNet、顔の特徴（128個の数）: SFace。どちらも OpenCV の公開モデルで、手元の CPU で 1コマ 約0.1秒
  - 学習はしない。家族の顔の特徴を brain/people.json に覚えておき、近さ（cos）で比べるだけ
  - 写真は残さない。Gemini に見せる顔のまわりの小さな画像（384×384）は、その場で使うだけ
  - 山田さんの方針: 目は要るときだけ開ける（画面があいさつの前と、しばらく話していなかった後に1コマ撮る）

使い方:
  r = face_id.look(jpeg_bytes, people)  → {"state": "known"/"stranger"/"unsure"/"none", "pid", "score", "feat", "crop",
                                          "n": 映っている顔の数, "others": 一緒に映っている知っている人}
"""
import os
import threading
import urllib.request

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "voice_data", "face_models")
MODELS = {
    "yunet.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "sface.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
# 同じ人とみなす近さ。0.363 は SFace の作者が示す目安。0.25〜0.363 は どちらとも言えない（初めての人とも言わない）
SAME, NEW = 0.363, 0.25
MAX_FACES = 12        # 1人に覚えておく顔の数（髪型・眼鏡・明るさが変わっても見分けられるように少しずつ足す）
ADD_BELOW = 0.85      # 覚えている顔のどれともこれより近くなければ、新しい見え方として足す
LEARN_FROM = 0.5      # 見分けたときに見え方を覚えるのは、これ以上はっきり分かったときだけ（ぎりぎりで覚えると別の人の顔が混ざる。
                      # LFW: 同じ人の 95% が 0.49 以上、違う人の最大 0.41。12/16）
MIN_FACE = 60         # これより小さい顔（画素）は遠すぎるので見ない

_lock = threading.Lock()
_det = _rec = None


def _models():
    global _det, _rec
    with _lock:
        if _rec is None:
            os.makedirs(MODEL_DIR, exist_ok=True)
            for name, url in MODELS.items():
                path = os.path.join(MODEL_DIR, name)
                if not os.path.exists(path):
                    urllib.request.urlretrieve(url, path + ".tmp")
                    os.replace(path + ".tmp", path)
            _det = cv2.FaceDetectorYN.create(os.path.join(MODEL_DIR, "yunet.onnx"), "", (320, 320), 0.8)
            _rec = cv2.FaceRecognizerSF.create(os.path.join(MODEL_DIR, "sface.onnx"), "")
        return _det, _rec


def _crop(img, fs, size=384):
    """Gemini に見せる顔のまわり（顔の大きさの約2.4倍の四角。表情と肩のあたりまで）。何人も映っていれば全員が入るように"""
    m = 1.2 * max(max(f[2], f[3]) for f in fs)
    H, W = img.shape[:2]
    x0 = max(0, int(min(f[0] + f[2] / 2 for f in fs) - m)); x1 = min(W, int(max(f[0] + f[2] / 2 for f in fs) + m))
    y0 = max(0, int(min(f[1] + f[3] / 2 for f in fs) - m)); y1 = min(H, int(max(f[1] + f[3] / 2 for f in fs) + m))
    c = img[y0:y1, x0:x1]
    s = size / max(c.shape[:2])
    c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
    return cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def look(jpeg, people):
    """1コマを見て、誰かを返す。people は brain.list_people()（faces に覚えた顔の特徴）"""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"state": "none"}
    if img.shape[1] > 640:
        img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])))
    det, rec = _models()
    with _lock:
        det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = det.detect(img)
    faces = [f for f in (faces if faces is not None else []) if min(f[2], f[3]) >= MIN_FACE]
    if not faces:
        return {"state": "none"}
    # 何人も映っていたら、一番大きく映っている人（カメラに一番近い人）を話し手に。声で話すでは、1言ごとに声で選び直す
    faces = sorted(faces, key=lambda r: -r[2] * r[3])[:4]
    seen = [_who(rec, img, f, people) for f in faces]
    feat, best, best_pid = seen[0]
    state = "known" if best >= SAME else ("stranger" if best < NEW else "unsure")
    others = [p for _, s, p in seen[1:] if s >= SAME and p and p != best_pid]
    return {"state": state, "pid": best_pid if state == "known" else None, "score": round(best, 3),
            "feat": feat, "crop": _crop(img, faces), "n": len(faces), "others": list(dict.fromkeys(others))}


def _who(rec, img, f, people):
    """1つの顔の特徴と、一番近い家族（特徴, 近さ, id）"""
    with _lock:
        feat = rec.feature(rec.alignCrop(img, f)).flatten()
    feat = feat / (np.linalg.norm(feat) + 1e-9)
    best, best_pid = -1.0, None
    for pid, p in people.items():
        fs = p.get("faces") or []
        if fs:
            s = float(np.max(np.asarray(fs, np.float32) @ feat))
            if s > best:
                best, best_pid = s, pid
    return feat, best, best_pid


def add_face(person, feat):
    """person（people.json の1人）に顔の特徴を足す。足したら True。最初の顔（登録したとき）は消さない"""
    fs = person.get("faces") or []
    if fs and float(np.max(np.asarray(fs, np.float32) @ feat)) >= ADD_BELOW:
        return False
    fs.append([round(float(v), 4) for v in feat])
    if len(fs) > MAX_FACES:
        del fs[1]
    person["faces"] = fs
    return True
