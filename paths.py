"""paths.py - データの置き場（2026-12-16 山田さん: アバター生成とおじいちゃんを分ける）

プログラムは1つ（このフォルダ）。顔・声・人柄・会話の記録などのデータの置き場だけを、環境変数 MEMORIAL_DATA で替える。
  - 何も付けない: 今まで通りこのフォルダ（アバター生成）
  - MEMORIAL_DATA=C:\\dev\\grandpa: おじいちゃんのアプリ（start_grandpa.ps1 が付ける）
みんなで使う道具（マネキン・顔と声を見分けるモデルの重み・voice_tools）はプログラムのフォルダのまま。
"""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get("MEMORIAL_DATA") or CODE)
VOICE_DATA = os.path.join(DATA, "voice_data")
AV_STATIC = os.path.join(DATA, "static")    # 今のモデルの待機動画（avatar_idle*.mp4）。何も付けなければ画面の static と同じ
SHARED = os.path.join(CODE, "voice_data")   # みんなで使う道具（mannequin・face_models・work/ecapa）
SEPARATE = DATA != CODE
# 話すだけ（おじいちゃんのアプリ）: 学習・設定・モデルの切り替えを出さず、受け付けない
TALK_ONLY = os.environ.get("APP_MODE", "").strip() == "talk"

os.makedirs(VOICE_DATA, exist_ok=True)
os.makedirs(AV_STATIC, exist_ok=True)
