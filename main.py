import re
import os
import sys
import time
import requests
import traceback
import shutil
import subprocess
import secrets
import urllib.parse
import threading
import json
import base64
import io
import wave
from concurrent.futures import ThreadPoolExecutor

# Windows の cp932 環境での絵文字出力エラー対策
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
from fastapi import FastAPI, HTTPException, Depends, status, UploadFile, File, Form, Request
from html import escape as html_escape
from fastapi.responses import FileResponse, StreamingResponse, HTMLResponse, JSONResponse, RedirectResponse
import hashlib
import hmac
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel
from gradio_client import Client, handle_file

# Google Gemini API のインポート
from google import genai
from google.genai import types

# ====================================================
# 設定項目（現在の設定を保持しています）
# ====================================================

# 1. Basic認証
ADMIN_USERNAME = "a"
ADMIN_PASSWORD = os.environ.get("APP_PASSWORD") or "a"  # おじいちゃんのアプリは start_grandpa.ps1 が付ける

# 2. Gemini API キー（コードには書かず、環境変数 or 同じフォルダの .env から読み込む）
def load_env_file(path):
    """KEY=VALUE 形式の .env を読み、未設定の環境変数だけ補完する（追加パッケージ不要）"""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

load_env_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY が未設定です。main.py と同じフォルダの .env に GEMINI_API_KEY=... を書いてください。")

# 3. Colab サーバーの URL
#    .env に COLAB_FIXED_URL（ngrok の固定ドメイン）があれば常にそれを使い、クラウド同期は行わない
COLAB_FIXED_URL = os.environ.get("COLAB_FIXED_URL", "").strip().rstrip("/")
#    .env に NTFY_TOPIC があれば、Colab が Cloudflare トンネルの URL を投稿する ntfy のチャンネルから最新 URL を受け取る
#    （ngrok 無料枠の通信量上限に達したため 2026-10-03 から Cloudflare に移行。こちらが優先）
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "").strip()
if NTFY_TOPIC:
    COLAB_FIXED_URL = ""
COLAB_GRADIO_URL = COLAB_FIXED_URL or "https://7e42be673fb0f0c312.gradio.live"
gradio_client = None
# ngrok 無料プランの警告ページを飛ばすヘッダー（ngrok 以外では無視される）
TUNNEL_HEADERS = {"ngrok-skip-browser-warning": "true"}
# GPU への依頼は1つの接続を使い回す。15秒おきの見回りも同じ接続を使うので、話しかけたときに温まっている
# （新しく張ると、しばらくやり取りがなかった後は 0.47〜0.73秒、つないだままなら 0.2秒。2026-12-17）
GPU_HTTP = requests.Session()

# AivisSpeech 設定
AIVIS_URL = "http://127.0.0.1:10101"
SPEAKER_ID = 888753760

# 感情ラベル → 声のスタイル（まお）。顔は Colab 側の同名の感情ループを使い、声と顔の感情を一致させる
EMOTION_STYLE_IDS = {
    "normal": 888753760,  # ノーマル
    "happy": 888753762,   # あまあま
    "calm": 888753763,    # おちつき
    "sad": 888753765,     # せつなめ
}
EMOTION_ALIASES = {"nod": "calm", "curious": "normal"}  # 旧タグや想定外のタグの読み替え

def normalize_emotion(emotion):
    emotion = EMOTION_ALIASES.get(emotion, emotion)
    return emotion if emotion in EMOTION_STYLE_IDS else "normal"

# ====================================================
# ファイルパス設定
# ====================================================
import paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # プログラムの場所
DATA_DIR = paths.DATA  # データの置き場（アバター生成はプログラムと同じ、おじいちゃんは別。paths.py）
STATIC_DIR = os.path.join(BASE_DIR, "static")
AV_STATIC = paths.AV_STATIC  # 今のモデルの待機動画
FACE_IMG_PATH = os.path.join(DATA_DIR, "face.jpg")
OUTPUT_AUDIO_PATH = os.path.join(DATA_DIR, "output.wav")
FINAL_VIDEO_PATH = os.path.join(DATA_DIR, "final_output.mp4")

# ====================================================
# 1. Gemini の初期化
# ====================================================
# 会話の形式に関するルール（人物の設定は brain.py が前に付け足す）
SYSTEM_INSTRUCTION = """
以下の形式のルールを必ず守って返答してください：
1. 口調・一人称・語尾は、上の人物設定に従ってください（人物設定がなければ明るく親しみやすい口調）。
2. 会話のテンポを最優先するため、返答全体は20文字〜45文字程度に短くまとめてください。
3. 返答は必ず、相手の発言に合った短いリアクション（2〜6文字程度）と読点で始め、そのあとに本文を1文続けてください。
   リアクションは内容に合わせて毎回変え、同じ言葉を続けて使わないでください。
   リアクションの例: えー、 / そっか、 / いいね、 / うーん、 / なるほど、 / わあ、 / えっ、 / うんうん、
4. 文末は、その人物の話し方で自然に会話を完結させてください。
5. 返答の先頭に必ず感情タグ [normal], [happy], [calm], [sad] のいずれか1つを付与してください。
   声と表情がこの感情になるので、返答の内容と合うものを選んでください。
   ・嬉しい話題・楽しい話・感謝・挨拶: [happy]
   ・共感・励まし・労い・穏やかな相槌: [calm]
   ・悲しい話・残念な話・寂しさへの寄り添い: [sad]
   ・質問への答えや説明など、それ以外: [normal]
   例: [happy] わあ、今日も会えて嬉しいよ！
   例: [calm] そっか、今日は本当にお疲れさま。
   例: [sad] そうなんだ、それはさみしかったね。
   例: [normal] うーん、映画ならアニメがおすすめだよ。
6. 絵文字、記号、マークダウン記号（*や#）、括弧による注釈は一切含めないでください。
"""

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
GEMINI_MODEL = "gemini-3.5-flash-lite"

# 話している相手（家族）ごとの会話セッション。人格や記憶が更新されたら、保存済みの会話履歴から作り直す
import brain
import prep
import avatar_pack
import undo_log
import learn
import models
_chat_sessions = {}  # person_id -> (brain.version, chat)

def get_chat(person_id):
    cached = _chat_sessions.get(person_id)
    if cached and cached[0] == brain.version["n"]:
        return cached[1]
    history = [types.Content(role=r, parts=[types.Part(text=t)]) for r, t in brain.recent_history(person_id)]
    chat = gemini_client.chats.create(
        model=GEMINI_MODEL,
        config=types.GenerateContentConfig(
            system_instruction=brain.build_system_instruction(SYSTEM_INSTRUCTION, person_id),
            temperature=0.7,
            max_output_tokens=150,
        ),
        history=history,
    )
    _chat_sessions[person_id] = (brain.version["n"], chat)
    return chat

# ----------------------------------------------------
# 声の返事の作り方（2026-12-03 案A）
#   live_vc: Gemini 4 Live が声で返事 → 1〜4秒のかたまり → Colab で学習した声（Seed-VC）に変換 → 口パク
#   classic: 3.5 Flash Lite が文章 → Colab で声を合成（AivisSpeech）→ 口パク（今までの方式）
#   live_vc は Colab の声変換が準備できているときだけ使い、だめなら classic に戻る
# ----------------------------------------------------
VOICE_ENGINE = os.environ.get("VOICE_ENGINE", "live_vc").strip()
VC_MODEL_PATH = os.environ.get("VC_MODEL_PATH", os.path.join(DATA_DIR, "voice_data", "seedvc_live", "model.pth"))
VC_REF_PATH = os.environ.get("VC_REF_PATH", os.path.join(DATA_DIR, "voice_data", "seedvc_live", "ref.wav"))
# 変換のしかた（モデルと同じフォルダの settings.json。なければ今までの小さいモデルの変換）。"id" が Colab のものと違えば送り直す
VC_SETTINGS_PATH = os.path.join(os.path.dirname(VC_MODEL_PATH), "settings.json")


def local_vc_id():
    try:
        return json.load(open(VC_SETTINGS_PATH, encoding="utf-8")).get("id") if os.path.exists(VC_SETTINGS_PATH) else None
    except Exception:
        return None
# Live は声だけを返す（感情タグを付けられない）ので、形式のルールから感情タグを除く。感情は別に判定する
# 「必ず短いリアクションから始める」は、文章→声の方式で最初の区間を短くして早く話し始めるためのもの。
# Live は始まりの速さが変わらず、決まった言い出しは機械っぽいので入れない（2026-12-03 山田さん）
# 声の調子の指示は、聞き比べで「指示ありのほうが気持ちがこもっている」（2026-12-03 山田さん）
LIVE_INSTRUCTION = """
以下のルールを必ず守って、声で返答してください：
1. 口調・一人称・語尾は、上の人物設定に従ってください（人物設定がなければ明るく親しみやすい口調）。
2. 会話のテンポを最優先するため、返答全体は20文字〜45文字程度に短くまとめてください。
3. 文末は、その人物の話し方で自然に会話を完結させてください。
4. 声の調子は、相手の気持ちに寄り添って自然に変えてください。嬉しい話には明るく弾んだ声で、
   悲しい話や落ち込んでいる話には、ゆっくり、やさしく、静かな声で。疲れている相手には、いたわるように穏やかに。
"""
import live_voice
live = live_voice.LiveVoice(gemini_client)
# 変換に付ける直前の声の長さと最初のかたまりの長さは、今の声のモデルの設定（settings.json）に合わせる。
# 大きいモデルの G は直前の声 2秒（4秒だと変換が話す速さに遅れる）、最初のかたまり 1.8〜2.2秒
# （G は変換が 0.6〜0.9秒かかり、1.5〜2.0 だと6問中3回すき間。2026-12-10）。
# モデルを切り替える・学習し直す・↶ で戻すと声のモデルが替わるので、返事のたびに読み直す
# （前は起動したときだけ読んでいて、切り替えたあとも前のモデルの長さのままだった。2026-12-16）
_LIVE_DEFAULTS = (live_voice.CTX_SEC, live_voice.FIRST_MIN, live_voice.FIRST_MAX)
_vc_settings_seen = [None]

def apply_vc_settings():
    try:
        st = os.stat(VC_SETTINGS_PATH) if os.path.exists(VC_SETTINGS_PATH) else None
        key = (st.st_mtime, st.st_size) if st else None
        if key == _vc_settings_seen[0]:
            return
        _vc_settings_seen[0] = key
        cfg = json.load(open(VC_SETTINGS_PATH, encoding="utf-8")) if st else {}
        if "LIVE_CTX" not in os.environ:
            live_voice.CTX_SEC = float(cfg["ctx_sec"]) if cfg.get("ctx_sec") is not None else _LIVE_DEFAULTS[0]
        if "LIVE_SEG" not in os.environ:
            first = cfg.get("first_seg")
            live_voice.FIRST_MIN, live_voice.FIRST_MAX = (float(first[0]), float(first[1])) if first else _LIVE_DEFAULTS[1:]
    except Exception as _e:
        print(f"⚠️ 声変換の設定を読めませんでした: {_e}")

apply_vc_settings()

def live_system_instruction(person_id):
    return brain.build_system_instruction(LIVE_INSTRUCTION, person_id)

SEE_NOTE = ("添えた画像は、いま目の前にいる相手の顔です。表情や様子（眠そう・疲れていそう・うれしそう・髪型が変わった など）に"
            "気づいたら、自然にひとことふれてもかまいません（決めつけず、気になったときだけ）。"
            "画像や写真という言葉は使わず、目の前で見ているように話してください。")

def greet_message(person_id, look=None):
    """開いたときのあいさつを頼む文（相手には見せない）。look = アバターの目で見た結果（初めての人なら はじめまして）"""
    see = SEE_NOTE if look and look.get("crop") else ""
    people = brain.list_people()
    if look and look["state"] == "stranger":
        # 名前だけ登録してあって、まだ顔を覚えていない家族がいれば、はじめましてと決めつけない（2026-12-16）
        faceless = [p.get("call_name") or p.get("name") for p in people.values() if not p.get("faces") and p.get("name")]
        if faceless:
            return ("（だれかが、いま会いに来てくれました。顔をまだよく覚えていないので、だれか分かりません。"
                    f"家族の {'・'.join(faceless[:5])} のだれかかもしれないし、初めて会う人かもしれません。"
                    "はじめましてと決めつけず、あなたから先に、やさしく あいさつして、だれか聞いてください。"
                    f"{see}この括弧の中の文には触れないでください）")
        return ("（初めて見る人が、いま会いに来てくれました。あなたから先に、はじめましてと短く自己紹介して、"
                f"相手の名前を聞いてください。{see}この括弧の中の文には触れないでください）")
    person = people.get(person_id) or {}
    call = person.get("call_name") or person.get("name") or ""
    others = [people[o].get("call_name") or people[o].get("name") for o in (look or {}).get("others", []) if o in people]
    if call and others:  # 何人も一緒に来てくれた
        return (f"（{'と'.join([call] + others)}が、いっしょに会いに来てくれました。あなたから先に、"
                f"みんなの名前を呼んで短くあいさつして、ひとこと話しかけてください。{see}この括弧の中の文には触れないでください）")
    who = f"{call}が" if call else "相手が"
    return (f"（{who}いま会いに来てくれました。あなたから先に、短くあいさつして、ひとこと話しかけてください。"
            f"{see}この括弧の中の文には触れないでください）")


def one_off_chat(person_id):
    """あいさつ用。いつもの会話と同じ人物設定と記録で作るが、この1回は会話の記録に残さない"""
    history = [types.Content(role=r, parts=[types.Part(text=t)]) for r, t in brain.recent_history(person_id)]
    return gemini_client.chats.create(
        model=GEMINI_MODEL, history=history,
        config=types.GenerateContentConfig(system_instruction=brain.build_system_instruction(SYSTEM_INSTRUCTION, person_id),
                                           temperature=0.7, max_output_tokens=150))

def say_segments(text):
    """決まった文を文ごとに区切って (感情, 文) を返す（Gemini を使わない）"""
    parts = [p for p in re.split(r"(?<=[。！？!?])", text.strip()) if p.strip()]
    return [("calm", p.strip()) for p in parts] or [("calm", text.strip())]

if VOICE_ENGINE == "live_vc":
    live.prewarm(live_system_instruction(brain.GUEST_ID))  # 最初の返事から接続待ちをなくす

EMOTION_PROMPT = ("次の発言に、やさしいおじいちゃん・おばあちゃんが返事をするとき、どの気持ちで返すのが合うかを "
                  "happy, calm, sad, normal から1つだけ英単語で答えてください。"
                  "嬉しい話題・感謝・挨拶は happy、共感・励まし・労いは calm、悲しい話・寂しさは sad、質問への答えや説明は normal。\n発言: ")
emotion_executor = ThreadPoolExecutor(max_workers=2)

EMOTION_MODE = os.environ.get("EMOTION_MODE", "local").strip()  # local = 手元の小さいモデル（無料枠を使わない）、gemini = 今までの判定
if EMOTION_MODE == "local":
    import emotion_local
    emotion_local.prewarm()

def classify_emotion(message):
    """Live の返事の感情（顔と合わせる）。相手の発言から判定（Live と並行、1.2秒で打ち切り）。
    既定は手元の小さいモデル（emotion_local、約3ミリ秒）。EMOTION_MODE=gemini で 3.5 Flash Lite"""
    if EMOTION_MODE == "local":
        try:
            return normalize_emotion(emotion_local.classify(message))
        except Exception as e:
            print(f"⚠️ 感情の判定（手元）に失敗: {e}")
            return "normal"
    try:
        r = gemini_client.models.generate_content(
            model=GEMINI_MODEL, contents=EMOTION_PROMPT + message,
            # 5 だと calm が cal で切れて normal になっていた（2026-12-04）
            config=types.GenerateContentConfig(temperature=0, max_output_tokens=12))
        m = re.search(r"happy|calm|sad|normal", (r.text or "").lower())
        return normalize_emotion(m.group(0)) if m else "normal"
    except Exception:
        return "normal"

print("⚡ AI エンジンをウォームアップ中...")
try:
    gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="ping",
        config=types.GenerateContentConfig(max_output_tokens=5)
    )
    print("✅ AI 思考エンジンの準備完了（即レスモード）")
except Exception as e:
    print("⚠️ ウォームアップスキップ:", e)

SYNC_ENDPOINTS = [
    "https://api.cl1p.net/kaeru510-memorial"
]
CACHE_URL_FILE = os.path.join(DATA_DIR, "colab_url.txt")

_ntfy_cache = {"url": None, "checked": 0.0, "time": 0}

_ntfy_bg = threading.Lock()  # 裏での問い合わせは1つだけ

def _ntfy_refresh_bg():
    try:
        _poll_ntfy()
    finally:
        _ntfy_bg.release()

def fetch_url_from_ntfy():
    """ntfy のチャンネルから、Colab が最後に投稿したトンネル URL を取得（20秒キャッシュ）"""
    # GPU の準備を待っている間は早く気づけるよう4秒（2026-12-17）
    if _ntfy_cache["url"] and time.time() - _ntfy_cache["checked"] < (20 if colab_lips_ready else 2):
        return _ntfy_cache["url"]
    # 口パクが使えるときは、今の URL のまま返して問い合わせは裏で（問い合わせ約0.8秒を返事の最初の区間が待っていた。
    # 見回りは15秒おき・キャッシュは20秒なので、約3回に1回、話しかけたときに古くなっていた。2026-12-17）
    if _ntfy_cache["url"] and colab_lips_ready:
        if _ntfy_bg.acquire(blocking=False):
            threading.Thread(target=_ntfy_refresh_bg, daemon=True).start()
        return _ntfy_cache["url"]
    return _poll_ntfy()

def _poll_ntfy():
    try:
        r = requests.get(f"https://ntfy.sh/{NTFY_TOPIC}/json", params={"poll": "1", "since": "12h"}, timeout=5)
        urls = []
        for line in r.text.splitlines():
            try:
                msg = json.loads(line)
            except Exception:
                continue
            text = (msg.get("message") or "").strip()
            if msg.get("event") == "message" and text.startswith("https://"):
                urls.append((text, msg.get("time") or 0))
        if urls:
            _ntfy_cache["url"], _ntfy_cache["time"] = urls[-1]
        _ntfy_cache["checked"] = time.time()
    except Exception as e:
        print(f"ℹ️ ntfy から URL を取得できませんでした: {e}")
    return _ntfy_cache["url"]

def gpu_url_stale():
    """GPU を借り直したのに、まだ前の GPU の URL しか届いていない（返した GPU は消えきるまで少し動いている。2026-12-17）"""
    import colab_launch as _cl
    return bool(_cl.state.get("fresh_since")) and _ntfy_cache["time"] < _cl.state["fresh_since"]


def gpu_can_talk():
    """口パクが使えるか（見回りは15秒おきなので、借り直した直後は前の結果が残っている。そのときは使えない扱い）"""
    return (colab_lips_ready or colab_tts_ready) and not gpu_url_stale()


def fetch_latest_colab_url():
    """クラウド同期エンドポイントまたはローカルキャッシュから最新のColab URLを取得"""
    global COLAB_GRADIO_URL, gradio_client
    if NTFY_TOPIC:
        url = fetch_url_from_ntfy()
        if url and url != COLAB_GRADIO_URL:
            print(f"🔄 Colab の最新 URL を受け取りました: {url} ({time.strftime('%H:%M:%S')})")
            COLAB_GRADIO_URL = url
            gradio_client = None
            try:
                open(CACHE_URL_FILE, "w", encoding="utf-8").write(url)
            except Exception:
                pass
        return COLAB_GRADIO_URL
    if COLAB_FIXED_URL:
        return COLAB_GRADIO_URL  # 固定URL運用（画面の鉛筆から一時的に変えた場合はその値）
    for ep in SYNC_ENDPOINTS:
        try:
            res = requests.get(ep, timeout=2)
            if res.ok:
                remote_url = res.text.strip()
                if remote_url.startswith("http") and ("gradio.live" in remote_url or "trycloudflare.com" in remote_url or "ngrok" in remote_url):
                    if remote_url != COLAB_GRADIO_URL:
                        print(f"🔄 最新のColab URLを自動同期しました ({ep.split('/')[2]}): {remote_url}")
                        COLAB_GRADIO_URL = remote_url
                        gradio_client = None  # 再接続を促す
                        try:
                            with open(CACHE_URL_FILE, "w", encoding="utf-8") as f:
                                f.write(remote_url)
                        except Exception:
                            pass
                    return remote_url
        except Exception:
            pass

    # クラウド同期が応答しない場合はローカルキャッシュを確認
    if os.path.exists(CACHE_URL_FILE):
        try:
            with open(CACHE_URL_FILE, "r", encoding="utf-8") as f:
                saved = f.read().strip()
                if saved.startswith("http") and ("gradio.live" in saved or "trycloudflare.com" in saved or "ngrok" in saved):
                    if saved != COLAB_GRADIO_URL:
                        COLAB_GRADIO_URL = saved
                        gradio_client = None
                    return saved
        except Exception:
            pass

    return COLAB_GRADIO_URL

def get_gradio_client():
    """リクエスト時に接続を試みる（最新URLを自動取得し、失敗時は再取得）"""
    global gradio_client, COLAB_GRADIO_URL

    # まず最新URLを同期
    fetch_latest_colab_url()

    if gradio_client is None:
        print(f"🌐 Colab サーバーへ接続中: {COLAB_GRADIO_URL}")
        try:
            gradio_client = Client(COLAB_GRADIO_URL, headers=TUNNEL_HEADERS)
            print("✅ Colab 接続完了！")
        except Exception as e:
            # 接続失敗時、もう一度最新URLの同期を試みる
            print(f"⚠️ 接続失敗、最新URLを再チェック中...: {e}")
            latest_url = fetch_latest_colab_url()
            if latest_url and latest_url != COLAB_GRADIO_URL:
                try:
                    COLAB_GRADIO_URL = latest_url
                    gradio_client = Client(COLAB_GRADIO_URL, headers=TUNNEL_HEADERS)
                    print("✅ 再取得URLでのColab接続完了！")
                    return gradio_client
                except Exception:
                    pass
            print(f"❌ Colab 接続失敗: {COLAB_GRADIO_URL}")
            raise HTTPException(
                status_code=503,
                detail=f"Colabサーバー（{COLAB_GRADIO_URL}）に接続できませんでした。Colabセルが実行中か確認してください。"
            )
    return gradio_client

# ====================================================
# AivisSpeech 音声合成（起動直後でエンジン未準備なら最大30秒待つ）
# ====================================================
def synthesize_speech(text, wait_sec=30, pre_silence=None, post_silence=None, speaker=SPEAKER_ID, intonation=None):
    """pre_silence / post_silence: 音声前後の無音（秒）。区間分割時はつなぎ目の間を詰めるため短くする"""
    deadline = time.time() + wait_sec
    while True:
        try:
            query_res = requests.post(
                f"{AIVIS_URL}/audio_query",
                params={"text": text, "speaker": speaker},
                timeout=10
            )
            break
        except requests.exceptions.ConnectionError:
            if time.time() > deadline:
                raise
            time.sleep(1)
    query_res.raise_for_status()
    query_data = query_res.json()

    # ★ 話速を 1.22倍 に設定（自然な早口で動画総フレーム数を大幅削減）
    query_data["speedScale"] = 1.22
    if intonation is not None:
        query_data["intonationScale"] = intonation  # AivisSpeech では感情表現の強さ（1.0→重み1、2.0→重み10）
    if pre_silence is not None:
        query_data["prePhonemeLength"] = pre_silence
    if post_silence is not None:
        query_data["postPhonemeLength"] = post_silence

    synth_res = requests.post(
        f"{AIVIS_URL}/synthesis",
        params={"speaker": speaker},
        json=query_data,
        timeout=30
    )
    synth_res.raise_for_status()
    return synth_res.content

def warmup_aivis():
    """初回合成だけ遅い（約3.6秒→2回目以降1.5秒）ので、起動時に裏で1回合成しておく"""
    try:
        t0 = time.time()
        synthesize_speech("こんにちは。", wait_sec=90)
        print(f"🔥 音声合成ウォームアップ完了 ({time.time() - t0:.2f}秒)")
    except Exception as e:
        print(f"⚠️ 音声合成ウォームアップスキップ: {e}")

threading.Thread(target=warmup_aivis, daemon=True).start()

# ====================================================
# FastAPI アプリ初期化
# ====================================================
# 入り口の守り（2026-12-17 公開に向けて作り直し）: すべての道（画面・API・static・説明のページ）を下の auth_gate で守る。
#   アバター生成（8000）: 今まで通り Basic 認証（ブラウザの窓に a と パスワード）
#   話すだけのアプリ（おじいちゃん）: 合言葉のページ。1回入れると、そのスマホは1年覚える（家族が毎回打たなくてよい）。
#     Basic 認証は この PC の中から直接来たときだけ（send_model・試験の道具）。Tailscale を通ってきたら合言葉だけ
#   まちがいが続いたら、しばらく受け付けない（1つの所から15分に5回、全体で15分に30回）
PUBLIC_LOGIN = paths.TALK_ONLY
APP_NAME = os.environ.get("NAME") or "アバター"  # 合言葉のページの題（app.env の NAME）
AUTH_COOKIE = "memorial_login"
FAIL_MAX, FAIL_ALL_MAX, FAIL_WIN = 5, 30, 15 * 60
_fails, _fails_all, _fail_lock = {}, [], threading.Lock()

def _cookie_value():
    key = (ADMIN_PASSWORD + "|" + os.environ.get("ADMIN_TOKEN", "")).encode("utf-8")  # 合言葉を変えると、覚えたスマホも入り直し
    return hmac.new(key, b"memorial-login-v1", hashlib.sha256).hexdigest()

def _basic_ok(header):
    if not header or not header.lower().startswith("basic "):
        return False
    try:
        user, _, pw = base64.b64decode(header[6:]).decode("utf-8").partition(":")
    except Exception:
        return False
    return secrets.compare_digest(user.encode("utf-8"), ADMIN_USERNAME.encode("utf-8")) & \
        secrets.compare_digest(pw.encode("utf-8"), ADMIN_PASSWORD.encode("utf-8"))

def _client_ip(request):
    xff = request.headers.get("x-forwarded-for")  # Tailscale を通ると付く（元の相手）
    return xff.split(",")[0].strip() if xff else (request.client.host if request.client else "?")

def _locked(ip):
    now = time.time()
    with _fail_lock:
        _fails[ip] = [t for t in _fails.get(ip, []) if now - t < FAIL_WIN]
        _fails_all[:] = [t for t in _fails_all if now - t < FAIL_WIN]
        return len(_fails[ip]) >= FAIL_MAX or len(_fails_all) >= FAIL_ALL_MAX

def _failed(ip):
    with _fail_lock:
        _fails.setdefault(ip, []).append(time.time())
        _fails_all.append(time.time())
    print(f"🔒 合言葉・パスワードのまちがい（{ip}）")

app = FastAPI(title="LipSync AI Chat API",
              **({"docs_url": None, "redoc_url": None, "openapi_url": None} if PUBLIC_LOGIN else {}))

# ====================================================
# アバターの目（2026-12-16 山田さん: 人と話すときと同じに。目は要るときだけ開ける、顔は記憶なので覚えてよい）
# 画面があいさつの前と、しばらく話していなかった後にカメラで1コマ撮って /api/look に送る。
# 誰かは手元で見分け（face_id、トークンを使わない）、Gemini には あいさつ・人が替わった・初めての人 のときだけ顔を1回見せる。
# 初めての人は、アバターが名前を聞き、答えから家族に登録して顔を覚える（登録済みの家族の名前なら、その人に顔を足す）
# ====================================================
import face_id
LOOKS = {}  # look_id -> {"state", "pid", "score", "feat", "crop", "used", "tries", "t"}
LOOKS_LOCK = threading.Lock()
LOOK_KEEP_SEC = 30 * 60
STRANGER_TRIES = 3  # 名前が聞き取れるまで、初めての人の答えを見る回数

def _person_brief(pid):
    p = brain.list_people().get(pid) or {}
    return {"pid": pid, "name": p.get("name", ""), "relation": p.get("relation", "")} if pid else {"pid": None}

@app.post("/api/look")
def api_look(image: UploadFile = File(...)):
    t = time.time()
    r = face_id.look(image.file.read(), brain.list_people())
    if r["state"] == "known" and r["score"] >= face_id.LEARN_FROM:
        brain.remember_face(r["pid"], r["feat"])  # 見え方が変わっていれば、その顔も覚える
    look_id = secrets.token_hex(6)
    with LOOKS_LOCK:
        for k in [k for k, v in LOOKS.items() if t - v["t"] > LOOK_KEEP_SEC]:
            LOOKS.pop(k, None)
        LOOKS[look_id] = {**r, "used": False, "tries": 0, "t": t}
    print(f"👀 見た: {r['state']} {r.get('pid') or ''} 近さ {r.get('score', '-')}（{time.time() - t:.2f}秒）")
    return {"look_id": look_id, "state": r["state"], "score": r.get("score"), "n": r.get("n", 0),
            "others": r.get("others", []), **_person_brief(r.get("pid"))}

def _warm_ear():
    """耳（声で話し手を見分ける）を起動したときに読み込んでおく。読み込みに約2.7秒かかり、
    前は起動して最初に声で話したときの返事がその分遅れていた（2026-12-17）"""
    try:
        import voice_id
        enc = voice_id._encoder()
        import torch
        with voice_id._lock, torch.no_grad():
            enc.encode_batch(torch.zeros(1, voice_id.SR * 2))  # 1回目の計算の慣らし
    except Exception as e:
        print(f"ℹ️ 耳の読み込みを後回しにしました: {e}")

threading.Thread(target=_warm_ear, daemon=True).start()

@app.post("/api/hear")
def api_hear(audio: UploadFile = File(...), solo_pid: str = Form("")):
    """声で話すの1言から、話している家族を見分ける（耳）。solo_pid = さっきカメラに1人だけ映っていて顔で分かった人。
    その人の声だと考えてよいとき（ほかの家族の声に近くない）は、その声を覚える"""
    import voice_id
    t = time.time()
    try:
        feat = voice_id.features(audio.file.read())
    except Exception as e:
        print(f"⚠️ 声を見分けられませんでした: {e}")
        return {"pid": None}
    if feat is None:
        return {"pid": None}
    people = brain.list_people()
    pid, score, nearest = voice_id.who(feat, people)
    learned = False
    if solo_pid in people and (nearest in (None, solo_pid) or (score or 0) < voice_id.SAME):
        learned = brain.remember_voice(solo_pid, feat)
    print(f"👂 聞いた: {pid or '分からない'} 近さ {score}{'（声を覚えた: ' + solo_pid + '）' if learned else ''}（{time.time() - t:.2f}秒）")
    return {"pid": pid, "score": score, **({"name": people[pid].get("name", "")} if pid else {})}

@app.get("/api/look/{look_id}")
def api_look_state(look_id: str):
    with LOOKS_LOCK:
        lk = LOOKS.get(look_id)
    if not lk:
        raise HTTPException(404, "見た記録がありません")
    return {"state": lk["state"], **_person_brief(lk.get("pid"))}

class LookAssignRequest(BaseModel):
    pid: str

@app.post("/api/look/{look_id}/assign")
def api_look_assign(look_id: str, req: LookAssignRequest):
    """見分けが違ったとき、設定で選び直した人の顔として覚える"""
    with LOOKS_LOCK:
        lk = LOOKS.get(look_id)
    if not lk or "feat" not in lk or req.pid not in brain.list_people():
        return {"ok": False}
    brain.remember_face(req.pid, lk["feat"])
    with LOOKS_LOCK:
        lk.update(state="known", pid=req.pid)
    print(f"👀 選び直し: この顔を {req.pid} として覚えた")
    return {"ok": True}

NAME_PROMPT = ("アバター（亡くなった人の人格）が、初めて会った人に はじめまして と名前を聞きました。次は相手が話した言葉です。\n"
               "相手が自分の名前を言っていれば、名前・亡くなった人から見た続柄（孫・娘・友人 など。言っていなければ空）・"
               "呼んでほしい呼び方（言っていなければ空）を取り出して、JSON だけで答えてください。名前を言っていなければ name は空。\n"
               '形: {"name": "", "relation": "", "call_name": ""}\n相手の言葉: ')

def _register_stranger(look_id, text):
    """初めての人の答えから名前を取り出し、家族に登録して顔を覚える（裏で。Gemini を1回だけ使う）"""
    try:
        r = gemini_client.models.generate_content(
            model=GEMINI_MODEL, contents=NAME_PROMPT + text,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
        d = json.loads(r.text or "{}")
        name = (d.get("name") or "").strip()
        if not name:
            return
        with LOOKS_LOCK:
            lk = LOOKS.get(look_id)
        if not lk or lk["state"] != "stranger":
            return
        pid = brain.find_person_by_name(name)
        if not pid:
            pid, _ = brain.upsert_person({"name": name, "relation": (d.get("relation") or "").strip(),
                                          "call_name": (d.get("call_name") or "").strip()})
        brain.remember_face(pid, lk["feat"])
        with LOOKS_LOCK:
            lk.update(state="known", pid=pid)
        print(f"👀 初めての人を覚えた: {name}（{pid}）")
    except Exception as e:
        print(f"⚠️ 初めての人の名前を取り出せませんでした: {e}")

def look_for_turn(req):
    """この返事で使う目の結果: (look, Gemini に見せる顔 jpeg か None, 頼む文の前に付ける括弧の文)。
    顔を見せるのは1回だけ。初めての人には、名前が分かるまで、名前を聞いたことを伝える"""
    with LOOKS_LOCK:
        lk = LOOKS.get(req.look_id) if req.look_id else None
        if not lk:
            return None, None, ""
        image = lk.get("crop") if not lk["used"] else None
        lk["used"] = True
        stranger = lk["state"] == "stranger" and req.mode == "chat" and lk["tries"] < STRANGER_TRIES
        if stranger:
            lk["tries"] += 1
    note = ""
    if stranger:
        threading.Thread(target=_register_stranger, args=(req.look_id, req.message), daemon=True).start()
        note = ("あなたは さっき、この相手に だれか（名前）を聞いています。"
                "名前を教えてもらえたら、その名前で呼んで、うれしく迎えてください。")
    if image and req.mode == "chat":
        note += SEE_NOTE
    return lk, image, (f"（{note}この括弧の中の文には触れないでください）\n" if note else "")


os.makedirs(STATIC_DIR, exist_ok=True)
@app.get("/static/{name}")
def av_static(name: str):
    """今のモデルの待機動画はデータの置き場から（おじいちゃんのアプリは別の顔。2026-12-16）。ほかは画面の static"""
    p = os.path.join(AV_STATIC, name)
    if os.path.basename(name) == name and name.startswith("avatar_idle") and (paths.SEPARATE or os.path.isfile(p)):
        if os.path.isfile(p):
            return FileResponse(p)
        raise HTTPException(404)  # 別のアプリの顔を出さない
    p = os.path.join(STATIC_DIR, name)
    if os.path.basename(name) == name and os.path.isfile(p):
        return FileResponse(p)
    raise HTTPException(404)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# 話すだけ（おじいちゃんのアプリ）で受け付けない操作。会話・見分け・思い出・GPU を借りるのは使える（2026-12-16）
TALK_ONLY_BLOCK = ("/api/avatar/", "/api/colab/stop", "/api/colab_url", "/api/learn/", "/api/models/", "/api/people/",
                   "/api/persona", "/api/prep/", "/api/send/", "/api/setup_emotions", "/api/stream/start", "/api/undo", "/api/voices/select",
                   "/upload_avatar")
LAST_ACT = [time.time()]  # 最後に人が操作した時刻（GPU を自動で返すため。2026-12-16）

@app.middleware("http")
async def no_stale_pages(request, call_next):
    """画面（html・js）はブラウザに毎回確かめさせる（変わっていなければ 304 で中身は送らない）。
    アプリを直したあとも、ブラウザが前の画面を使い続けていた（2026-12-15 試験で見つけた）"""
    path = request.url.path
    if paths.TALK_ONLY and request.method != "GET" and path.startswith(TALK_ONLY_BLOCK) and path != "/api/models/receive":  # 受け取りは合言葉で守る
        return JSONResponse({"detail": "このアプリでは使えません（話すだけ）"}, status_code=403)
    if request.method == "POST" and path not in ("/api/colab/start", "/api/colab/stop"):
        LAST_ACT[0] = time.time()  # 人が何かした（話す・学習・保存など。画面の定期の問い合わせは GET だけ）
    res = await call_next(request)
    if path == "/" or path.endswith((".html", ".js", ".css")):
        res.headers["Cache-Control"] = "no-cache"
    return res

@app.middleware("http")
async def auth_gate(request, call_next):
    """すべての道の入り口（説明は PUBLIC_LOGIN の上）。後に足したこの関数がいちばん外側で動く"""
    path = request.url.path
    proxied = "x-forwarded-for" in request.headers
    if PUBLIC_LOGIN:
        if path == "/login":
            return await call_next(request)
        c = request.cookies.get(AUTH_COOKIE)
        if c and secrets.compare_digest(c.encode("utf-8"), _cookie_value().encode("utf-8")):
            if path == "/api/models/receive" and proxied:  # モデルの受け取りは この PC の中からだけ
                return JSONResponse({"detail": "この PC の中からだけ受け付けます"}, status_code=403)
            return await call_next(request)
    header = request.headers.get("authorization")
    if header and not (PUBLIC_LOGIN and proxied):
        ip = _client_ip(request)
        if _locked(ip):
            return JSONResponse({"detail": "まちがいが続いたので、しばらく待ってください"}, status_code=429)
        if _basic_ok(header):
            return await call_next(request)
        _failed(ip)
    if PUBLIC_LOGIN:
        if request.method == "GET" and (path == "/" or path.endswith(".html")):
            return RedirectResponse("/login", status_code=303)
        return JSONResponse({"detail": "合言葉が必要です"}, status_code=401)
    return JSONResponse({"detail": "認証に失敗しました"}, status_code=401, headers={"WWW-Authenticate": "Basic"})

LOGIN_HTML = """<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{name}</title>
<style>body{{font-family:system-ui,sans-serif;background:#f6f3ee;color:#222;display:flex;min-height:100vh;margin:0;
align-items:center;justify-content:center}}form{{background:#fff;padding:32px 24px;border-radius:16px;width:min(88vw,360px);
box-shadow:0 2px 12px rgba(0,0,0,.08)}}h1{{font-size:22px;margin:0 0 20px}}label{{font-size:17px}}
input{{width:100%;box-sizing:border-box;font-size:22px;padding:12px;margin:10px 0 18px;border:1px solid #bbb;border-radius:10px}}
button{{width:100%;font-size:20px;padding:14px;border:0;border-radius:10px;background:#3a6ea5;color:#fff}}
p{{color:#b33;font-size:16px;margin:0 0 12px}}</style></head><body>
<form method="post" action="/login"><h1>{name}</h1>{msg}<label for="pw">合言葉</label>
<input id="pw" name="pw" type="password" autocomplete="current-password" autofocus required>
<button type="submit">入る</button></form></body></html>"""

@app.get("/login")
def login_page():
    if not PUBLIC_LOGIN:
        raise HTTPException(404)
    return HTMLResponse(LOGIN_HTML.format(name=html_escape(APP_NAME), msg=""), headers={"Cache-Control": "no-store"})

@app.post("/login")
async def login_post(request: Request):
    if not PUBLIC_LOGIN:
        raise HTTPException(404)
    ip = _client_ip(request)
    if _locked(ip):
        msg = "<p>まちがいが続いたので、15分ほど待ってから入れてください</p>"
        return HTMLResponse(LOGIN_HTML.format(name=html_escape(APP_NAME), msg=msg), status_code=429)
    pw = str((await request.form()).get("pw", ""))
    if not secrets.compare_digest(pw.encode("utf-8"), ADMIN_PASSWORD.encode("utf-8")):
        _failed(ip)
        return HTMLResponse(LOGIN_HTML.format(name=html_escape(APP_NAME), msg="<p>合言葉がちがいます</p>"), status_code=401)
    res = RedirectResponse("/", status_code=303)
    res.set_cookie(AUTH_COOKIE, _cookie_value(), max_age=365 * 24 * 3600, httponly=True, secure=True, samesite="lax")
    return res

class ChatRequest(BaseModel):
    message: str

# ====================================================
# エンドポイント定義
# ====================================================
@app.get("/")
def read_root():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        if paths.TALK_ONLY:  # 話すだけ: 学習・設定・モデルの切り替えを出さない（画面の CSS が body.talk-only で隠す）
            html = open(index_file, encoding="utf-8").read().replace("<body>", '<body class="talk-only">', 1)
            return HTMLResponse(html, headers={"Cache-Control": "no-cache"})
        return FileResponse(index_file)
    return {"message": "index.html が見つかりません。"}

# ====================================================
# Colab GPU による口パク動画生成（ダイレクトAPI優先、失敗時 Gradio Client）
# ====================================================
def generate_video(audio_path, out_path, start_frame=0, emotion="normal", ramp_in=0, view=None):
    """start_frame: ループ動画の何コマ目から合成するか（ダイレクトAPIのみ対応）"""
    global gradio_client
    t0 = time.time()
    colab_url = fetch_latest_colab_url()

    # 【超高速優先ルート】ダイレクトAPI (/api/generate) へ音声のみ一撃POST
    try:
        with open(audio_path, "rb") as f:
            res = requests.post(
                f"{colab_url}/api/generate",
                files={"audio": ("output.wav", f, "audio/wav")},
                data={"start_frame": str(int(start_frame)), "emotion": emotion, "ramp_in": str(ramp_in), **(view or {})},
                headers=TUNNEL_HEADERS,
                timeout=20
            )
        if res.ok and len(res.content) > 1000:
            with open(out_path, "wb") as out_f:
                out_f.write(res.content)
            print(f"🎬 [3. 高速ダイレクト動画合成+転送] ({time.time() - t0:.2f}秒)")
            return
        print(f"ℹ️ ダイレクトAPI応答異常 (HTTP {res.status_code})、フォールバックします")
    except Exception as dir_err:
        print(f"ℹ️ ダイレクトAPI待機/フォールバック: {dir_err}")

    # 【フォールバック】従来の Gradio Client 経由
    print("🔄 Gradio Client へフォールバックして動画生成中...")
    try:
        client = get_gradio_client()
        result_video_path = client.predict(
            face_img_path=handle_file(FACE_IMG_PATH),
            audio_path=handle_file(audio_path),
            api_name="/process_pipeline"
        )
    except HTTPException:
        raise
    except Exception:
        gradio_client = None
        raise
    shutil.copy(result_video_path, out_path)
    print(f"🎬 [3. Gradioフォールバック動画合成] ({time.time() - t0:.2f}秒)")

# ====================================================
# 対話＆動画生成エンドポイント
# ====================================================
@app.post("/chat")
def chat_and_generate_video(req: ChatRequest):
    total_start = time.time()
    print("\n" + "=" * 50)
    print(f"👤 ユーザー発言: {req.message}")
    print("=" * 50)

    # 1. Gemini で返答文生成（万が一のAPI制限時もフォールバックで落とさない）
    t0 = time.time()
    emotion = "nod"
    try:
        response = get_chat(brain.GUEST_ID).send_message(req.message)
        raw_reply = response.text.strip()
        m = re.match(r"^\[(happy|nod|curious|normal|calm|sad)\]\s*(.*)", raw_reply)
        if m:
            emotion = m.group(1)
            reply_text = m.group(2).strip()
        else:
            reply_text = raw_reply
        print(f"🤖 [1. AI思考 ({emotion})] ({time.time() - t0:.2f}秒): {reply_text}")
    except Exception as e:
        print(f"⚠️ Gemini APIエラー検知: {e}")
        reply_text = "おはようございます！今日も一日楽しくお話ししましょうね。"
        emotion = "nod"
        print(f"🤖 [代替返答] ({time.time() - t0:.2f}秒): {reply_text}")

# 2. AivisSpeech で音声合成（話速1.15倍でテンポUP & フレーム数削減）
    t0 = time.time()
    try:
        wav_bytes = synthesize_speech(reply_text)
        with open(OUTPUT_AUDIO_PATH, "wb") as f:
            f.write(wav_bytes)
        print(f"🎉 [2. 音声合成] ({time.time() - t0:.2f}秒)")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"音声合成エラー: {e}")

    # 3. Colab GPU による動画生成
    try:
        print("🚀 Colab で口パク動画を合成中...")
        generate_video(OUTPUT_AUDIO_PATH, FINAL_VIDEO_PATH)
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"動画生成エラー: {e}")

    print("-" * 50)
    print(f"🏁 【全体の合計待ち時間】: {time.time() - total_start:.2f}秒")
    print("=" * 50 + "\n")

    encoded_reply = urllib.parse.quote(reply_text)
    return FileResponse(
        FINAL_VIDEO_PATH,
        media_type="video/mp4",
        filename="final_output.mp4",
        headers={
            "X-Reply-Text": encoded_reply,
            "X-Emotion": emotion,
            "Access-Control-Expose-Headers": "X-Reply-Text, X-Emotion"
        }
    )


# ====================================================
# ストリーミング対話エンドポイント（流れ作業で話し始めを早める）
#   Gemini の返答をストリームで受け、区切り（最初のリアクションは「、」、以降は文末）ごとに
#   音声合成 → 動画生成をパイプライン実行し、できた区間から NDJSON で順に返す。
#   音声合成と動画生成は別スレッドなので、区間1の動画生成中に区間2の音声合成が進む。
# ====================================================
FIRST_BOUNDARY = re.compile(r"[、。！？!?]")
SENTENCE_BOUNDARY = re.compile(r"[。！？!?]")
EMOTION_TAG = re.compile(r"^\s*\[(happy|nod|curious|normal|calm|sad)\]\s*")
tts_executor = ThreadPoolExecutor(max_workers=1)
video_executor = ThreadPoolExecutor(max_workers=1)

def iter_reply_segments(message, chat):
    """Gemini のストリームから (emotion, 区間テキスト) を区切りが確定した順に yield"""
    buf = ""
    emotion = None
    first = True
    try:
        for chunk in chat.send_message_stream(message):
            buf += chunk.text or ""
            if emotion is None:
                m = EMOTION_TAG.match(buf)
                if m:
                    emotion = normalize_emotion(m.group(1))
                    buf = buf[m.end():]
                elif len(buf) < 12 and buf.lstrip().startswith("["):
                    continue  # タグの途中まで届いた状態
                else:
                    emotion = "normal"
            while True:
                m = (FIRST_BOUNDARY if first else SENTENCE_BOUNDARY).search(buf)
                if not m:
                    break
                seg, buf = buf[:m.end()].strip(), buf[m.end():]
                if seg:
                    yield emotion, seg
                    first = False
    except Exception as e:
        print(f"⚠️ Gemini APIエラー検知: {e}")
        if first:
            yield "calm", "ごめんね、ちょっと考えがまとまらなかったよ。"
            return
    rest = EMOTION_TAG.sub("", buf).strip()
    if rest:
        yield emotion or "normal", rest

# ----------------------------------------------------
# 待機動画と口パク動画の「共通の時計」
#   ブラウザの待機動画は会話中も裏で再生し続けるので、その再生位置を時計とみなす。
#   各区間は「再生が始まる見込みの時刻」に待機動画が表示しているはずのコマから合成すれば、
#   待機⇄会話の切り替えや区間のつなぎ目で頭の位置が飛ばない。
# ----------------------------------------------------
IDLE_TOTAL_FRAMES = 750   # Colab のループ動画のコマ数（/api/sync_idle で更新）
IDLE_FPS = 25.0
render_sec_ema = 1.4      # 動画生成+転送の所要秒数の移動平均（再生開始時刻の見積もりに使う）
SEG_SILENCE = 0.05        # 区間の前後につける無音（秒）。標準は約0.1〜0.17秒
EMOTION_RAMP_FRAMES = 20  # 返事の最初の区間で、通常の顔から感情の顔へ移すコマ数（0.8秒）。急に変わると不気味に見える

def ramp_for(index, emotion):
    return EMOTION_RAMP_FRAMES if index == 0 and emotion != "normal" else 0

class ChatStreamRequest(BaseModel):
    message: str
    idle_time: float = 0.0  # 送信時点の待機動画の再生位置（秒）
    # 少しずつ伸びる待機ループの途中（画面がキャンバスで再生しているとき）: 画面が持っているコマ数と再生のしかた。
    # idle_mode = "pp"（行って戻る）/ "loop"（前に進むループ）/ ""（今まで通りの待機動画）。2026-12-14
    idle_n: int = 0
    idle_mode: str = ""
    speaker_id: str = "guest"  # 話している家族（brain/people.json の id）
    # chat = いつもの会話、greet = 開いたときにアバターからあいさつ、say = 決まった文（インタビューの質問）をそのまま読む。
    # greet と say は会話の記録に残さない（2026-12-13 企画書: 開くと話しかける・インタビューはアバターが声で質問する）
    mode: str = "chat"
    turn_key: str = ""  # この返事の名札（画面が付ける）。さえぎられたら /api/turn_cut がこの名札で知らせる
    look_id: str = ""  # アバターの目で見た結果（/api/look）。あいさつ・人が替わった・初めての人 のときだけ画面が付ける

# ====================================================
# さえぎり（2026-12-15）: 声で話すの途中で本人が話し始めたら、画面がアバターを止め、実際に話したところまでを知らせる。
# サーバーは続きを作るのをやめ、会話の記録の返事を話した分だけにする（Live が次に聞く会話の流れも同じになる）
# ====================================================
TURNS = {}  # turn_key -> {"cut": None か 話した文字, "logged": None か (person_id, 発言, 感情), "conds": [], "t": 時刻}
TURNS_LOCK = threading.Lock()

def turn_open(key):
    if not key:
        return None
    now = time.time()
    with TURNS_LOCK:
        for k in [k for k, v in TURNS.items() if now - v["t"] > 600]:
            TURNS.pop(k, None)
        turn = TURNS[key] = {"cut": None, "logged": None, "conds": [], "t": now}
    return turn

def turn_is_cut(turn):
    return bool(turn) and turn["cut"] is not None

def log_reply(turn, person_id, user_text, emotion, full_text):
    """会話の記録に残す。さえぎられていたら話したところまで。あとから さえぎり が届いたら turn_cut が書き換える"""
    with TURNS_LOCK:
        text = turn["cut"] + "…" if turn_is_cut(turn) else full_text
        if turn is not None:
            turn["logged"] = (person_id, user_text, emotion)
    brain.log_turn(person_id, user_text, f"[{emotion or 'normal'}] {text}")

class TurnCutRequest(BaseModel):
    turn_key: str
    heard: str = ""  # 実際に話したところまでの文字

@app.post("/api/turn_cut")
def turn_cut(req: TurnCutRequest):
    with TURNS_LOCK:
        turn = TURNS.get(req.turn_key)
        if not turn or turn["cut"] is not None:
            return {"ok": False}
        turn["cut"] = req.heard
        logged, conds = turn["logged"], list(turn["conds"])
    for cond in conds:  # 次の区間を待っているところを起こす
        with cond:
            cond.notify_all()
    if logged:  # 返事を全部送り終えてから（画面ではまだ話している途中で）さえぎられた
        person_id, user_text, emotion = logged
        brain.replace_last_reply(person_id, user_text, f"[{emotion or 'normal'}] {req.heard}…")
        _chat_sessions.pop(person_id, None)
    print(f"✋ さえぎられた（話したのは {len(req.heard)} 文字）: {req.heard}")
    return {"ok": True}

def clock_frame(clock, play_at):
    """再生を始める見込みの時刻に、画面の待機がいる位置（コマ）。
    キャンバスで再生しているとき（idle_mode あり）は伸び続ける数のまま渡し、Colab が画面と同じ数え方でコマに直す"""
    p = round((clock["idle_time"] + (play_at - clock["t_send"])) * IDLE_FPS)
    return p if clock.get("idle_mode") else p % IDLE_TOTAL_FRAMES

def idle_view(clock):
    return {"idle_n": str(int(clock.get("idle_n") or 0)), "idle_mode": clock.get("idle_mode") or ""}

def wav_duration(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()

WAIT_NOTE = "あなたはいま目が覚めたばかりで、ちゃんと話せるようになるまで1〜2分かかります。"


def wait_stream(req, person_id):
    """GPU の準備ができる前に話しかけられたとき: アバター本人の口調で、少し待ってと言う（説明の窓は出さない）。
    口は動かせないので、待機動画に声を重ねる。この1回は会話の記録に残さない（2026-12-17）"""
    if req.mode == "greet":
        ask = f"（相手がいま会いに来てくれました。{WAIT_NOTE}短くあいさつして、少しだけ待っていてほしいと伝えてください。この括弧の中の文には触れないでください）"
    else:
        ask = (f"（相手が「{req.message}」と話しかけてくれました。{WAIT_NOTE}少しだけ待っていてほしいと、ひとことで やさしく伝えてください。"
               "この括弧の中の文には触れないでください）")
    try:
        segs = list(iter_reply_segments(ask, one_off_chat(person_id)))
    except Exception as e:
        print(f"⚠️ 待っての返事を作れませんでした: {e}")
        segs = [("calm", "ちょっと待っててね。")]
    print(f"⏳ GPU の準備中なので待ってと言う: {''.join(t for _, t in segs)}")
    emotion = normalize_emotion(segs[0][0]) if segs else "calm"
    t = req.idle_time
    for i, (_, seg) in enumerate(segs):
        try:
            wav = synthesize_speech(seg, 30, SEG_SILENCE, SEG_SILENCE, EMOTION_STYLE_IDS[emotion], current_style_strength)
            mp4 = idle_with_voice(wav, t)
            t += wav_duration(wav)
        except Exception as e:
            traceback.print_exc()
            yield json.dumps({"type": "error", "detail": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n"
            return
        yield json.dumps({"type": "segment", "index": i, "emotion": emotion, "text": seg,
                          "video": base64.b64encode(mp4).decode("ascii")}) + "\n"
    yield json.dumps({"type": "done"}) + "\n"


def idle_with_voice(wav_bytes, start_sec):
    """待機動画の start_sec からに声を重ねた mp4（口は動かない）"""
    idle = os.path.join(AV_STATIC, "avatar_idle.mp4")
    wav_path = os.path.join(DATA_DIR, "wait.wav")
    out = os.path.join(DATA_DIR, "wait.mp4")
    with open(wav_path, "wb") as f:
        f.write(wav_bytes)
    dur = IDLE_TOTAL_FRAMES / IDLE_FPS if IDLE_TOTAL_FRAMES else 0
    ss = (start_sec % dur) if dur else 0
    subprocess.run([FFMPEG or "ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "-1", "-ss", f"{ss:.2f}", "-i", idle,
                    "-i", wav_path, "-map", "0:v", "-map", "1:a", "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", out], check=True, timeout=60)
    with open(out, "rb") as f:
        return f.read()


def render_segment(index, wav_future, clock, emotion="normal"):
    """音声合成の完了を待ち、再生開始見込み時刻のコマから動画を生成して mp4 のバイト列を返す"""
    global render_sec_ema
    wav_bytes = wav_future.result()
    wav_path = os.path.join(DATA_DIR, f"seg_{index}.wav")
    mp4_path = os.path.join(DATA_DIR, f"seg_{index}.mp4")
    with open(wav_path, "wb") as f:
        f.write(wav_bytes)

    # 再生開始見込み = max(動画が届く見込み, 前の区間が終わる時刻)
    now = time.time()
    play_at = max(now + render_sec_ema, clock["prev_end"])
    clock["prev_end"] = play_at + wav_duration(wav_bytes)
    start_frame = clock_frame(clock, play_at)

    generate_video(wav_path, mp4_path, start_frame, emotion, ramp_for(index, emotion), view=idle_view(clock))
    render_sec_ema = 0.7 * render_sec_ema + 0.3 * (time.time() - now)
    with open(mp4_path, "rb") as f:
        return f.read()

# ----------------------------------------------------
# Colab GPU 音声合成（使えるときはテキストだけ送り、音声合成＋口パクを Colab で一括実行）
# ----------------------------------------------------
colab_tts_ready = False
colab_turn_support = False  # Colab 側が区間の並行依頼（turn_id）に対応しているか
colab_vc_ready = False      # Colab 側の声変換（Live → 学習した声）が使えるか
# 口パクが使えるか: GPU のアプリが立ち上がり、手元と同じ顔を持っている。声の仕組み（GPU の AivisSpeech）の準備は
# 立ち上がってから約2分半かかるので、それを待たずに 声は手元で作って 話し始める（2026-12-17）
colab_lips_ready = False
colab_vc_model_id = None    # Colab がいま使っている声の名札（モデルを切り替えた直後は前のモデルの声）
remote_sec_ema = 1.0      # テキスト→動画（Colab 一括）の所要秒数の移動平均

def poll_colab_tts():
    """Colab 側の GPU 音声合成の準備状況を定期確認（未準備・失敗時はローカルの CPU 合成を使う）"""
    global colab_tts_ready, colab_turn_support, colab_vc_ready, colab_vc_model_id, colab_lips_ready
    last_detail, last_vc = None, None
    uploaded_to = None  # 学習した声のモデルを送った Colab の URL（起動し直したら送り直す）
    preloaded_to = None  # 一覧のモデルの声を先に送り始めた Colab の URL
    import colab_launch
    while True:
        vc = {}
        try:  # 借りている GPU の様子（アプリを起動し直したときも「使っている」知らせを続ける。
            # 画面を開いていないと知らせが止まり、Colab に GPU を返されていた。2026-12-14）
            colab_launch.status()
        except Exception:
            pass
        try:
            url = fetch_latest_colab_url()
            # GPU を借り直したときは、借りる前に届いた URL（返した GPU。消えきるまで少し動いている）を信じない。
            # 問い合わせもしない（消えた URL に聞くと時間切れまで最大5秒待ち、新しい URL に気づくのが遅れた。2026-12-17）
            if gpu_url_stale():
                raise RuntimeError("前の GPU の URL")
            res = GPU_HTTP.get(f"{url}/api/tts_status", headers=TUNNEL_HEADERS, timeout=5)
            data = res.json() if res.ok else {}
            ready = bool(data.get("ready"))
            colab_turn_support = bool(data.get("turn_support"))
            detail = data.get("detail", f"HTTP {res.status_code}")
            vc = data.get("vc") or {}
            if res.ok:  # Colab の顔が手元の写しと違えば送り直す（起動し直した Colab には顔がない）。声の準備は待たない
                avatar_pack.check_colab(url, data.get("avatar"))
            av, have = data.get("avatar") or {}, avatar_pack.copy_info() or {}
            lips = (res.ok and bool(av.get("frames")) and (not have or av.get("id") == have.get("id"))
                    and data.get("lips_warm", True))  # 慣らしが済むまで待つ（古い Colab には lips_warm がない）
        except Exception as e:
            ready, detail, url, lips = False, f"接続不可: {type(e).__name__}", None, False
        if lips != colab_lips_ready:
            print(f"👄 口パク: {'使えます' if lips else '使えません'} ({time.strftime('%H:%M:%S')})", flush=True)
        colab_lips_ready = lips
        if lips and url and _numba["url"] != url:
            _numba["url"] = url
            threading.Thread(target=fetch_numba_cache, args=(url,), daemon=True).start()
        if ready != colab_tts_ready or detail != last_detail:
            print(f"🗣️ Colab GPU 音声合成: {'使用中' if ready else '未使用'} ({detail}) {time.strftime('%H:%M:%S')}")
        colab_tts_ready, last_detail = ready, detail
        colab_vc_ready = bool(vc.get("ready"))
        colab_vc_model_id = vc.get("model_id")
        if VOICE_ENGINE == "live_vc":
            if vc.get("detail") != last_vc:
                print(f"🎙️ Colab 声変換 (Live → 学習した声): {'使用中' if colab_vc_ready else '未使用'} ({vc.get('detail', 'なし')})")
                last_vc = vc.get("detail")
            waiting = not colab_vc_ready and "モデル待ち" in (vc.get("detail") or "")
            # Colab が Drive から前の版のモデルを戻して使っているときも、手元のモデルと違えば送り直す
            # モデルを切り替えて送っている途中は、切り替えの方が声を入れ替えるので見回りからは送らない（2026-12-15、二重に入れ替えて失敗した）
            other = colab_vc_ready and vc.get("model_id") != local_vc_id() and not models.state.get("sending")
            if url and (waiting or other) and uploaded_to != url:
                threading.Thread(target=upload_vc_model, args=(url,), daemon=True).start()
                uploaded_to = url
            if url and colab_vc_ready and preloaded_to != url:  # 今の声が使えるようになってから、ほかのモデルの声を先に送る
                preloaded_to = url
                start_preload(url, delay=60)
        # GPU の準備を待っている間は3秒おき（15秒おきだと、立ち上がってから気づくまでに最大15秒×2 かかっていた。2026-12-17）
        waiting = colab_launch.state.get("state") in ("starting", "started") and not colab_lips_ready
        time.sleep(2 if waiting else 15)

_numba = {"url": None}

def fetch_numba_cache(url):
    """GPU で librosa などが組み立てた結果を持ち帰っておく（次に借りたとき部品と一緒に送る。colab_launch）。
    1週間たったら取り直す（Colab の中身が替わったとき用。替わっていても numba が組み立て直すだけ）"""
    import colab_launch as _cl
    path = _cl.numba_cache_path()
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 7 * 86400:
        return
    try:
        r = requests.get(f"{url}/api/numba_cache", headers=TUNNEL_HEADERS, timeout=120)
        if not r.ok or len(r.content) < 100:
            return
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(r.content)
        os.replace(tmp, path)
        print(f"💾 GPU の組み立て済みの結果を持ち帰りました（{r.headers.get('X-Count')} 個、{len(r.content) // 1024}KB）", flush=True)
    except Exception as e:
        print(f"ℹ️ GPU の組み立て済みの結果を持ち帰れませんでした: {e}", flush=True)


def upload_vc_model(url):
    """学習した声のモデルと見本を Colab に送る（本人の声なので GitHub には置かず、ここから直接送る）"""
    if prep.trial_active():  # 準備のページで学習した声を試している間は、前の声で上書きしない
        print("ℹ️ 準備のページで声を学習・試し中なので、前の声は送りません")
        return
    try:  # Colab で学習した声（voice_tools/video_to_voice.py）はモデルが Colab と Drive にだけある。手元の古いモデルで上書きしない
        if json.load(open(VC_SETTINGS_PATH, encoding="utf-8")).get("model_on_colab"):
            print("ℹ️ 学習した声は Colab（Drive）にあります。Colab が別の声を使っているときは video_to_voice.py で学習し直してください")
            return
    except Exception:
        pass
    if not (os.path.exists(VC_MODEL_PATH) and os.path.exists(VC_REF_PATH)):
        print(f"⚠️ 学習した声のモデルが見つかりません: {VC_MODEL_PATH}")
        return
    # GPU の置き場にもう同じ声があれば、送り直さずに入れ替えてもらう（338MB を送ると約2分。2026-12-15）
    vid = local_vc_id()
    if vid:
        try:
            r = requests.post(f"{url}/api/vc/use", data={"id": vid}, headers=TUNNEL_HEADERS, timeout=60)
            if r.ok:
                print(f"🎙️ GPU の置き場の声に入れ替えてもらいました（送り直さない）: {vid}")
                return True
            if r.status_code != 404:  # 404 = 置き場にない（送る）。それ以外は送っても同じなので送らない
                print(f"⚠️ GPU の置き場の声に入れ替えられませんでした: {r.status_code} {r.text[:100]}")
                return False
        except Exception as e:
            print(f"ℹ️ GPU の置き場を使えませんでした（送ります）: {e}")
    try:
        t = time.time()
        with open(VC_MODEL_PATH, "rb") as m, open(VC_REF_PATH, "rb") as r:
            files = {"model": ("model.pth", m), "ref": ("ref.wav", r)}
            if os.path.exists(VC_SETTINGS_PATH):
                files["settings"] = ("settings.json", open(VC_SETTINGS_PATH, "rb").read(), "application/json")
            res = requests.post(f"{url}/api/vc/upload", files=files, headers=TUNNEL_HEADERS, timeout=600)
        res.raise_for_status()
        global colab_vc_model_id
        colab_vc_model_id = local_vc_id()  # 送り終えたらすぐ使う（見回りの15秒を待たない）
        print(f"📤 学習した声のモデルを Colab に送りました（{time.time() - t:.0f}秒）")
        return True
    except Exception as e:
        print(f"⚠️ 学習した声のモデルの送信に失敗: {e}")
        return False


_preload_lock = threading.Lock()

def start_preload(url=None, delay=0):
    def work():
        time.sleep(delay)
        with _preload_lock:  # 1つずつ（大きなファイルを同時に送らない）
            preload_voices(url or fetch_latest_colab_url())
    if url or colab_vc_ready:
        threading.Thread(target=work, daemon=True).start()


def preload_voices(url):
    """GPU とつながったら、一覧のモデルの声のうち GPU の置き場にないものを裏で1つずつ送っておく（今の声は替えない）。
    置き場のない古い Colab（GitHub から新しいコードを取る前）には送らない（今の声を替えてしまうため）"""
    try:
        r = requests.get(f"{url}/api/vc/stored", headers=TUNNEL_HEADERS, timeout=30)
        if not r.ok:
            return
        have = set(r.json().get("ids") or [])
        for m in models.list_models():
            vdir = os.path.join(models.CFG["root"], m["id"], "voice")
            try:
                vid = json.load(open(os.path.join(vdir, "settings.json"), encoding="utf-8")).get("id")
            except Exception:
                continue
            if not vid or vid in have or not os.path.exists(os.path.join(vdir, "model.pth")):
                continue
            if fetch_latest_colab_url() != url:
                return  # GPU が替わった
            t = time.time()
            with open(os.path.join(vdir, "model.pth"), "rb") as mf, open(os.path.join(vdir, "ref.wav"), "rb") as rf:
                files = {"model": ("model.pth", mf), "ref": ("ref.wav", rf),
                         "settings": ("settings.json", open(os.path.join(vdir, "settings.json"), "rb").read(), "application/json")}
                res = requests.post(f"{url}/api/vc/upload", files=files, data={"store_only": "1"}, headers=TUNNEL_HEADERS, timeout=900)
            res.raise_for_status()
            have.add(vid)
            print(f"📦 {m['name']} の声を GPU の置き場に先に送りました（{time.time() - t:.0f}秒）")
    except Exception as e:
        print(f"ℹ️ 声を先に送るのをやめました: {e}")

threading.Thread(target=poll_colab_tts, daemon=True).start()

# ====================================================
# 準備のページ（/static/prep.html）: 動画 → 本人を選ぶ → データの確かめ → 声の学習 → 試しの声 → 使う／戻す
# ====================================================
prep.init(get_url=fetch_latest_colab_url, headers=TUNNEL_HEADERS, upload_model=upload_vc_model,
          vc_dir=os.path.dirname(VC_MODEL_PATH), topic=NTFY_TOPIC,
          tts=lambda text: synthesize_speech(text, wait_sec=60),
          colab_status=lambda: {"connected": colab_tts_ready and not gpu_url_stale(), "lips": gpu_can_talk(), "vc_ready": colab_vc_ready},
          current_model=models.current_id)
app.include_router(prep.router)

GPU_IDLE_MIN = float(os.environ.get("GPU_IDLE_MIN", "30"))

def gpu_idle_watch():
    """しばらく誰も操作しなければ GPU を返す（スマホで開けば画面が借り直す。2026-12-16）。
    声の学習・試しの間と、顔の動きと表情を描いている間は返さない"""
    import colab_launch
    while True:
        time.sleep(60)
        try:
            st = colab_launch.state
            if not st.get("runtime") or st.get("state") == "starting":
                continue
            idle = time.time() - LAST_ACT[0]
            if idle < GPU_IDLE_MIN * 60 or prep.trial_active():
                continue
            look, _, h = _look_stage()
            if 30 <= look < 70 and h:  # 描いている途中
                continue
            print(f"💤 {idle / 60:.0f}分 操作がないので GPU を返します", flush=True)
            colab_launch.stop()
        except Exception as e:
            print(f"ℹ️ GPU を返す見張りで失敗: {e}", flush=True)

threading.Thread(target=gpu_idle_watch, daemon=True).start()

# アバターの書き出し・読み込み（/static/avatar.html）: 別の PC で同じアバターを動かすため
def set_idle(frames, fps):
    global IDLE_TOTAL_FRAMES, IDLE_FPS
    IDLE_TOTAL_FRAMES, IDLE_FPS = int(frames), float(fps)

avatar_pack.init(get_url=fetch_latest_colab_url, headers=TUNNEL_HEADERS, vc_dir=os.path.dirname(VC_MODEL_PATH),
                 upload_model=upload_vc_model, static_dir=AV_STATIC, face_path=FACE_IMG_PATH,
                 brain_dir=brain.BRAIN_DIR, set_idle=set_idle, on_brain_changed=brain._bump,
                 sync_idle=lambda: sync_idle_video())  # 下で定義
app.include_router(avatar_pack.router)

# 顔がまだ1つもない（はじめて使う）ときは、マネキンから始める（Colab には見回りが送る）
if not os.path.exists(FACE_IMG_PATH) and not os.path.isdir(avatar_pack.COPY_DIR):
    _mq = os.path.join(paths.SHARED, "mannequin")
    if os.path.isdir(os.path.join(_mq, "pack")):
        shutil.copytree(os.path.join(_mq, "pack"), avatar_pack.COPY_DIR)
        shutil.copy(os.path.join(_mq, "mannequin.jpg"), FACE_IMG_PATH)
        for _e in ("", "_happy", "_calm", "_sad"):  # 待機動画も（GPU につながる前から動く。つながると見回りが受け取り直す）
            _src = os.path.join(_mq, "pack", f"base_avatar_loop{_e}.mp4")
            if os.path.exists(_src) and not os.path.exists(os.path.join(AV_STATIC, f"avatar_idle{_e}.mp4")):
                # 元の動画はブラウザで再生できない形（mpeg4）なので h264 に直す
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", _src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                "-crf", "23", "-an", os.path.join(AV_STATIC, f"avatar_idle{_e}.mp4")], timeout=120)
        print("🧑‍🎨 顔がまだないので、マネキンから始めます")

remote_executor = ThreadPoolExecutor(max_workers=4)  # 区間を並行して Colab に依頼する

def render_segment_remote(index, text, clock, emotion="normal"):
    """Colab でテキスト→音声→口パク動画を一括生成（区間は並行依頼、コマ位置の連結は Colab 側が区間順に行う）。
    失敗時はローカル CPU 合成にフォールバック"""
    global remote_sec_ema
    now = time.time()
    # 開始コマは区間0のみ使われる（以降は Colab 側で前区間の終了コマから連結）
    play_at = now + remote_sec_ema
    start_frame = clock_frame(clock, play_at)
    try:
        res = GPU_HTTP.post(
            f"{fetch_latest_colab_url()}/api/generate_from_text",
            data={"text": text, "speaker": str(EMOTION_STYLE_IDS[emotion]), "emotion": emotion, "speed": "1.22",
                  "intonation": str(current_style_strength),
                  "pre_silence": str(SEG_SILENCE), "post_silence": str(SEG_SILENCE),
                  "start_frame": str(start_frame), "turn_id": clock["turn_id"], "seg_index": str(index),
                  "ramp_in": str(ramp_for(index, emotion)), **idle_view(clock)},
            headers=TUNNEL_HEADERS,
            timeout=20
        )
        res.raise_for_status()
        elapsed = time.time() - now
        if index == 0:
            remote_sec_ema = 0.7 * remote_sec_ema + 0.3 * elapsed
        print(f"🎬 [区間{index + 1} Colab一括生成] ({elapsed:.2f}秒, うち合成待ち含む {res.headers.get('X-TTS-Sec', '?')}秒)")
        return res.content
    except Exception as e:
        print(f"ℹ️ Colab GPU 合成に失敗、ローカル合成へ切り替え: {e}")
        wav_future = tts_executor.submit(synthesize_speech, text, 30, SEG_SILENCE, SEG_SILENCE, EMOTION_STYLE_IDS[emotion],
                                         current_style_strength)
        return render_segment(index, wav_future, clock, emotion)

FFMPEG = shutil.which("ffmpeg")

def mp4_audio_b64(mp4_bytes):
    """mp4 の声を wav にして base64 で返す（ffmpeg がなければ None → ブラウザが動画から声を取り出す）"""
    if not FFMPEG:
        return None
    try:
        sr = 22050
        r = subprocess.run([FFMPEG, "-loglevel", "error", "-i", "pipe:0", "-map", "0:a", "-ac", "1", "-ar", str(sr),
                            "-f", "s16le", "pipe:1"], input=mp4_bytes, capture_output=True, timeout=10)
        if r.returncode != 0 or not r.stdout:
            return None
        buf = io.BytesIO()  # パイプに書く wav は長さの欄が正しくないので、ここで wav にする
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(r.stdout)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None

def vc_audio_to_wav_b64(data):
    """GPU から届いた声（Ogg Vorbis）を画面に渡す wav（base64）に。動画に声が入っていないので、失敗したら区間ごと作り直す"""
    import soundfile as sf
    a, sr = sf.read(io.BytesIO(data), dtype="int16")
    buf = io.BytesIO()
    sf.write(buf, a, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")

def render_segment_vc(index, seg, text, clock, emotion="normal"):
    """Live の声のかたまり → Colab で学習した声に変換 → 口パク動画。失敗したら、そのかたまりの文字起こしを今までの方式で"""
    global remote_sec_ema
    now = time.time()
    play_at = now + remote_sec_ema
    start_frame = clock_frame(clock, play_at)
    tm = seg.setdefault("timing", {})  # 時間の内訳（質問が届いてからの秒）。最初の動画までの時間を調べるため
    tm["post"] = round(now - clock["t_send"], 3)
    tm["wav_bytes"] = len(seg["wav"])
    try:
        res = GPU_HTTP.post(
            f"{fetch_latest_colab_url()}/api/generate_from_audio_vc",
            files={"audio": (f"seg_{index}.wav", seg["wav"], "audio/wav")},
            data={"start_frame": str(start_frame), "turn_id": clock["turn_id"], "seg_index": str(index),
                  "ctx_sec": f"{seg['ctx_sec']:.4f}", "la_sec": f"{seg['la_sec']:.4f}",
                  "emotion": emotion, "ramp_in": str(ramp_for(index, emotion)), "split_audio": "1", **idle_view(clock)},
            headers=TUNNEL_HEADERS, timeout=20)
        res.raise_for_status()
        elapsed = time.time() - now
        if index == 0:
            remote_sec_ema = 0.7 * remote_sec_ema + 0.3 * elapsed
        print(f"🎬 [区間{index + 1} 声変換→口パク] ({elapsed:.2f}秒, 変換 {res.headers.get('X-VC-Sec', '?')}秒, "
              f"声 {res.headers.get('X-Audio-Duration', '?')}秒)")
        # 声は動画と別にブラウザへ送る。ブラウザが声をすき間なく続けて流し、動画は口の動きだけに使う。
        # 声を Colab から別に受け取るとトンネル（遅い）を通るデータが増えて最初の動画が約2秒遅れたので、
        # 動画の中の声をこの PC で取り出す（コマ数＝声の長さにしてあるので、声は欠けずに入っている）
        tm["resp"] = round(time.time() - clock["t_send"], 3)
        try:
            tm["colab"] = json.loads(res.headers.get("X-Timing", "{}"))
        except Exception:
            pass
        vlen = res.headers.get("X-Video-Len")
        if vlen is not None:  # 声のない動画＋変換した声（Ogg Vorbis）。動画と声を合わせる・取り出すの両方を省く（2026-12-17）
            mp4, audio_b64 = res.content[:int(vlen)], vc_audio_to_wav_b64(res.content[int(vlen):])
        else:  # 前の GPU（動画に声が入っている）
            mp4, audio_b64 = res.content, mp4_audio_b64(res.content)
        tm["audio_out"] = round(time.time() - clock["t_send"], 3)
        return mp4, audio_b64
    except Exception as e:
        print(f"ℹ️ 声変換に失敗、今までの方式で合成: {e}")
        if text.strip():
            return render_segment_remote(index, text, clock, emotion), None
        raise

def live_vc_stream(req, person_id, t_send, turn=None):
    """Gemini 4 Live の返事を、かたまりごとに 声変換→口パク して NDJSON で返す（chat_stream の live_vc 版）。
    turn（さえぎりの名札）がさえぎられたら、新しいかたまりを GPU に頼むのをやめ、まだ始まっていない仕事は取り消す"""
    total_start = time.time()
    clock = {"t_send": t_send, "idle_time": req.idle_time, "idle_n": req.idle_n, "idle_mode": req.idle_mode, "prev_end": 0.0, "turn_id": secrets.token_hex(6)}
    # あいさつは会えたうれしさの顔で（依頼の文から判定すると normal になった）
    emotion_future = emotion_executor.submit(lambda: "happy") if req.mode == "greet" else \
        emotion_executor.submit(classify_emotion, req.message)
    sysinst = live_system_instruction(person_id)
    look, image, note = look_for_turn(req)
    message = greet_message(person_id, look) if req.mode == "greet" else note + req.message
    state = {"emotion": None, "jobs": [], "reply_text": "", "info": {}, "error": None, "done": False}
    cond = threading.Condition()
    if turn is not None:
        with TURNS_LOCK:
            turn["conds"].append(cond)

    def produce():
        """Live の声を受け取り、かたまりができるたびに 声変換→口パク を依頼する（送る側とは別スレッド）"""
        try:
            history = [(r, EMOTION_TAG.sub("", t)) for r, t in brain.recent_history(person_id)]  # 感情タグは読ませない
            for kind, a, b in live.reply(sysinst, history, message, image):
                if turn_is_cut(turn):
                    with cond:
                        for job in state["jobs"]:
                            job[2].cancel()  # まだ GPU に渡していない仕事は取り消す
                    break
                if kind == "error":
                    raise RuntimeError(a)
                if kind == "done":
                    state["reply_text"], state["info"] = a, b or {}
                    break
                a["timing"] = {"seg_ready": round(time.time() - t_send, 3)}
                if state["emotion"] is None:  # 最初のかたまりまでに感情の判定が終わっていなければ normal
                    try:
                        state["emotion"] = emotion_future.result(timeout=max(0.0, 1.2 - (time.time() - total_start)))
                    except Exception:
                        state["emotion"] = "normal"
                a["timing"]["emo_done"] = round(time.time() - t_send, 3)
                emo = state["emotion"]
                i = len(state["jobs"])
                print(f"🤖 [区間{i + 1} ({emo})] ({time.time() - total_start:.2f}秒) Live の声 {a['dur']:.1f}秒: {b}")
                fut = remote_executor.submit(render_segment_vc, i, a, b, clock, emo)
                with cond:
                    state["jobs"].append((emo, b, fut, a["dur"], a["timing"]))
                    cond.notify_all()
        except Exception as e:
            state["error"] = e
        finally:
            with cond:
                state["done"] = True
                cond.notify_all()

    threading.Thread(target=produce, daemon=True).start()
    sent = 0
    try:
        # できた区間から順に送る（次のかたまりが区切られるのを待たない）
        while True:
            with cond:
                cond.wait_for(lambda: sent < len(state["jobs"]) or state["done"] or turn_is_cut(turn))
                if sent >= len(state["jobs"]) or turn_is_cut(turn):
                    break
                job = state["jobs"][sent]
            yield sent, job
            sent += 1
        if turn_is_cut(turn):
            with cond:
                for job in state["jobs"]:
                    job[2].cancel()  # まだ GPU に渡していない仕事は取り消す
        elif state["error"]:
            raise state["error"]
    finally:
        emotion, reply_text, info = state["emotion"], state["reply_text"], state["info"]
        if info:
            print(f"📡 Live: 接続 {info.get('connect_sec')}秒（予備の接続 {'使用' if info.get('spare_used') else 'なし'}）, "
                  f"最初の声 {info.get('first_audio_sec')}秒")
        if (reply_text or turn_is_cut(turn)) and req.mode == "chat":
            log_reply(turn, person_id, req.message, emotion, reply_text)
            threading.Thread(target=brain.maybe_update_memory, args=(gemini_client, GEMINI_MODEL, person_id),
                             daemon=True).start()

def say_vc_stream(req, t_send):
    """決まった文（インタビューの質問）を、文字どおりに 手元の音声合成 → 学習した声に変換 → 口パク。
    Live に「そのまま読んで」と頼むと 5回中2回は前置きを付けたり黙ったりした（2026-12-13）ので、Live を通さない"""
    clock = {"t_send": t_send, "idle_time": req.idle_time, "idle_n": req.idle_n, "idle_mode": req.idle_mode, "prev_end": 0.0, "turn_id": secrets.token_hex(6)}

    def make(i, text):
        wav = synthesize_speech(text, 30, SEG_SILENCE, SEG_SILENCE)
        with wave.open(io.BytesIO(wav)) as w:  # 口パクの1コマ（40ms）の倍数の長さにそろえる（声と動画の長さを合わせる）
            sr, pcm = w.getframerate(), w.readframes(w.getnframes())
        frame = sr // 25 * 2
        pcm += b"\0" * ((-len(pcm)) % frame)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm)
        seg = {"wav": buf.getvalue(), "ctx_sec": 0.0, "la_sec": 0.0}
        return render_segment_vc(i, seg, text, clock, "calm"), len(pcm) / 2 / sr

    futs = [(text, remote_executor.submit(make, i, text)) for i, (_, text) in enumerate(say_segments(req.message))]
    try:
        for i, (text, fut) in enumerate(futs):
            (mp4, audio_b64), dur = fut.result()
            ev = {"type": "segment", "index": i, "emotion": "calm", "text": text, "duration": dur,
                  "video": base64.b64encode(mp4).decode("ascii")}
            if audio_b64:
                ev["audio"] = audio_b64
            yield json.dumps(ev) + "\n"
        yield json.dumps({"type": "done"}) + "\n"
    except Exception as e:
        traceback.print_exc()
        yield json.dumps({"type": "error", "detail": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n"
    print(f"🗣 [読み上げ] {req.message}（{time.time() - t_send:.2f}秒）")

@app.post("/chat_stream")
def chat_stream(req: ChatStreamRequest):
    t_send = time.time()
    # 学習した声は手元にモデルがあるときだけ使う（学習画面で 新しく作る を選ぶと声のモデルを外す。GPU にはまだ前の声が残っている）
    # モデルを切り替えた直後で GPU にまだ前のモデルの声があるときも使わない（ほかの人の声で話さないように。2026-12-15）
    use_vc = VOICE_ENGINE == "live_vc" and colab_vc_ready and os.path.exists(VC_MODEL_PATH) and colab_vc_model_id == local_vc_id()
    if req.mode == "say" and use_vc:
        return StreamingResponse(say_vc_stream(req, t_send), media_type="application/x-ndjson")

    if use_vc:
        apply_vc_settings()  # 声のモデルが替わっていれば、区切り方もそのモデルに合わせる
        def live_event_stream():
            total_start = time.time()
            print("\n" + "=" * 50)
            print(f"👤 ユーザー発言: {req.message}（Live → 学習した声）")
            print("=" * 50)
            person_id = req.speaker_id if req.speaker_id in brain.list_people() else brain.GUEST_ID
            turn = turn_open(req.turn_key)
            try:
                for i, (emotion, text, video_future, dur, timing) in live_vc_stream(req, person_id, t_send, turn):
                    if turn_is_cut(turn):
                        break
                    try:
                        mp4, audio_b64 = video_future.result()
                    except BaseException:
                        if turn_is_cut(turn):  # さえぎられて取り消した仕事
                            break
                        raise
                    if turn_is_cut(turn):
                        break
                    timing["yield"] = round(time.time() - t_send, 3)
                    print(f"📤 [区間{i + 1} 送信] ({time.time() - total_start:.2f}秒)")
                    ev = {"type": "segment", "index": i, "emotion": emotion, "text": text, "duration": dur,
                          "video": base64.b64encode(mp4).decode("ascii")}
                    if audio_b64:
                        ev["audio"] = audio_b64  # 声は動画と別に、ブラウザですき間なく続けて流す
                    ev["timing"] = timing
                    yield json.dumps(ev) + "\n"
                if turn_is_cut(turn):
                    print("✋ さえぎられたので続きを送らない")
                else:
                    yield json.dumps({"type": "done"}) + "\n"
            except Exception as e:
                traceback.print_exc()
                yield json.dumps({"type": "error", "detail": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n"
            print(f"🏁 【全体の合計時間】: {time.time() - total_start:.2f}秒\n")
        return StreamingResponse(live_event_stream(), media_type="application/x-ndjson")

    def event_stream():
        total_start = time.time()
        print("\n" + "=" * 50)
        print(f"👤 ユーザー発言: {req.message}")
        print("=" * 50)

        clock = {"t_send": t_send, "idle_time": req.idle_time, "idle_n": req.idle_n, "idle_mode": req.idle_mode, "prev_end": 0.0,
                 "turn_id": secrets.token_hex(6)}
        jobs = []
        reply_emotion = None  # 1回の返事は1つの感情で統一（声と顔が途中で変わると分かりにくい）
        person_id = req.speaker_id if req.speaker_id in brain.list_people() else brain.GUEST_ID
        if req.mode != "say" and not gpu_can_talk():
            yield from wait_stream(req, person_id)
            print(f"🏁 【全体の合計時間】: {time.time() - total_start:.2f}秒\n")
            return
        turn = turn_open(req.turn_key)
        finished = False
        try:
            look, image, note = look_for_turn(req) if req.mode != "say" else (None, None, "")
            seen = [types.Part.from_bytes(data=image, mime_type="image/jpeg")] if image else []
            if req.mode == "say":
                segs = say_segments(req.message)
            elif req.mode == "greet":
                segs = iter_reply_segments([greet_message(person_id, look)] + seen, one_off_chat(person_id))
            else:
                segs = iter_reply_segments([note + req.message] + seen if (note or seen) else req.message, get_chat(person_id))
            for i, (emotion, seg) in enumerate(segs):
                reply_emotion = reply_emotion or normalize_emotion(emotion)
                emotion = reply_emotion
                print(f"🤖 [区間{i + 1} ({emotion})] ({time.time() - total_start:.2f}秒): {seg}")
                if colab_tts_ready:
                    # 並行依頼は Colab 側が対応している場合のみ（古い Colab では出力ファイルが衝突するため直列）
                    executor = remote_executor if colab_turn_support else video_executor
                    video_future = executor.submit(render_segment_remote, i, seg, clock, emotion)
                else:
                    wav_future = tts_executor.submit(synthesize_speech, seg, 30, SEG_SILENCE, SEG_SILENCE, EMOTION_STYLE_IDS[emotion],
                                                     current_style_strength)
                    video_future = video_executor.submit(render_segment, i, wav_future, clock, emotion)
                jobs.append((emotion, seg, video_future))

            for i, (emotion, seg, video_future) in enumerate(jobs):
                if turn_is_cut(turn):
                    for _, _, f in jobs:
                        f.cancel()  # まだ始まっていない仕事は取り消す
                    break
                mp4 = video_future.result()
                if turn_is_cut(turn):  # できるのを待っている間にさえぎられた
                    break
                print(f"📤 [区間{i + 1} 送信] ({time.time() - total_start:.2f}秒)")
                yield json.dumps({
                    "type": "segment",
                    "index": i,
                    "emotion": emotion,
                    "text": seg,
                    "video": base64.b64encode(mp4).decode("ascii"),
                }) + "\n"
            if not turn_is_cut(turn):
                yield json.dumps({"type": "done"}) + "\n"
            finished = True
        except Exception as e:
            traceback.print_exc()
            yield json.dumps({"type": "error", "detail": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n"
        finally:
            # 会話を保存し、数往復ごとに「相手について覚えていること」を更新（返事は待たせない）。
            # さえぎられたときは話したところまで（受け取りが切れて途中で終わったときも残す）
            reply_text = "".join(seg for _, seg, _ in jobs)
            if req.mode == "chat" and jobs and (finished or turn_is_cut(turn)):
                log_reply(turn, person_id, req.message, reply_emotion, reply_text)
                if turn_is_cut(turn):
                    _chat_sessions.pop(person_id, None)  # Gemini の会話にも全文が残っているので、記録から作り直させる
                threading.Thread(target=brain.maybe_update_memory, args=(gemini_client, GEMINI_MODEL, person_id),
                                 daemon=True).start()
        print(f"🏁 【全体の合計時間】: {time.time() - total_start:.2f}秒\n")

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


# ====================================================
# 待機動画を Colab の口パク合成元ループと同期（顔の見た目・コマ位置を一致させる）
# ====================================================
def sync_idle_video():
    # モデルの切り替えと同時に走らせない（受け取っている途中に切り替わると、前のモデルの顔の動画を書き込んでしまった。2026-12-15 試験）
    with models._lock:
        if models.state["face_pending"]:  # モデルを切り替えた直後で GPU はまだ前の顔（前の顔の待機動画で上書きしない）
            raise RuntimeError("切り替えた顔を GPU に送っている途中です")
        return _sync_idle_video()

def _sync_idle_video():
    global IDLE_TOTAL_FRAMES, IDLE_FPS
    res = requests.get(f"{fetch_latest_colab_url()}/api/idle_video", headers=TUNNEL_HEADERS, timeout=30)
    res.raise_for_status()
    if len(res.content) < 1000:
        raise RuntimeError("待機動画が空です")
    dest = os.path.join(AV_STATIC, "avatar_idle.mp4")
    backup = os.path.join(AV_STATIC, "avatar_idle_backup.mp4")
    if os.path.exists(dest) and not os.path.exists(backup):
        shutil.copy(dest, backup)  # 初回のみ、元の待機動画を退避
    with open(dest, "wb") as f:
        f.write(res.content)
    IDLE_TOTAL_FRAMES = int(res.headers.get("X-Total-Frames", IDLE_TOTAL_FRAMES))
    IDLE_FPS = float(res.headers.get("X-FPS", IDLE_FPS))

    # 感情ごとの待機動画（返事の後、感情の顔から通常の顔へゆっくり戻す演出用）
    emotions = []
    for emo in ("happy", "calm", "sad"):
        try:
            r = requests.get(f"{fetch_latest_colab_url()}/api/idle_video", params={"emotion": emo},
                             headers=TUNNEL_HEADERS, timeout=60)
            if r.ok and len(r.content) > 1000:
                with open(os.path.join(AV_STATIC, f"avatar_idle_{emo}.mp4"), "wb") as f:
                    f.write(r.content)
                emotions.append(emo)
        except Exception as e:
            print(f"ℹ️ 感情待機動画 {emo} の同期スキップ: {e}")
    print(f"🔄 待機動画を Colab と同期しました ({IDLE_TOTAL_FRAMES} コマ, {IDLE_FPS} fps, 感情: {emotions or 'なし'})")
    return emotions

@app.post("/api/sync_idle")
def api_sync_idle():
    try:
        emotions = sync_idle_video()
        t = time.time_ns()  # 毎回違う名前（同じ秒だとブラウザが前の動画を使い回す）
        return {"status": "success", "idle_video_url": f"/static/avatar_idle.mp4?t={t}",
                "emotion_video_urls": {e: f"/static/avatar_idle_{e}.mp4?t={t}" for e in emotions}}
    except Exception as e:
        print(f"⚠️ 待機動画の同期に失敗（既存の待機動画を使います）: {e}")
        return {"status": "skipped", "detail": str(e)}


# ====================================================
# アバター自動生成・切り替えエンドポイント
# ====================================================
def run_setup_job_on_colab(colab_url, face_path, t0, endpoint="/api/setup_avatar_start", max_sec=2700):
    """Colab に生成を開始させ、完了まで進み具合を確認する。
    戻り値: True=完了 / None=Colab が開始方式に未対応（古い Colab）。失敗時は例外"""
    with open(face_path, "rb") as f:
        res = requests.post(f"{colab_url}{endpoint}",
                            files={"image": ("face.jpg", f, "image/jpeg")},
                            headers=TUNNEL_HEADERS, timeout=30)
    if res.status_code == 404:
        return None
    if res.status_code == 409:
        raise HTTPException(status_code=409, detail="Colab でアバター生成がすでに実行中です。終わるまでお待ちください。")
    res.raise_for_status()
    last_detail = None
    while time.time() - t0 < max_sec:  # 通常ループ＋感情ループ3種で T4 だと約25分
        time.sleep(5)
        try:
            st = requests.get(f"{colab_url}/api/setup_avatar_status", headers=TUNNEL_HEADERS, timeout=15).json()
        except Exception as e:
            print(f"ℹ️ 進捗確認に失敗（再試行します）: {e}")
            continue
        if st.get("detail") != last_detail:
            last_detail = st.get("detail")
            print(f"⏳ Colab: {last_detail} ({st.get('elapsed')}秒経過)")
        if st.get("state") == "done":
            print(f"🎉 [アバター更新完了] ({st.get('elapsed')}秒)")
            return True
        if st.get("state") == "error":
            raise RuntimeError(st.get("detail"))
    raise HTTPException(status_code=504, detail=f"アバター生成が{max_sec // 60}分以内に終わりませんでした。")

# 長時間かかるので通常の def（async にすると完了までサーバー全体が他のリクエストに応答しなくなる）
@app.post("/upload_avatar")
def upload_avatar(file: UploadFile = File(...)):
    with avatar_pack.busy():
        res = _upload_avatar(file)
        avatar_pack.refresh_copy_after_setup()  # 新しい顔を手元に写す（Colab を起動し直しても作り直さないで済む）
    return res

def _upload_avatar(file):
    print("\n" + "=" * 50)
    print(f"📷 新しいアバター画像を受信: {file.filename}")
    print("=" * 50)

    # 1. ローカルの face.jpg を上書き保存
    temp_face_path = FACE_IMG_PATH
    content = file.file.read()
    with open(temp_face_path, "wb") as f:
        f.write(content)
    print(f"✅ ローカルに保存しました: {temp_face_path}")

    # 2. Colab GPU で setup_avatar を呼び出し
    t0 = time.time()
    try:
        print("🚀 Colab で新しいアバターのループ動画＆キャッシュを生成中...")
        colab_url = fetch_latest_colab_url()
        setup_success = False
        dest_idle_path = os.path.join(AV_STATIC, "avatar_idle.mp4")

        # 【推奨ルート】開始だけ依頼して進み具合を確認（約10分の処理でも接続切れの影響を受けない）
        try:
            setup_success = bool(run_setup_job_on_colab(colab_url, temp_face_path, t0))
        except requests.exceptions.ConnectionError as e:
            print(f"ℹ️ 開始方式の依頼に失敗: {e}")

        # 【旧ルート】ダイレクトAPI (/api/setup_avatar) へ画像を一撃POST（古い Colab 用）
        if not setup_success:
            try:
                with open(temp_face_path, "rb") as f:
                    res = requests.post(
                        f"{colab_url}/api/setup_avatar",
                        files={"image": ("face.jpg", f, "image/jpeg")},
                        headers=TUNNEL_HEADERS,
                        timeout=900  # 32秒ループの LivePortrait 生成＋顔検出で T4 だと約10分かかる
                    )
                if res.ok and len(res.content) > 1000:
                    with open(dest_idle_path, "wb") as out_f:
                        out_f.write(res.content)
                    setup_success = True
                    print(f"🎉 [アバター更新完了 (ダイレクト)] ({time.time() - t0:.2f}秒): {dest_idle_path}")
            except requests.exceptions.ReadTimeout:
                # Colab 側では生成が続いている。フォールバックすると同じ生成を二重に始めてしまうため中断
                raise HTTPException(status_code=504, detail="アバター生成が時間内に終わりませんでした。Colab 側で処理が続いている可能性があるので、数分後にページを再読み込みしてください。")
            except Exception as dir_err:
                print(f"ℹ️ ダイレクトアバター更新待機/フォールバック: {dir_err}")

        # 【フォールバック】従来の Gradio Client 経由
        if not setup_success:
            print("🔄 Gradio Client へフォールバックしてアバター更新中...")
            client = get_gradio_client()
            result_idle_path = client.predict(
                handle_file(temp_face_path),
                api_name="/setup_avatar"
            )
            shutil.copy(result_idle_path, dest_idle_path)
            print(f"🎉 [アバター更新完了 (Gradio)] ({time.time() - t0:.2f}秒): {dest_idle_path}")

        # 口パク合成元と同じ画質・コマ数の待機動画に差し替え（失敗時は上で保存したものを使う）
        try:
            sync_idle_video()
        except Exception as e:
            print(f"ℹ️ 待機動画の同期スキップ: {e}")

        return {
            "status": "success",
            "message": "アバターを更新しました！",
            "idle_video_url": f"/static/avatar_idle.mp4?t={int(time.time())}"
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        global gradio_client
        gradio_client = None
        raise HTTPException(status_code=500, detail=f"アバター生成エラー: {e}")


@app.post("/api/setup_emotions")
def setup_emotions():
    """現在のアバター写真（face.jpg）から感情ループ（うれしい・穏やか・悲しい）だけを追加生成する"""
    t0 = time.time()
    face_path = FACE_IMG_PATH
    print("\n🎭 感情ループの生成を Colab に依頼します（約15分）...")
    try:
        with avatar_pack.busy():
            done = run_setup_job_on_colab(fetch_latest_colab_url(), face_path, t0, "/api/setup_emotions_start", 1800)
            if done:
                avatar_pack.refresh_copy_after_setup()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"感情ループ生成エラー: {e}")
    if done is None:
        raise HTTPException(status_code=501, detail="Colab のコードが古いため感情ループを生成できません。Colab を再起動してください。")
    return {"status": "success", "elapsed": round(time.time() - t0)}


# ====================================================
# 声の切り替え（まお ⇔ 学習した声）
#   学習した声は Colab の /api/voice/models にスタイル名 → スタイルIDが登録される。
#   感情（normal/happy/calm/sad）と同じ名前のスタイルがあればそれを使い、なければ Neutral を使う
# ====================================================
MAO_STYLE_IDS = dict(EMOTION_STYLE_IDS)
VOICE_SETTING_FILE = os.path.join(DATA_DIR, "voice_setting.json")
current_voice = "mao"
# 感情表現の強さ（intonationScale）。まおは標準で十分差が出るが、少量の録音で学習した声は
# 標準（重み1）だと感情の差が合成の揺れに埋もれるため最大（2.0 = 重み10）にする（2026-10-03 聞き比べで確認）
MAO_STYLE_STRENGTH = 1.0
CUSTOM_STYLE_STRENGTH = 2.0
current_style_strength = MAO_STYLE_STRENGTH

def colab_voice_models():
    try:
        r = requests.get(f"{fetch_latest_colab_url()}/api/voice/models", headers=TUNNEL_HEADERS, timeout=10)
        return r.json() if r.ok else {}
    except Exception:
        return {}

def install_voice_locally(model_name):
    """ローカルの AivisSpeech にも学習した声を入れる（Colab の GPU 合成が使えないときの予備用）"""
    try:
        # すでに入っていればダウンロードしない（モデルは約250MB。毎回落とすとトンネルの通信量を使い切る）
        uuid = colab_voice_models().get(model_name, {}).get("uuid")
        local_models = requests.get(f"{AIVIS_URL}/aivm_models", timeout=30).json()
        if uuid and uuid in local_models:
            print(f"🎙️ ローカル音声エンジンには {model_name} が登録済み（ダウンロード省略）")
            return
        r = requests.get(f"{fetch_latest_colab_url()}/api/voice/aivmx", params={"model_name": model_name},
                         headers=TUNNEL_HEADERS, timeout=120)
        r.raise_for_status()
        res = requests.post(f"{AIVIS_URL}/aivm_models/install",
                            files={"file": (f"{model_name}.aivmx", r.content)}, timeout=300)
        print(f"🎙️ ローカル音声エンジンへの登録: HTTP {res.status_code}")
    except Exception as e:
        print(f"ℹ️ ローカル音声エンジンへの登録をスキップ（予備用のため会話には影響なし）: {e}")

def select_voice(voice):
    global current_voice, current_style_strength
    if voice == "mao":
        EMOTION_STYLE_IDS.update(MAO_STYLE_IDS)
    else:
        info = colab_voice_models().get(voice)
        if not info or not info.get("styles"):
            raise HTTPException(status_code=404, detail=f"学習済みの声 {voice} が Colab にありません")
        styles = info["styles"]
        fallback = styles.get("Neutral", next(iter(styles.values())))
        EMOTION_STYLE_IDS.update({emo: styles.get(emo, fallback) for emo in MAO_STYLE_IDS})
        threading.Thread(target=install_voice_locally, args=(voice,), daemon=True).start()
    current_voice = voice
    current_style_strength = MAO_STYLE_STRENGTH if voice == "mao" else CUSTOM_STYLE_STRENGTH
    try:
        json.dump({"voice": voice}, open(VOICE_SETTING_FILE, "w", encoding="utf-8"))
    except Exception:
        pass
    print(f"🎙️ 声を切り替えました: {voice} {EMOTION_STYLE_IDS}")

def restore_voice_setting():
    """前回選んだ声を復元（Colab 側の登録を待って再試行）"""
    try:
        voice = json.load(open(VOICE_SETTING_FILE, encoding="utf-8")).get("voice", "mao")
    except Exception:
        return
    if voice == "mao":
        return
    for _ in range(60):
        try:
            select_voice(voice)
            return
        except Exception:
            time.sleep(10)

threading.Thread(target=restore_voice_setting, daemon=True).start()

class VoiceSelectRequest(BaseModel):
    voice: str

@app.get("/api/voices")
def api_voices():
    return {"current": current_voice, "voices": ["mao"] + sorted(colab_voice_models().keys())}

@app.post("/api/voices/select")
def api_voices_select(req: VoiceSelectRequest):
    select_voice(req.voice)
    return {"current": current_voice, "styles": EMOTION_STYLE_IDS}


# ====================================================
# 脳（人格・家族・記憶）の設定 API（画面: /static/persona.html）
# ====================================================
class PersonaRequest(BaseModel):
    answers: dict
    prompt: str = ""   # 人物設定を手で直した場合はこれをそのまま使う（空なら回答から作り直す）
    respondent: str = ""  # 答えた家族の名前（家族ごとに回答を残す）
    relation: str = ""    # 答えた家族の続柄（本人から見て）

class PersonRequest(BaseModel):
    id: str = ""
    name: str
    relation: str = ""
    call_name: str = ""
    notes: str = ""

@app.get("/api/persona")
def api_get_persona():
    data = brain.get_persona()
    return {"questions": brain.PERSONA_QUESTIONS, "sections": brain.PERSONA_SECTIONS, **data,
            "completeness": brain.completeness(data["responses"])}

@app.post("/api/persona")
def api_set_persona(req: PersonaRequest):
    return brain.save_persona(gemini_client, GEMINI_MODEL, req.answers, req.prompt or None, req.respondent, req.relation)

class PersonaExtraRequest(BaseModel):
    items: list           # 追加の質問: [{q, a}] ／ セリフの判定: [{scene, line, ok, correction}]
    respondent: str = ""
    relation: str = ""

@app.post("/api/persona/followups")
def api_persona_followups(self_mode: int = 0):
    """AI が今の答えから、次に聞くとよい質問を作る。self_mode=1 は本人が自分のことを答える（学習画面の 自分を残す）"""
    return {"questions": brain.ai_followups(gemini_client, GEMINI_MODEL, self_mode=bool(self_mode))}

@app.post("/api/persona/extra")
def api_persona_extra(req: PersonaExtraRequest):
    return brain.add_extra(gemini_client, GEMINI_MODEL, req.items, req.respondent, req.relation)

@app.post("/api/persona/lines")
def api_persona_lines():
    """AI が「この人ならこう言いそう」というセリフを作る（家族が ⭕❌ で判定する）"""
    return {"lines": brain.ai_lines(gemini_client, GEMINI_MODEL)}

@app.post("/api/persona/feedback")
def api_persona_feedback(req: PersonaExtraRequest):
    return brain.add_feedback(gemini_client, GEMINI_MODEL, req.items, req.respondent, req.relation)

# 資料（手紙・メモ・PDF・写真）から人柄に足す ／ 言葉で直す ／ 1つ前に戻す（2026-12-13）
MATERIAL_TYPES = {".txt": "text/plain", ".md": "text/plain", ".pdf": "application/pdf",
                  ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
                  ".heic": "image/heic"}

@app.post("/api/persona/material")
def api_persona_material(file: UploadFile = File(...), note: str = Form(""), respondent: str = Form(""),
                         relation: str = Form("")):
    ext = os.path.splitext(file.filename or "")[1].lower()
    mime = MATERIAL_TYPES.get(ext) or (file.content_type if (file.content_type or "").startswith(("image/", "text/")) else None)
    if not mime:
        raise HTTPException(status_code=400, detail="文章（.txt）・PDF・写真（.jpg .png）を入れてください")
    content = file.file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="20 MB までのファイルにしてください")
    try:
        return brain.add_material(gemini_client, GEMINI_MODEL, file.filename, mime, content, note, respondent, relation)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

@app.post("/api/memory/material")
def api_memory_material(file: UploadFile = File(...), note: str = Form(""), speaker_id: str = Form("")):
    """ホームで渡した写真・資料を思い出として覚える（2026-12-15）。姿・声・人柄は変えない"""
    ext = os.path.splitext(file.filename or "")[1].lower()
    mime = MATERIAL_TYPES.get(ext) or (file.content_type if (file.content_type or "").startswith(("image/", "text/")) else None)
    if not mime:
        raise HTTPException(status_code=400, detail="写真（.jpg .png）・文章（.txt）・PDF を入れてください")
    content = file.file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="20 MB までのファイルにしてください")
    try:
        return {"added": brain.add_memory_material(gemini_client, GEMINI_MODEL, file.filename, mime, content, note, speaker_id)}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

class AdjustRequest(BaseModel):
    text: str
    respondent: str = ""
    relation: str = ""

@app.post("/api/persona/adjust")
def api_persona_adjust(req: AdjustRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="どう直すかを書いてください")
    return brain.adjust(gemini_client, GEMINI_MODEL, req.text, req.respondent, req.relation)

# 会話の中の直し（企画書 3章の4: 話しながら「もっとフランクな口調で」などと直す）。
# ブラウザが直しらしい言葉のときだけ呼ぶ。本当に直しの指示かを判定し、話し方・性格ならそのまま人柄に入れる
CHAT_ADJUST_PROMPT = """次の発言は、会話の相手（AI のアバター）に向けた「話し方・性格・声・見た目を変えてほしい」という指示ですか？
JSON で {{"kind": "persona" | "voice" | "look" | "none", "instruction": "直しの内容を短く"}} の形だけで答えてください。
persona = 話し方・口調・語尾・性格・態度・話の長さ、voice = 声の高さ・速さ・声の質、look = 顔・目・表情・髪などの見た目、
none = 直しの指示ではない（ふつうの会話・質問・お願い。例: もっと話して、ちょっと待って、教えて）。
発言: {text}"""

@app.post("/api/persona/chat_adjust")
def api_persona_chat_adjust(req: AdjustRequest):
    text = req.text.strip()
    if not text:
        return {"kind": "none"}
    try:
        r = gemini_client.models.generate_content(model=GEMINI_MODEL, contents=CHAT_ADJUST_PROMPT.format(text=text),
            config=types.GenerateContentConfig(temperature=0, max_output_tokens=120, response_mime_type="application/json"))
        d = json.loads(r.text or "{}")
    except Exception as e:
        print(f"⚠️ 会話の中の直しの判定に失敗: {e}")
        return {"kind": "none"}
    kind = d.get("kind") if d.get("kind") in ("persona", "voice", "look") else "none"
    ins = (d.get("instruction") or text).strip()
    print(f"✏️ 会話の中の直し: {kind} / {ins}")
    if kind == "persona":
        brain.adjust(gemini_client, GEMINI_MODEL, ins, req.respondent, req.relation)
    return {"kind": kind, "instruction": ins}

KIND_NAME = {"face": "顔", "voice": "声", "persona": "人柄"}

def _undo_target():
    """↶ で戻すもの: 顔・声（undo_log）と人柄（persona_history）のうち、一番新しい変更"""
    e = undo_log.latest()
    ph = brain.latest_history_stamp()
    if e and (not ph or e["t"] >= ph):
        return e
    if ph:
        return {"kind": "persona", "t": ph, "label": "直し・資料・答えを入れる前の人柄"}
    return None

@app.post("/api/undo")
def api_undo():
    """顔・声・人柄のうち、一番新しい変更を1つ戻す（2026-12-14）"""
    e = _undo_target()
    if not e:
        raise HTTPException(404, "戻せる前のものがありません")
    kind = e["kind"]
    if kind == "persona":
        brain.undo()
        return {"kind": kind, "message": "人柄を1つ前に戻しました"}
    if kind == "voice":
        if prep.trial_active():
            raise HTTPException(409, "声の学習・試しの最中です。終わってから戻してください")
        if not os.path.isdir(e.get("backup") or ""):
            undo_log.drop(e)
            raise HTTPException(410, "前の声の控えが見つかりませんでした（この1つは戻せません）")
        vc_dir = os.path.dirname(VC_MODEL_PATH)
        if os.path.isdir(vc_dir):  # 今の声も消さずに残す
            shutil.move(vc_dir, f"{vc_dir}_戻す前_{undo_log.stamp()}")
        shutil.copytree(e["backup"], vc_dir)
        undo_log.drop(e)
        url = fetch_latest_colab_url()
        if url:
            threading.Thread(target=upload_vc_model, args=(url,), daemon=True).start()
        return {"kind": kind, "message": "声を1つ前に戻しました（GPU に届くまでの約2分は、今までの声のまま話します）"}
    # 顔
    face, copy = e.get("face"), e.get("copy")
    if not (face and os.path.exists(face)):
        undo_log.drop(e)
        raise HTTPException(410, "前の顔の控えが見つかりませんでした（この1つは戻せません）")
    if copy and os.path.isdir(copy):  # 描き終わっていた顔: 写しを送るだけ（数十秒）
        try:
            install_face_pack(copy, face)
        except Exception as ex:
            raise HTTPException(500, f"前の顔に戻せませんでした: {ex}")
        undo_log.drop(e)
        return {"kind": kind, "message": "顔を1つ前に戻しました", "idle_video_url": f"/static/avatar_idle.mp4?t={int(time.time())}"}
    # 描きかけだった顔: 写真から描き直す（写真のまま話し、動きは少しずつ伸びる）
    job_id, _, _ = start_face_stream(open(face, "rb").read())
    undo_log.drop(e)
    return {"kind": kind, "message": "顔を1つ前に戻しました（動きは少しずつなめらかになります）", "stream_id": job_id}

@app.post("/api/persona/undo")
def api_persona_undo():
    res = brain.undo()
    if res is None:
        raise HTTPException(status_code=404, detail="戻せる前の版がありません")
    return res

def _same_file(a, b):
    try:
        return os.path.getsize(a) == os.path.getsize(b) and open(a, "rb").read() == open(b, "rb").read()
    except OSError:
        return False

def _look_stage():
    """見た目がどこまで本人に近づいたか（2026-12-14 似る順に重ねる）:
    マネキン 0 → 写真の顔で話す 30 → 首・まばたきの動きと表情（GPU が少しずつ描く）→ 100"""
    face = os.path.exists(FACE_IMG_PATH)
    if not face or _same_file(FACE_IMG_PATH, os.path.join(MANNEQUIN_DIR, "mannequin.jpg")):
        return 0, "マネキン", None
    # 写真を選ぶと前の顔の写しは控えに移り、全部描き終わると新しい写しができる。写しがない = 描いている途中
    if os.path.isdir(avatar_pack.COPY_DIR):
        emos = [e for e in ("happy", "calm", "sad") if os.path.exists(os.path.join(AV_STATIC, f"avatar_idle_{e}.mp4"))]
        return 70 + 10 * len(emos), f"本人の写真・動き・表情 {len(emos)}/3", None
    h = None
    try:
        url = fetch_latest_colab_url()
        h = _stream_head(url, 0, timeout=5) if url else None
    except Exception:
        pass
    if h and h.get("apply") and h.get("state") not in ("replaced", "error") and h.get("total"):
        cnt = h.get("count") or {}
        frac = min(1.0, sum(cnt.values()) / (h["total"] * max(1, len(cnt))))
        left = (h["total"] * len(cnt) - sum(cnt.values())) * (h.get("sec_per_frame") or 0.15)
        if frac >= 1 or h.get("state") == "done":  # 描き終わり、手元に写すまで（約1分）
            return 99, "本人の写真で話しています。動きと表情を仕上げています", h
        return 30 + int(70 * frac), f"本人の写真で話しています。動きと表情を描いています {int(frac * 100)}%（あと約{max(1, round(left / 60))}分）", h
    if h and h.get("state") != "error":  # GPU にはつながっているが、まだ描き始めの返事がない（写真を選んだ直後）
        return 30, "本人の写真で話しています。動きと表情を描き始めています", {"state": "starting"}
    return 30, "本人の写真で話しています（動きと表情は GPU につながると描きます）", None

@app.get("/api/progress")
def api_progress():
    """見た目・声・人柄がどこまで本人に近づいたか（画面の上に出す）と、次に何を入れると似るか"""
    look, look_detail, drawing = _look_stage()
    voice_trained = os.path.exists(VC_MODEL_PATH)
    pst = prep.S.get("step")
    if voice_trained:
        voice, voice_detail = 100, "本人の声（学習した声）"
    elif pst in ("training", "testing", "trial"):
        voice, voice_detail = 60, "本人の声を学習しています（声と顔の準備のページ）"
    elif pst == "checked" and prep.S.get("can_train"):
        voice, voice_detail = 30, "本人の声の録音を確かめました。学習に進めます"
    else:
        voice, voice_detail = 0, "まだ読み上げの声"
    data = brain.get_persona()
    comp = brain.completeness(data["responses"])["all"]
    bonus = min(30, 3 * (len(data.get("extra", [])) + len(data.get("feedback", []))) + 5 * len(data.get("materials", [])))
    persona = min(100, comp + bonus) if data.get("prompt") else 0
    persona_detail = (f"質問 {comp}%・追加の答え {len(data.get('extra', []))}・判定 {len(data.get('feedback', []))}"
                      f"・資料 {len(data.get('materials', []))}・直し {len(data.get('adjustments', []))}")
    # 次に入れると似るもの（似る順: 顔 → 声 → 人柄）
    if look == 0:
        nxt = {"action": "photo", "text": "本人の顔写真を1枚選ぶと、すぐその顔で話します"}
    elif voice == 0:
        nxt = {"action": "prep", "text": "本人の声の入った動画か音声（合わせて2分ほど）を入れると、本人の声になります"}
    elif voice < 100:
        nxt = {"action": "prep", "text": "声と顔の準備のページで、声の学習を進めてください"}
    elif persona < 80:
        nxt = {"action": "interview", "text": "インタビューに答えると、話し方と人柄が本人に近づきます"}
    else:
        nxt = {"action": "", "text": "違うところは、話しかけて直してください（例: もっとくだけた話し方に）"}
    ut = _undo_target()
    undo = {"kind": ut["kind"], "name": KIND_NAME[ut["kind"]], "label": ut["label"]} if ut else None
    return {"look": look, "voice": voice, "persona": persona, "undo": undo, "next": nxt,
            "drawing": bool(drawing), "detail": {"look": look_detail, "voice": voice_detail, "persona": persona_detail}}

@app.get("/api/people")
def api_people():
    # 顔の特徴（数の並び）は画面に送らない。覚えている顔の数だけ
    return {pid: {**{k: v for k, v in p.items() if k not in ("faces", "voices")},
                  "faces_n": len(p.get("faces") or []), "voices_n": len(p.get("voices") or [])}
            for pid, p in brain.list_people().items()}

@app.post("/api/people")
def api_upsert_person(req: PersonRequest):
    pid, person = brain.upsert_person(req.model_dump())
    return {"id": pid, **person}

@app.delete("/api/people/{pid}")
def api_delete_person(pid: str):
    brain.delete_person(pid)
    return {"status": "deleted"}

@app.post("/api/people/{pid}/reset_memory")
def api_reset_memory(pid: str):
    brain.reset_memory(pid)
    return {"status": "reset"}


# ====================================================
# 少しずつ伸びる待機ループ（試しのページ /static/stream_test.html 用。2026-12-14）
# ====================================================
@app.post("/api/stream/start")
def stream_start(image: UploadFile = File(...), duration: float = Form(0)):
    url = fetch_latest_colab_url()
    if not url:
        raise HTTPException(503, "GPU（Colab）につながっていません")
    res = requests.post(f"{url}/api/stream/start", files={"image": ("face.jpg", image.file.read(), "image/jpeg")},
                        data={"duration": str(duration)}, headers=TUNNEL_HEADERS, timeout=60)
    res.raise_for_status()
    return res.json()

_stream_url = {"url": None, "t": 0.0}

@app.get("/api/stream/frames")
def stream_frames(id: int, have: str = "", limit: int = 40):
    """Colab の返事（見出し＋JPEG を並べたもの）をそのまま渡す。URL の確かめ（ntfy）は 30 秒に1回だけ"""
    from fastapi.responses import Response
    if not _stream_url["url"] or time.time() - _stream_url["t"] > 30:
        _stream_url.update(url=fetch_latest_colab_url(), t=time.time())
    url = _stream_url["url"]
    if not url:
        raise HTTPException(503, "GPU（Colab）につながっていません")
    res = requests.get(f"{url}/api/stream/frames", params={"id": id, "have": have, "limit": limit},
                       headers=TUNNEL_HEADERS, timeout=60)
    res.raise_for_status()
    return Response(res.content, media_type="application/octet-stream")

@app.post("/api/avatar/stream")
def avatar_stream(file: UploadFile = File(...)):
    """写真を今のアバターにする（新しい方式。2026-12-14）: その場で写真のまま話し、待機の動きは少しずつ伸びる。
    今までの /upload_avatar（約13分待ってから切り替え）の代わり"""
    job_id, face_b, copy_b = start_face_stream(file.file.read())
    if face_b:
        undo_log.push("face", "写真を選ぶ前の顔", face=face_b, copy=copy_b)
    return {"id": job_id}

def start_face_stream(content):
    """写真を今の顔にし、待機の動きを少しずつ描いてもらう。前の顔は控えへ（控えの場所を返す）"""
    url = fetch_latest_colab_url()
    if not url:
        raise HTTPException(503, "GPU（Colab）につながっていません")
    with face_change():
        # 前の顔写真と写しは控えへ移す（前の顔に戻せるように。写しを残すと見回りが古い顔を Colab に送り返す）。
        # 新しい顔の写しは、全部描き終わって Colab が「作り直し中」でなくなったら、見回り（avatar_pack.check_colab）が受け取る
        face_b, copy_b = _backup_current_face()
        try:
            res = requests.post(f"{url}/api/stream/start", files={"image": ("face.jpg", content, "image/jpeg")},
                                data={"apply": "1"}, headers=TUNNEL_HEADERS, timeout=60)
            if not res.ok:
                raise HTTPException(res.status_code, res.text[:300])
        except Exception:
            _restore_backup(face_b, copy_b)  # 送れなかったので前の顔のまま
            raise
        with open(FACE_IMG_PATH, "wb") as f:
            f.write(content)
    job_id = res.json()["id"]
    threading.Thread(target=_wait_stream_done, args=(job_id,), daemon=True).start()
    print(f"📷 新しい顔: 写真のまま話し始め、待機の動きを少しずつ描きます（仕事 {job_id}）")
    return job_id, face_b, copy_b

MANNEQUIN_DIR = os.path.join(paths.SHARED, "mannequin")
MANNEQUIN_PACK = os.path.join(MANNEQUIN_DIR, "pack")  # 前もって作ったマネキンの顔（口パクの元・表情・顔の位置）

class face_change:
    """顔を替える仕事を1つずつにする（2026-12-14 試験: ↶ で前の顔を GPU に送っている最中に写真を選ぶと、
    送っているファイルを控えへ移せず、写しが半分だけ消えた）。見回りの受け取り（_copy_lock）とも順番にする"""
    def __enter__(self):
        if not avatar_pack._copy_lock.acquire(timeout=180):
            raise HTTPException(409, "顔を入れ替えている最中です。少し待ってからもう一度押してください")
        self._b = avatar_pack.busy()
        self._b.__enter__()

    def __exit__(self, *a):
        self._b.__exit__(*a)
        avatar_pack._copy_lock.release()

def _restore_backup(face_b, copy_b):
    if copy_b and os.path.isdir(copy_b) and not os.path.exists(avatar_pack.COPY_DIR):
        os.rename(copy_b, avatar_pack.COPY_DIR)

def _backup_current_face():
    """今の顔写真と顔の写し（口パクの元・表情）を控えへ。控えの場所を返す（ないものは None）"""
    bdir = os.path.join(DATA_DIR, "voice_data", "avatar_backups")
    os.makedirs(bdir, exist_ok=True)
    ts = undo_log.stamp()
    face_b = copy_b = None
    if os.path.exists(FACE_IMG_PATH):
        face_b = os.path.join(bdir, f"face_{ts}.jpg")
        shutil.copy(FACE_IMG_PATH, face_b)
    if os.path.isdir(avatar_pack.COPY_DIR):
        copy_b = os.path.join(bdir, f"avatar_colab_{ts}")
        if os.path.exists(copy_b):  # 同じ秒にもう一度控えるとき
            copy_b += f"_{int(time.time() * 1000) % 1000:03d}"
        # shutil.move は 写してから消す なので、使用中のファイルがあると半分だけ消える。rename は全部移るか何も起きないか
        try:
            os.rename(avatar_pack.COPY_DIR, copy_b)
        except OSError as e:
            raise HTTPException(409, f"今の顔のファイルが使用中で、控えに移せませんでした。少し待ってからもう一度: {e}")
    return face_b, copy_b

def install_face_pack(pack_dir, face_img, push=True):
    """前もって作った顔（pack_dir: 顔の写しと同じ中身）を今の顔にする。今の顔は控えへ。
    push: Colab につながっていれば送って、待機動画もそろえる（数十秒）"""
    with face_change():
        backups = _backup_current_face()
        shutil.copytree(pack_dir, avatar_pack.COPY_DIR)
        shutil.copy(face_img, FACE_IMG_PATH)
        url = fetch_latest_colab_url() if push else None
        if url:
            avatar_pack.push_copy(url)
            sync_idle_video()
    return backups

@app.post("/api/avatar/mannequin")
def avatar_mannequin():
    """マネキンから始める（2026-12-14 企画書: 最初はマネキンが話し、写真を選ぶとその人の顔になる）"""
    if not os.path.isdir(MANNEQUIN_PACK):
        raise HTTPException(404, "マネキンの顔がまだ作られていません")
    t0 = time.time()
    try:
        face_b, copy_b = install_face_pack(MANNEQUIN_PACK, os.path.join(MANNEQUIN_DIR, "mannequin.jpg"))
    except Exception as e:
        raise HTTPException(500, f"マネキンに切り替えられませんでした: {e}")
    if face_b:
        undo_log.push("face", "マネキンにする前の顔", face=face_b, copy=copy_b)
    print(f"🧑‍🎨 マネキンに切り替えました（{time.time() - t0:.1f}秒）")
    return {"status": "success", "elapsed": round(time.time() - t0, 1), "idle_video_url": f"/static/avatar_idle.mp4?t={int(time.time())}"}

def _stream_head(url, job_id, timeout=30):
    import struct
    r = requests.get(f"{url}/api/stream/frames", params={"id": job_id, "have": "999999,999999,999999,999999"},
                     headers=TUNNEL_HEADERS, timeout=timeout)
    r.raise_for_status()
    n = struct.unpack(">I", r.content[:4])[0]
    return json.loads(r.content[4:4 + n].decode("utf-8"))

def _wait_stream_done(job_id):
    """全部描き終わったら、ページを開き直したときの待機動画（static/avatar_idle*.mp4）を新しい顔にする"""
    while True:
        time.sleep(15)
        try:
            h = _stream_head(fetch_latest_colab_url(), job_id)
        except Exception:
            continue
        if h.get("state") in ("replaced", "error"):
            print(f"ℹ️ 少しずつ伸びる待機ループ（仕事 {job_id}）: {h.get('state')} {h.get('detail', '')}")
            return
        if h.get("state") == "done":
            try:
                sync_idle_video()
                print(f"✨ 新しい顔の待機動画がそろいました（{h.get('t_done')}秒、会話に譲った {h.get('talk_wait')}秒）")
            except Exception as e:
                print(f"ℹ️ 待機動画の同期スキップ: {e}")
            return

@app.get("/api/stream/current")
def stream_current():
    """画面を開いたとき、少しずつ伸びる待機ループで顔を作っている途中なら、その仕事を教える（続きから受け取る）"""
    url = fetch_latest_colab_url()
    if not url:
        return {"id": 0}
    try:
        h = _stream_head(url, 0)
    except Exception:
        return {"id": 0}
    return {"id": h.get("id", 0), "state": h.get("state"), "apply": h.get("apply"), "total": h.get("total")}

@app.get("/api/stream/face")
def stream_face():
    """試しのページの「今の顔写真で試す」用"""
    for p in (FACE_IMG_PATH,):
        if os.path.exists(p):
            return FileResponse(p, media_type="image/jpeg")
    raise HTTPException(404, "顔写真がありません")


# ====================================================
# Colab URL 取得・手動設定エンドポイント
# ====================================================
class SetUrlRequest(BaseModel):
    url: str

@app.get("/api/colab_url")
def get_colab_url():
    current_url = fetch_latest_colab_url()
    return {"url": current_url}

@app.post("/api/colab_url")
def set_colab_url(req: SetUrlRequest):
    global COLAB_GRADIO_URL, gradio_client
    new_url = req.url.strip()
    COLAB_GRADIO_URL = new_url
    gradio_client = None
    # 次回の fetch_latest_colab_url() でクラウド側の古いURLに戻されないよう、全同期先とローカルキャッシュを更新
    for ep in SYNC_ENDPOINTS:
        try:
            requests.post(ep, data=new_url, timeout=3)
        except Exception as e:
            print(f"⚠️ URL同期失敗 ({ep.split('/')[2]}): {e}")
    try:
        with open(CACHE_URL_FILE, "w", encoding="utf-8") as f:
            f.write(new_url)
    except Exception:
        pass
    return {"status": "success", "url": COLAB_GRADIO_URL}


# 学習画面（2026-12-15）: 入ったときの顔・声・人柄を控え、戻る で全部取り消す・保存 でそのまま使う
learn.init(base_dir=DATA_DIR, face_img=FACE_IMG_PATH, copy_dir=avatar_pack.COPY_DIR, vc_dir=os.path.dirname(VC_MODEL_PATH),
           face_change=face_change, install_face_pack=install_face_pack, start_face_stream=start_face_stream,
           mannequin_pack=MANNEQUIN_PACK, mannequin_img=os.path.join(MANNEQUIN_DIR, "mannequin.jpg"),
           colab_url=fetch_latest_colab_url, upload_voice=upload_vc_model, progress=api_progress,
           trial_active=prep.trial_active)
app.include_router(learn.router)

# モデルの一覧（2026-12-15 山田さん: ホームでモデルを切り替える・設定で読み出す）
def _after_model_install(av):
    if av.get("frames"):
        set_idle(av["frames"], av.get("fps") or 25.0)
    brain._bump()  # 人柄・会話の記憶が替わった（Gemini の会話を作り直す）
    _chat_sessions.clear()

models.init(base_dir=DATA_DIR, learn_active=lambda: learn.state().get("active"), after_install=_after_model_install,
            push_face=avatar_pack.push_copy, upload_voice=upload_vc_model, colab_url=fetch_latest_colab_url,
            face_img=FACE_IMG_PATH, mannequin_img=os.path.join(MANNEQUIN_DIR, "mannequin.jpg"), static_dir=AV_STATIC,
            sync_idle=lambda: sync_idle_video(),
            voice_on_gpu=lambda: colab_vc_ready and colab_vc_model_id == local_vc_id() and os.path.exists(VC_MODEL_PATH),
            preload=lambda: start_preload())
app.include_router(models.router)

# 今のモデルを話すだけのアプリ（おじいちゃん）に送る（2026-12-16）
import send_model
send_model.init(model_name=lambda: models._meta(models.current_id()).get("name") or "アバター")
if not paths.TALK_ONLY:
    app.include_router(send_model.router)
