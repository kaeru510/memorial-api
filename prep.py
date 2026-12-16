"""
prep.py - 準備のページ（/static/prep.html）の裏側: 動画か音声ファイル1本（wav・mp3・m4a など。2026-12-14〜）→ 本人を選ぶ → データの確かめ → 声の学習 → 試しの声 → 使う／戻す
（2026-12-12。黒い画面のコマンド video_to_voice.py と同じことを、ブラウザだけでできるように）

質を落とさないために、途中で必ず確かめる:
  - 本人を選ぶとき: 人ごとの声の見本（聞ける）と話した長さ
  - 学習の前: 声の長さ・雑音・音割れ・ほかの人の声の混ざり（✕ があれば学習しない。△ は確かめてから進める）
  - 学習のあと: 試しの声（聞ける）と本人の見本との近さ。聞いて良ければ 使う、だめなら 戻す（前の声に戻る）
学習した声は「使う」を押すまで本番のフォルダ（voice_data/seedvc_live）に書かない。前の声は seedvc_live_前_<日時> に残す。
"""
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile

import requests
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

import colab_launch
import undo_log
import vc_download

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "voice_tools")
import paths
PREP_DIR = os.environ.get("PREP_DIR") or os.path.join(paths.VOICE_DATA, "prep")
STATE_FILE = os.path.join(PREP_DIR, "state.json")
# 自分を残す のインタビューで撮った録画（アバターが話している間は止めてある）。学習画面に入るたび・戻るで空にする
REC_DIR = os.environ.get("REC_DIR") or os.path.join(paths.VOICE_DATA, "learn", "rec")
TEST_TEXT = "やあ、よく来たね。元気にしてたかい。今日はゆっくりしていきなさい。"

router = APIRouter()
CFG = {}  # main.py から: get_url, headers, upload_model, vc_dir, colab_status, tts, topic
S = {"step": "empty"}
_lock = threading.Lock()


def init(**kw):
    CFG.update(kw)
    os.makedirs(PREP_DIR, exist_ok=True)
    try:
        S.update(json.load(open(STATE_FILE, encoding="utf-8")))
    except Exception:
        pass
    if S.get("step") in ("analyzing", "picking", "training", "testing"):  # サーバーが途中で止まった。できるところまで戻す
        back = "checked" if S.get("checks") and S["step"] in ("training", "testing") else "choose" if S.get("people") else "error"
        S.update(step=back, detail="途中でアプリが止まったので、ひとつ前に戻しました。もう一度押してください")
    if S.get("trial"):  # 試しの声のまま止まった。前の声に戻す（Colab には main.py がいつも通り送る）
        S["trial"] = False
        if S.get("step") == "trial":
            S.update(step="checked", detail="試しの声のままアプリが止まったので、前の声に戻しました")
    save()


def trial_active():
    """学習した声を試している間は、main.py が手元の前の声を Colab に送り直さないようにする"""
    return bool(S.get("trial")) or S.get("step") in ("training", "testing")


def save():
    os.makedirs(PREP_DIR, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=1)


def job_dir():
    return os.path.join(PREP_DIR, S["job"])


def set_step(step, detail="", **kw):
    S.update(step=step, detail=detail, **kw)
    save()
    print(f"🎬 [準備] {step}: {detail}", flush=True)


def run_tool(*args, timeout=3600):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=dict(os.environ, PYTHONUTF8="1"), cwd=HERE)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if r.returncode != 0 or not lines:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["（出力なし）"]
        raise RuntimeError(tail[0][:300])
    return json.loads(lines[-1])


def probe(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration:stream=codec_type,width,height:stream_disposition=attached_pic",
                        "-of", "json", video], capture_output=True, text=True, timeout=60)
    d = json.loads(r.stdout or "{}")
    # mp3 などのジャケット画像（attached_pic）は動画に数えない
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")), {})
    has_audio = any(s.get("codec_type") == "audio" for s in d.get("streams", []))
    return {"duration": float(d.get("format", {}).get("duration", 0) or 0), "width": v.get("width"),
            "height": v.get("height"), "has_audio": has_audio, "has_video": bool(v)}


def length_level(sec):
    return "ok" if sec >= 120 else "warn" if sec >= 60 else "ng"


# ---------------------------------------------------- 1. 動画 → 話している人ごとに分ける
def analyze_worker(video):
    try:
        info = probe(video)
        S["video_info"] = info
        if not info["has_audio"]:
            return set_step("error", "音が入っていません。音の入った動画か音声ファイルにしてください")
        what = "動画" if info["has_video"] else "音声"
        if info["duration"] < 20:
            return set_step("error", f"{what}が短すぎます（{info['duration']:.0f}秒）。本人が2分以上話している{what}が良いです")
        set_step("analyzing", f"話している人ごとに分けています（{max(1, round(info['duration'] / 60))}分の{what}で数分かかります）")
        res = run_tool(os.path.join(TOOLS, "from_video.py"), video, job_dir())
        people = sorted(({"id": int(k), "seconds": p["seconds"], "segments": p["segments"], "level": length_level(p["seconds"]),
                          "sample": f"見本_人{k}.wav"} for k, p in res["people"].items()), key=lambda p: -p["seconds"])
        set_step("choose", "見本を聞いて、本人を選んでください", people=people, faces=res.get("faces", []))
        if S.get("auto") and people:  # 自分を残す の録画: 一番長く話している人が本人（ほかはアバターの声のもれくらい）
            S["pick"] = people[0]["id"]
            set_step("picking", "本人の声を学習用の文に切り出しています")
            pick_worker(people[0]["id"])
    except Exception as e:
        set_step("error", f"読めませんでした（動画か音声のファイルか確かめてください）: {e}")


@router.post("/api/prep/video")
def prep_video(file: UploadFile = File(...)):
    with _lock:
        if S.get("step") in ("analyzing", "picking", "training", "testing"):
            raise HTTPException(409, "いま別の作業中です。終わってからにしてください")
        if S.get("trial"):
            raise HTTPException(409, "試しの声を 使う か 戻す か決めてからにしてください")
        S.clear()
        S.update(job=time.strftime("%Y%m%d_%H%M%S"), step="analyzing", detail="動画を受け取りました")
        os.makedirs(job_dir(), exist_ok=True)
        ext = os.path.splitext(file.filename or "")[1].lower() or ".mp4"
        video = os.path.join(job_dir(), "video" + ext)
        with open(video, "wb") as f:
            shutil.copyfileobj(file.file, f)
        S["video_name"] = file.filename
        save()
    threading.Thread(target=analyze_worker, args=(video,), daemon=True).start()
    return S


# ---------------------------------------------------- 1'. 自分を残す のインタビューの録画（2026-12-15）
def _busy():
    return S.get("step") in ("analyzing", "picking", "training", "testing") or S.get("trial")


def clear_recordings():
    shutil.rmtree(REC_DIR, ignore_errors=True)


def recordings():
    if not os.path.isdir(REC_DIR):
        return []
    return sorted(os.path.join(REC_DIR, n) for n in os.listdir(REC_DIR) if n.endswith(".mp4"))


def _ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "ffmpeg が失敗").strip().splitlines()[-1][:300])


def _start_from_recordings():
    """たまった録画を1本につないで、声の学習の流れを最初から自動で（本人を選ぶ・学習・使う まで）"""
    with _lock:
        if _busy():
            return False
        recs = recordings()
        if not recs:
            return False
        S.clear()
        S.update(job=time.strftime("%Y%m%d_%H%M%S"), step="analyzing", detail="インタビューの録画をつないでいます",
                 auto=True, video_name=f"インタビューの録画 {len(recs)}本", model=CFG["current_model"]() if CFG.get("current_model") else None)
        os.makedirs(job_dir(), exist_ok=True)
        save()
    def work():
        try:
            video = os.path.join(job_dir(), "video.mp4")
            if len(recs) == 1:
                shutil.copy(recs[0], video)
            else:
                lst = os.path.join(job_dir(), "list.txt")
                with open(lst, "w", encoding="utf-8") as f:
                    f.writelines(f"file '{r.replace(os.sep, '/')}'\n" for r in recs)
                _ffmpeg("-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", video)
            analyze_worker(video)  # 本人を選ぶ → 確かめ → 学習 → 使う まで、この中で順に進む
        except Exception as e:
            set_step("error", f"録画をつなげませんでした: {e}")
        if len(recordings()) > len(recs):  # 学習している間に次の録画が届いた → 全部でもう一度
            _start_from_recordings()
    threading.Thread(target=work, daemon=True).start()
    return True


def rec_view():
    """学習画面に出す、インタビューの録画からの声の学習の様子"""
    n = len(recordings())
    if not n:
        return None
    auto = bool(S.get("auto"))
    tr = S.get("train") or {}
    faces = [f["file"] for f in (S.get("faces") or [])] if auto else []
    msg = {"analyzing": "録画から、あなたの声を探しています", "picking": "声を学習用に切り出して確かめています",
           "training": f"あなたの声を学習しています（{round(tr.get('elapsed', 0) / 60)}分）", "testing": "学習した声を仕上げています",
           "done": "録画から学習した声で話しています"}.get(S.get("step"), "") if auto else \
        "今の作業が終わったら、録画から声を学習します" if _busy() else ""
    if auto and S.get("step") in ("checked", "error"):
        msg = S.get("detail", "")
    return {"count": n, "auto": auto, "step": S.get("step"), "msg": msg, "faces": faces, "job": S.get("job")}


@router.post("/api/prep/recording")
def prep_recording(file: UploadFile = File(...)):
    """インタビューの録画（webm など）を受け取ってためる。同じ形の mp4（720p・25コマ・声 48kHz）にそろえておき、
    手が空いていれば、たまった全部で声の学習を始める。学習中なら次の録画のときに全部で学習し直す"""
    os.makedirs(REC_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    raw = os.path.join(REC_DIR, f"{stamp}_raw{os.path.splitext(file.filename or '')[1] or '.webm'}")
    with open(raw, "wb") as f:
        shutil.copyfileobj(file.file, f)
    out = os.path.join(REC_DIR, f"{stamp}.mp4")
    try:
        enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-ar", "48000", "-ac", "1"]
        if probe(raw)["has_video"]:
            _ffmpeg("-i", raw, "-vf", "scale=-2:'min(720,trunc(ih/2)*2)',fps=25", *enc, out)
        else:  # カメラなし（声だけ）: つなげるように黒い絵を付ける（顔の候補は出ない）
            _ffmpeg("-i", raw, "-f", "lavfi", "-i", "color=c=black:s=640x360:r=25", "-map", "0:a", "-map", "1:v",
                    "-shortest", *enc, out)
    except Exception as e:
        raise HTTPException(400, f"録画を読めませんでした: {e}")
    finally:
        if os.path.exists(raw):
            os.remove(raw)
    secs = sum(probe(r)["duration"] for r in recordings())
    started = _start_from_recordings()
    print(f"🎥 インタビューの録画を受け取りました（合わせて {secs:.0f}秒、{'声の学習を始めます' if started else '今の作業のあとで'}）", flush=True)
    return {"ok": True, "seconds": round(secs), "started": started}


# ---------------------------------------------------- 2. 本人を選ぶ → 学習用に切り出して確かめる
class PickRequest(BaseModel):
    person: int


def pick_worker(person):
    try:
        video = next(os.path.join(job_dir(), f) for f in os.listdir(job_dir()) if f.startswith("video."))
        for d in ("dataset", "dataset_外した"):
            shutil.rmtree(os.path.join(job_dir(), d), ignore_errors=True)
        res = run_tool(os.path.join(TOOLS, "from_video.py"), video, job_dir(), "--pick", str(person))
        S["faces"] = res.get("faces", [])
        audio_only = not (S.get("video_info") or {}).get("has_video", True)
        set_step("picking", "データを確かめています（声の長さ・雑音・ほかの人の声の混ざり）")
        chk = run_tool(os.path.join(TOOLS, "check_voice_data.py"), "data", job_dir())
        levels = [c["level"] for c in chk["checks"]]
        can = "ng" not in levels
        msg = ("すべて問題ありません。声の学習に進めます" if all(l == "ok" for l in levels) else
               "△ の項目があります。理由を読んで、良ければ学習に進めます" if can else
               "✕ の項目があるので、このデータでは学習できません。理由のとおり動画か音声を替えてください")
        face = chk.get("face")
        if audio_only:  # 音声だけのときは顔がないのが当たり前。✕ にせず、写真から作れることを伝える
            face = {"key": "face", "name": "顔", "level": "warn", "value": "音声だけのファイル",
                    "msg": "顔は、アバターの画面の ≡ →「写真1枚から顔を作り直す」で写真から作れます"}
        set_step("checked", msg, checks=chk["checks"], face_check=face, can_train=can,
                 clips=chk.get("clips"), seconds=chk.get("seconds"))
        if S.get("auto") and can:  # 自分を残す の録画: そのまま学習へ（✕ のときは、次のインタビューで録画が増えたらもう一度）
            S.update(test=None, train=None)
            set_step("training", "準備中...")
            train_worker(1000)
    except Exception as e:
        set_step("error", f"確かめに失敗しました: {e}")


@router.post("/api/prep/pick")
def prep_pick(req: PickRequest):
    with _lock:
        if S.get("step") not in ("choose", "checked") or S.get("trial"):
            raise HTTPException(409, "いまは本人を選べません")
        if req.person not in [p["id"] for p in S.get("people", [])]:
            raise HTTPException(400, "その番号の人はいません")
        S.update(pick=req.person, checks=None, face_check=None, test=None)
        set_step("picking", "本人の声を学習用の文に切り出しています")
    threading.Thread(target=pick_worker, args=(req.person,), daemon=True).start()
    return S


# ---------------------------------------------------- 3. 学習 → 試しの声
def colab_url():
    url = CFG["get_url"]()
    if not url:
        raise RuntimeError("Colab につながっていません。上の Colab を起動してください")
    return url.rstrip("/")


def make_test_src(path):
    """試しの声のもと（本人ではない声で読んだ文）。手元の AivisSpeech で作る"""
    wav = CFG["tts"](TEST_TEXT)
    with open(path, "wb") as f:
        f.write(wav)


def train_worker(steps):
    H = CFG.get("headers", {})
    try:
        url = colab_url()
        st = requests.get(f"{url}/api/vc/status", headers=H, timeout=15)
        if not st.ok:
            raise RuntimeError("Colab の声の部分がまだ準備中です。Colab の起動から10分ほど待ってからにしてください")
        buf = io.BytesIO()
        ds = os.path.join(job_dir(), "dataset")
        with zipfile.ZipFile(buf, "w") as z:
            for f in sorted(os.listdir(ds)):
                z.write(os.path.join(ds, f), f)
            z.write(os.path.join(job_dir(), "ref.wav"), "ref.wav")
        S["trial"] = True  # ここから先、Colab の声は学習した声になる（main.py は前の声を送り直さない）
        set_step("training", "Colab にデータを送っています")
        r = requests.post(f"{url}/api/vc/train", files={"data": ("data.zip", buf.getvalue(), "application/zip")},
                          data={"steps": str(steps)}, headers=H, timeout=600)
        r.raise_for_status()
        run_id = r.json()["id"]
        t0, ts, fails = time.time(), {}, 0
        while time.time() - t0 < 3600:
            time.sleep(10)
            try:
                ts = requests.get(f"{url}/api/vc/train_status", headers=H, timeout=20).json()
                fails = 0
            except Exception:
                fails += 1
                if fails > 30:
                    raise RuntimeError("Colab と5分以上つながりません（Colab が止まった可能性があります）")
                continue
            S["train"] = {"elapsed": round(time.time() - t0), "detail": ts.get("detail"), "id": run_id}
            save()
            if ts.get("state") in ("done", "error"):
                break
        if ts.get("state") != "done":
            raise RuntimeError(f"声の学習に失敗しました: {ts.get('detail', '時間切れ')}")

        set_step("testing", "学習した声を受け取り、試しの声を作っています")
        tdir = os.path.join(job_dir(), "trained")
        os.makedirs(tdir, exist_ok=True)
        vc_download.download_all(url, tdir, H)
        # 試しの声: 同じ動画のほかの人の声を、学習した声に変換する（言葉・録音の具合が同じなので、近さを公平に測れる。
        # 日本語の文を英語の人に変換すると、うまくいっていても近さが低く出る。2026-12-12 の試験で 0.40 と 0.64）
        # ほかの人がいなければ、AivisSpeech で読んだ日本語の文を使う。日本語の文は聞く用にも作る
        others = [p for p in S.get("people", []) if p["id"] != S.get("pick") and p["seconds"] >= 5]
        jdir = job_dir()
        jobs = []
        if others:
            jobs.append(("test_src.wav", "test.wav", os.path.join(jdir, others[0]["sample"])))
        try:
            make_test_src(os.path.join(jdir, "test_ja_src.wav"))
            jobs.append(("test_ja_src.wav", "test_ja.wav", None))
        except Exception as e:
            print(f"ℹ️ [準備] 日本語の試しの文を作れませんでした: {e}", flush=True)
        if not jobs:
            raise RuntimeError("試しの声のもとがありません（ほかの人の声も、AivisSpeech もない）")
        for src_name, out_name, copy_from in jobs:
            if copy_from:
                shutil.copy(copy_from, os.path.join(jdir, src_name))
            with open(os.path.join(jdir, src_name), "rb") as f:
                rr = requests.post(f"{url}/api/vc/convert_test", files={"audio": ("src.wav", f, "audio/wav")}, headers=H, timeout=120)
            rr.raise_for_status()
            with open(os.path.join(jdir, out_name), "wb") as f:
                f.write(rr.content)
        src_name, out_name, _ = jobs[0]
        test = run_tool(os.path.join(TOOLS, "check_voice_data.py"), "test", os.path.join(jdir, out_name),
                        os.path.join(jdir, src_name), os.path.join(jdir, "ref.wav"))
        test.update(src=src_name, out=out_name, src_label=f"同じ動画の人{others[0]['id']}の声" if others else "日本語の文（AivisSpeech）",
                    ja=os.path.exists(os.path.join(jdir, "test_ja.wav")) and out_name != "test_ja.wav")
        set_step("trial", "試しの声を聞いて、使うか戻すかを決めてください（いまアプリは試しの声で話します）",
                 test=test, train={**S.get("train", {}), "minutes": round((time.time() - t0) / 60, 1)})
        if S.get("auto"):  # 録画を撮ったモデルのままなら、そのまま使う（学習画面の中なら 戻る で全部取り消せる）
            if CFG.get("current_model") and S.get("model") != CFG["current_model"]():
                S["trial"] = False
                set_step("checked", "学習している間にモデルが替わったので、この声は使いませんでした")
                threading.Thread(target=restore_colab, daemon=True).start()
            else:
                prep_accept()
    except Exception as e:
        S["trial"] = False
        set_step("checked" if S.get("checks") else "error", f"学習できませんでした: {e}")
        threading.Thread(target=restore_colab, daemon=True).start()


class TrainRequest(BaseModel):
    steps: int = 1000


@router.post("/api/prep/train")
def prep_train(req: TrainRequest):
    with _lock:
        if S.get("step") != "checked" or not S.get("can_train"):
            raise HTTPException(409, "データの確かめが済んでいないか、✕ の項目があります")
        set_step("training", "準備中...", test=None, train=None)
    threading.Thread(target=train_worker, args=(max(200, min(3000, req.steps)),), daemon=True).start()
    return S


# ---------------------------------------------------- 4. 使う／戻す
def restore_colab():
    """Colab の声を、手元の本番の声（前の声）に戻す"""
    try:
        CFG["upload_model"](colab_url())
    except Exception as e:
        print(f"⚠️ [準備] 前の声に戻せませんでした: {e}", flush=True)


@router.post("/api/prep/accept")
def prep_accept():
    with _lock:
        if S.get("step") != "trial":
            raise HTTPException(409, "試しの声がありません")
        vc_dir, tdir = CFG["vc_dir"], os.path.join(job_dir(), "trained")
        backup = None
        # 録画からの自動の学習では、別の控えを作らない（学習画面に入る前の声は学習画面の控えにあり、戻る で戻る。
        # インタビューのたびに 338MB の控えが増えていた。2026-12-15）
        if not S.get("auto") and os.path.isdir(vc_dir) and os.listdir(vc_dir):
            backup = f"{vc_dir}_前_{time.strftime('%Y%m%d_%H%M%S')}"
            shutil.copytree(vc_dir, backup)
        os.makedirs(vc_dir, exist_ok=True)
        for name in ("model.pth", "ref.wav", "settings.json"):
            shutil.copy(os.path.join(tdir, name), os.path.join(vc_dir, name))
        S["trial"] = False
        if backup:  # ↶ で前の声に戻せるように
            undo_log.push("voice", "学習した声を使う前の声", backup=backup)
        set_step("done", "この声を使うようにしました" + (f"（前の声は {os.path.basename(backup)} に残してあります）" if backup else ""),
                 backup=backup)
    return S


@router.post("/api/prep/reject")
def prep_reject():
    with _lock:
        if S.get("step") != "trial":
            raise HTTPException(409, "試しの声がありません")
        S["trial"] = False
        set_step("checked", "前の声に戻しました。動画を替えるか、学習し直してください")
    threading.Thread(target=restore_colab, daemon=True).start()
    return S


@router.post("/api/prep/reset")
def prep_reset():
    with _lock:
        if S.get("step") in ("analyzing", "picking", "training", "testing") or S.get("trial"):
            raise HTTPException(409, "作業中か、試しの声を使うか決めていません")
        S.clear()
        set_step("empty")
    return S


@router.get("/api/prep/state")
def prep_state():
    return {**S, "colab": CFG["colab_status"](), "launch": colab_launch.status(), "launch_ready": colab_launch.ready()[0]}


@router.get("/api/prep/file/{name}")
def prep_file(name: str):
    if "job" not in S or os.path.basename(name) != name:
        raise HTTPException(404)
    path = os.path.join(job_dir(), name)
    if not os.path.isfile(path):
        raise HTTPException(404)
    return FileResponse(path)


# ---------------------------------------------------- Colab の起動・停止（▶ を押さなくてよいように）
@router.post("/api/colab/start")
def colab_start():
    return colab_launch.start(CFG.get("topic", ""))


@router.post("/api/colab/stop")
def colab_stop():
    if trial_active():
        raise HTTPException(409, "声の学習・試し中は止められません")
    return colab_launch.stop()
