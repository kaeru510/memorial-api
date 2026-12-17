"""
colab_launch.py - アプリのボタンから Colab（GPU）を起動・停止する（Colab を開いて ▶ を押さなくてよいように。2026-12-12）

Colab の公式 MCP の窓口（https://colaboratory.googleapis.com/mcp）を直接たたく。
最初に1回だけ、この PC で Google にログインしておく（gcloud）:
  gcloud auth application-default login --scopes=https://www.googleapis.com/auth/colaboratory,https://www.googleapis.com/auth/cloud-platform
  gcloud auth application-default set-quota-project <Colab API を有効にしたプロジェクト>
プロジェクトは .env の COLAB_PROJECT（なければ gcloud の quota project）。

起動すると: GPU（T4）を借りる → GitHub から memorial-api を取る → 手元の Colab 用ファイル（colab_server.py など）で
上書きする（手元のアプリと Colab の版をそろえる）→ colab_server.py を裏で動かす。URL は今まで通り ntfy で届く。
"""
import base64
import json
import os
import subprocess
import threading
import time
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME_ID = os.environ.get("COLAB_RUNTIME_ID", "memorial-app")
ACCEL = os.environ.get("COLAB_ACCELERATOR", "T4")
# Colab で動くファイル（手元の版を送る）
COLAB_FILES = ["colab_server.py", "vc_live.py", "vc_service.py", "lp_stream.py"]
# 手元の顔の写し（avatar_pack と同じ場所）。部品と一緒に最初に送り、GPU のアプリの立ち上げと並べて開いてもらう。
# 立ち上がってから送ると約14秒＋慣らし約13秒 待っていた（2026-12-17）
AVATAR_FILES = ["avatar.json", "base_avatar_loop.mp4", "base_avatar_cache.npz"] + [f"base_avatar_loop_{e}.mp4" for e in ("happy", "calm", "sad")]


def numba_cache_path():
    """GPU で librosa などが組み立てた結果（main.py が持ち帰る）。アバター生成とおじいちゃんで同じものを使う"""
    import paths
    return os.path.join(paths.SHARED, "numba_cache.tgz")


def _avatar_dir():
    import paths
    return os.environ.get("AVATAR_COPY_DIR", os.path.join(paths.VOICE_DATA, "avatar_colab"))
GCLOUD = os.path.expandvars(r"%LOCALAPPDATA%\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd")

state = {"state": "idle", "detail": "", "runtime": None}
_lock = threading.Lock()


def _gcloud(*args):
    exe = GCLOUD if os.path.exists(GCLOUD) else "gcloud"
    r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=60)
    return r.stdout.strip()


def _project():
    p = os.environ.get("COLAB_PROJECT", "").strip()
    if p:
        return p
    try:
        adc = json.load(open(os.path.join(os.environ.get("APPDATA", ""), "gcloud", "application_default_credentials.json")))
        return adc.get("quota_project_id", "")
    except Exception:
        return ""


_ready_cache = {"t": 0, "v": (False, "")}


def ready():
    """ボタンで起動できる状態か（gcloud のログインが済んでいるか）。(ok, 理由)。5分おきにだけ確かめる"""
    if time.time() - _ready_cache["t"] < 300:
        return _ready_cache["v"]
    _ready_cache.update(t=time.time(), v=_ready())
    return _ready_cache["v"]


def _ready():
    try:
        tok = _gcloud("auth", "application-default", "print-access-token")
    except Exception as e:
        return False, f"gcloud が見つかりません（{type(e).__name__}）。Colab を開いて ▶ で起動してください"
    if not tok or " " in tok:
        return False, "Google へのログインがまだです（colab_launch.py の先頭の手順を1回だけ）"
    if not _project():
        return False, "Colab API のプロジェクトが分かりません（.env に COLAB_PROJECT=...）"
    return True, ""


_tok = {"v": "", "t": 0.0}


def _token():
    """Google の鍵。作るのに毎回 2.3 秒かかり、起動のたびに8回作っていた。1時間使えるので30分は使い回す（2026-12-17）"""
    if not _tok["v"] or time.time() - _tok["t"] > 1800:
        _tok.update(v=_gcloud("auth", "application-default", "print-access-token"), t=time.time())
    return _tok["v"]


def call(tool, args):
    tok = _token()
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}})
    req = urllib.request.Request("https://colaboratory.googleapis.com/mcp", body.encode(), {
        "Authorization": "Bearer " + tok, "x-goog-user-project": _project(), "content-type": "application/json",
        "accept": "application/json, text/event-stream"})
    txt = urllib.request.urlopen(req, timeout=600).read().decode("utf-8")
    if not txt.lstrip().startswith("{"):  # SSE のときは最後の data: 行
        txt = [l[5:] for l in txt.splitlines() if l.startswith("data:")][-1]
    d = json.loads(txt)
    if "error" in d:
        raise RuntimeError(d["error"])
    r = d["result"]
    if r.get("isError"):
        raise RuntimeError(r["content"][0]["text"])
    return r.get("structuredContent") or json.loads(r["content"][0]["text"])


def _runtimes():
    try:
        return [r["name"].split("/")[-1] for r in call("list_runtimes", {}).get("runtimes", [])]
    except Exception:
        return []


def _upload(rid, local, remote, conn=None, made=None):
    c = conn or call("get_runtime", {"name": f"runtimes/{rid}"})["connectionInfo"]
    url, tok = c["url"].rstrip("/"), c["token"]
    parts = remote.split("/")
    for i in range(1, len(parts)):
        if made is not None:  # 同じフォルダは1回だけ作る
            if "/".join(parts[:i]) in made:
                continue
            made.add("/".join(parts[:i]))
        rq = urllib.request.Request(f"{url}/api/contents/{'/'.join(parts[:i])}", json.dumps({"type": "directory"}).encode(),
                                    {"X-Colab-Runtime-Proxy-Token": tok, "content-type": "application/json"}, method="PUT")
        try:
            urllib.request.urlopen(rq, timeout=60)
        except Exception:
            pass
    b = {"type": "file", "format": "base64", "content": base64.b64encode(open(local, "rb").read()).decode()}
    rq = urllib.request.Request(f"{url}/api/contents/{remote}", json.dumps(b).encode(),
                                {"X-Colab-Runtime-Proxy-Token": tok, "content-type": "application/json"}, method="PUT")
    urllib.request.urlopen(rq, timeout=300)


START_CODE = r'''
import os, shutil, subprocess
if not os.path.exists('/content/memorial-api'):
    subprocess.run('git clone -q https://github.com/kaeru510/memorial-api.git /content/memorial-api', shell=True, check=True)
for f in FILES:
    shutil.copy(f'/content/up/{f}', f'/content/memorial-api/{f}')
# librosa などの組み立て済みの結果（送ってあれば）。最初の口パクの準備が約30秒→数秒
if os.path.exists('/content/up/numba_cache.tgz'):
    subprocess.run('tar -xzf /content/up/numba_cache.tgz -C /', shell=True)
# 手元の顔の写し（送ってあれば）。colab_server.py が立ち上げと並べて開く
if os.path.exists('/content/up/avatar/avatar.json'):
    for f in os.listdir('/content/up/avatar'):
        shutil.copy(f'/content/up/avatar/{f}', '/content/avatar_boot.json' if f == 'avatar.json' else f'/content/{f}')
subprocess.run('pkill -f colab_server.py; pkill -f vc_service.py', shell=True)
# 大きな画像（1コマ 0.7MB）を片付けても OS にメモリが返らず、顔を替えるたびに約2GB ずつたまって
# メモリ不足で止められていた（2026-12-14）。大きなかたまりは毎回 OS から借りて返す
env = dict(os.environ, NTFY_TOPIC=TOPIC, TUNNEL_MODE='cloudflare', MALLOC_MMAP_THRESHOLD_='131072')
subprocess.Popen('nohup python3 /content/memorial-api/colab_server.py > /content/server.log 2>&1 &', shell=True, env=env)
print('started')
'''


def _start_worker(topic):
    try:
        state.update(state="starting", detail="GPU を借りています...")
        t0 = time.time()
        lap = lambda what: print(f"⏱️ Colab の起動: {what} {time.time() - t0:.0f}秒", flush=True)  # どこに時間がかかるか（2026-12-17）
        if RUNTIME_ID not in _runtimes():
            state["fresh_since"] = time.time()  # この時より前に届いた URL は返した GPU のもの
            for k in range(5):
                try:
                    call("create_runtime", {"runtimeId": RUNTIME_ID, "runtime": {"runtimeSpec": {
                        "accelerator": ACCEL, "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}}})
                    break
                except RuntimeError as e:
                    # 返したばかりだと Colab の片付けが終わっておらず断られる（2026-12-17、40秒後に断られ1分後は通った）。
                    # ほかのアプリが使っているときは待っても同じなので、すぐあきらめる
                    if "Precondition" not in str(e) or k == 4 or [r for r in _runtimes() if r != RUNTIME_ID]:
                        raise
                    state["detail"] = "GPU を借りています（前の GPU の片付けを待っています）..."
                    time.sleep(15)
            lap("GPU を借りた")
        state["runtime"] = RUNTIME_ID
        sid = call("create_session", {"parent": f"runtimes/{RUNTIME_ID}"})["name"]
        state["detail"] = "アプリの部品を送っています..."
        conn, made = call("get_runtime", {"name": f"runtimes/{RUNTIME_ID}"})["connectionInfo"], set()
        jobs = [(os.path.join(HERE, f), f"content/up/{f}") for f in COLAB_FILES]
        if os.path.exists(numba_cache_path()):
            jobs.append((numba_cache_path(), "content/up/numba_cache.tgz"))
        ad = _avatar_dir()
        if os.path.exists(os.path.join(ad, "avatar.json")) and os.path.exists(os.path.join(ad, "base_avatar_loop.mp4")):
            jobs += [(os.path.join(ad, f), f"content/up/avatar/{f}") for f in AVATAR_FILES if os.path.exists(os.path.join(ad, f))]
        # フォルダを先に作ってから、残りは同時に送る（1つずつだと9個で約14秒。2026-12-17）
        _upload(RUNTIME_ID, *jobs[0], conn, made)
        firsts = [j for j in jobs[1:] if j[1].startswith("content/up/avatar/")][:1]
        for j in firsts:
            _upload(RUNTIME_ID, *j, conn, made)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex:
            for fut in [ex.submit(_upload, RUNTIME_ID, l, r, conn, set(made)) for l, r in jobs[1:] if (l, r) not in firsts]:
                fut.result()
        lap("部品を送った")
        code = f"FILES = {COLAB_FILES!r}\nTOPIC = {topic!r}\n" + START_CODE
        r = call("execute_code", {"session": sid, "code": code, "executionId": str(uuid.uuid4())})
        if "started" not in (r.get("stdout") or ""):
            raise RuntimeError(r.get("stderr") or r.get("executionError") or "起動の命令が通りませんでした")
        lap("部品を送って本体を起動した")
        state.update(state="started", detail="起動しました。準備（モデルの読み込み）に5〜10分かかります", started_at=time.time(),
                     session=sid)
        _keepalive_start()
    except Exception as e:
        others = [r for r in _runtimes() if r != RUNTIME_ID] if "Precondition" in str(e) else []
        if others:  # GPU は同時に1台だけ借りられる（2026-12-17、おじいちゃんのアプリが使っている間は借りられなかった）
            state.update(state="error", detail=f"ほかのアプリが GPU を使っています（{'・'.join(others)}）。そちらが止まると使えます")
        else:
            state.update(state="error", detail=f"起動に失敗: {e}")


_ka = {"thread": None}


def _keepalive():
    """何もしないで放っておくと Colab に GPU を取り上げられる（2026-12-12、起動から約50分で消えた）。
    アプリが動いている間、5分おきに小さな命令を送って、使っていることを知らせる"""
    while state.get("runtime") and state["state"] == "started":
        time.sleep(300)
        try:
            call("execute_code", {"session": state["session"], "code": "1", "executionId": str(uuid.uuid4())})
        except Exception as e:
            print(f"ℹ️ Colab への知らせに失敗: {e}", flush=True)


def _keepalive_start():
    if not (_ka["thread"] and _ka["thread"].is_alive()):
        _ka["thread"] = threading.Thread(target=_keepalive, daemon=True)
        _ka["thread"].start()


def start(topic):
    with _lock:
        if state["state"] == "starting":
            return state
        ok, why = ready()
        if not ok:
            state.update(state="error", detail=why)
            return state
        if not topic:
            state.update(state="error", detail=".env に NTFY_TOPIC がありません")
            return state
        state.update(state="starting", detail="準備中...")
        threading.Thread(target=_start_worker, args=(topic,), daemon=True).start()
        return state


def stop():
    """GPU を返す（借りっぱなしだと Colab の使える時間が減る）"""
    try:
        if RUNTIME_ID in _runtimes():
            call("delete_runtime", {"name": f"runtimes/{RUNTIME_ID}"})
        state.update(state="idle", detail="止めました", runtime=None)
    except Exception as e:
        state.update(state="error", detail=f"止められませんでした: {e}")
    return state


_status_t = [0.0]


def _server_running(sid):
    try:
        r = call("execute_code", {"session": sid, "executionId": str(uuid.uuid4()),
                                  # [c] で、問い合わせの sh 自身に当たらないように
                                  "code": "import subprocess;print('RUNNING' if subprocess.run('pgrep -f \"[c]olab_server.py\"',shell=True,capture_output=True).stdout.strip() else 'NONE')"})
        return "RUNNING" in (r.get("stdout") or "")
    except Exception:
        return True  # 分からないときは動いている扱い（起動し直して会話を止めないように）


def status():
    """借りている GPU があるか（1分おきにだけ問い合わせる）"""
    if state["state"] != "starting" and time.time() - _status_t[0] > 60 and ready()[0]:
        _status_t[0] = time.time()
        try:
            names = [r["name"].split("/")[-1] for r in call("list_runtimes", {}).get("runtimes", [])]
        except Exception:
            return state  # 問い合わせに失敗したときは今の表示のまま
        if RUNTIME_ID in names:
            state["runtime"] = RUNTIME_ID
            if not state.get("session"):  # アプリを起動し直したとき。知らせ（keepalive）を続ける
                try:
                    state["session"] = call("create_session", {"parent": f"runtimes/{RUNTIME_ID}"})["name"]
                except Exception:
                    pass
            if state["state"] in ("idle", "error") and state.get("session"):
                # GPU は借りてあっても、アプリの本体が動いているとは限らない（借りた直後にアプリを起動し直すと
                # 本体を起動する前で止まる。2026-12-13 の試験で起きた）。動いていなければ起動のボタンで起動し直せるようにする
                if _server_running(state["session"]):
                    state.update(state="started", detail="動いています")
                else:
                    state.update(state="idle", detail="GPU は借りてありますが、アプリの本体が動いていません。起動を押してください")
            if state.get("session"):
                _keepalive_start()
        elif state["state"] == "started":
            state.update(state="idle", detail="止まっています（Colab の時間切れなど）", runtime=None)
    return state
