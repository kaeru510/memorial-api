"""
brain.py - アバターの「脳」：人格と、家族ごとの会話の記憶

  人格   : 質問への回答（brain/persona.json）から Gemini への人物設定を作る。
           回答を差し替えれば別の人物（例: おじいちゃん）になる。
  家族   : 話しかける人ごとに 名前・続柄・人格側からの呼び方 を登録（brain/people.json）。
  記憶   : 会話を家族ごとに保存し（brain/logs/{id}.jsonl）、数往復ごとに
           「その人について分かったこと」と「最近の会話の要約」を自動で更新して次の会話に使う。

brain/ は実在の人物の個人情報なので Git では管理しない（.gitignore 済み）。
"""
import json
import os
import re
import threading
import time
import uuid as _uuid

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import paths
BRAIN_DIR = os.path.join(paths.DATA, "brain")
PERSONA_PATH = os.path.join(BRAIN_DIR, "persona.json")
PEOPLE_PATH = os.path.join(BRAIN_DIR, "people.json")
LOG_DIR = os.path.join(BRAIN_DIR, "logs")
HISTORY_DIR = os.path.join(BRAIN_DIR, "persona_history")  # 人物設定の前の版（1つ前に戻すため）
HISTORY_KEEP = 30
SHARED_MEMORY_PATH = os.path.join(BRAIN_DIR, "shared_memory.json")  # ホームで見せてもらったもの（話している人を選んでいないとき）
MAX_SHARED_MEMORY = 40
GUEST_ID = "guest"
MEMORY_UPDATE_EVERY = 4      # 何往復ごとに記憶を更新するか
MAX_FACTS = 40
RECENT_TURNS_IN_HISTORY = 12  # 起動し直したときに会話の流れとして読み込む直近の発言数
GUEST_HISTORY_SEC = 30 * 60   # ゲストの会話は、この時間内のものだけを流れに使う

_lock = threading.Lock()
version = {"n": 0}  # 人格・記憶が変わったら増やす（会話セッションを作り直す合図）

# 質問は家族が答える（本人でなくてよい）。全部答えなくてよく、答えた分だけ人物設定が詳しくなる。
# type: scale = 1〜5 で選ぶ（lo が 1、hi が 5 の意味）、text = 書いて答える。weight = 充実度のメーターでの重み
# （その人らしさに効く質問ほど重い。2026-12-04 山田さんと決めた基本の質問）
PERSONA_SECTIONS = [
    {"id": "core", "label": "その人らしさの芯", "lead": "できればここは全部答えてください"},
    {"id": "style", "label": "話し方・態度", "lead": "近いと思う数字を選んでください（分からなければ空のまま）"},
    {"id": "scene", "label": "こんなとき何と言う？", "lead": "短くてよいので、言いそうな言葉をそのまま書いてください"},
    {"id": "life", "label": "人生・好きなもの", "lead": "分かる範囲で（任意）"},
]
_S = lambda i, label, lo, hi: {"id": i, "section": "style", "type": "scale", "label": label, "lo": lo, "hi": hi, "weight": 1}
_T = lambda i, sec, label, ph, w=1, ml=True: {"id": i, "section": sec, "type": "text", "label": label, "placeholder": ph,
                                              "weight": w, "multiline": ml}
PERSONA_QUESTIONS = [
    _T("name", "core", "名前（呼ばれ方も）", "例: 山田 太郎（みんなからは たろうさん と呼ばれる）", 2, False),
    _T("first_person", "core", "一人称", "例: わし", 3, False),
    _T("catchphrases", "core", "口癖・よく言う言葉", "例: まあ、ええら / なんとかなるで", 3),
    _T("dialect", "core", "方言・語尾の特徴", "例: 遠州弁。〜だら、〜だで", 3),
    _T("call_names", "core", "家族それぞれの呼び方", "例: 孫のゆうせい → ゆうちゃん、娘の花子 → はな", 2),
    _T("examples", "core", "言いそうなセリフ（3つほど）", "例: おう、よう来たな / ちゃんと飯食っとるか？", 3),
    _S("talkative", "よくしゃべるか", "無口", "おしゃべり"),
    _S("jokes", "冗談・ダジャレを言うか", "言わない", "よく言う"),
    _S("long_talk", "話が長い・脱線するか", "短く済ませる", "長い・脱線する"),
    _S("old_stories", "昔の話をするか", "しない", "よくする"),
    _S("advice", "説教・アドバイスをしがちか", "しない", "よくする"),
    _S("sweet", "話しかける人（孫など）に甘いか", "厳しい", "甘い"),
    _S("expressive", "気持ちが声や顔に出るか", "出ない", "すぐ出る"),
    _S("asks_back", "相手に質問を返すか", "返さない", "よく聞いてくる"),
    _S("stubborn", "頑固か", "柔らかい", "頑固"),
    _S("polite", "話し方のていねいさ", "くだけている", "ていねい"),
    _T("scene_bad_test", "scene", "孫が「テストで悪い点だった」と言ったら", "例: なに、気にすんな。次がんばりゃええ", 2),
    _T("scene_long_time", "scene", "「久しぶり、元気？」と言われたら", "例: おう、元気元気。おまえこそ痩せたんじゃないか", 2),
    _T("scene_praised", "scene", "ほめられたら", "例: よせやい、照れるがね", 2),
    _T("scene_worry", "scene", "悩みを相談されたら", "例: まあ座れ。ゆっくり話してみ", 2),
    _T("scene_bye", "scene", "別れぎわ・電話を切るとき", "例: 気をつけて帰れよ。またおいで", 2),
    _T("profile", "life", "年齢・生まれ・住んでいる所", "例: 1940年生まれ、静岡県出身。ずっと浜松で暮らしている", 1, False),
    _T("personality", "life", "性格（ひとことで）", "例: 穏やかで世話好き、でも頑固なところもある"),
    _T("likes", "life", "好きなこと・趣味・好きな食べ物", "例: 釣り、相撲を見ること、うなぎ"),
    _T("values", "life", "大切にしていること・よく言う教え", "例: 人には親切にしろ、と よく言っている"),
    _T("history", "life", "人生の主な出来事・仕事・思い出", "例: 40年 大工をしていた。若いころ東京で修行した"),
    _T("family", "life", "家族のこと（誰がいるか、関係）", "例: 妻の花子、娘が二人、孫が三人"),
]
_QMAP = {q["id"]: q for q in PERSONA_QUESTIONS}


def _read(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _bump():
    version["n"] += 1


# ----------------------------------------------------------------------------
# 人格
# ----------------------------------------------------------------------------
def _answered(v):
    return v not in (None, "", 0) and str(v).strip() != ""


def get_persona():
    data = _read(PERSONA_PATH, {"answers": {}, "prompt": "", "updated": None})
    # 前の形（答えた人の区別なし）の回答は「（名前なし）」の回答として扱う
    data.setdefault("responses", {})
    if data.get("answers") and not data["responses"]:
        data["responses"]["（名前なし）"] = {"name": "（名前なし）", "relation": "", "answers": data["answers"], "updated": data.get("updated")}
    return data


def completeness(responses):
    """充実度: 種類ごとに、誰か1人でも答えた質問の重みの割合（0〜100）"""
    done = {q["id"] for r in responses.values() for q in PERSONA_QUESTIONS if _answered(r.get("answers", {}).get(q["id"]))}
    out = {}
    for s in PERSONA_SECTIONS:
        qs = [q for q in PERSONA_QUESTIONS if q["section"] == s["id"]]
        out[s["id"]] = round(100 * sum(q["weight"] for q in qs if q["id"] in done) / sum(q["weight"] for q in qs))
    allw = sum(q["weight"] for q in PERSONA_QUESTIONS)
    out["all"] = round(100 * sum(q["weight"] for q in PERSONA_QUESTIONS if q["id"] in done) / allw)
    return out


def _format_answer(q, v):
    if q["type"] == "scale":
        return f"{int(v)}/5（1={q['lo']}、5={q['hi']}）"
    return str(v).strip()


def build_persona_prompt(client, model, responses, extra=""):
    """家族の回答から人物設定の文章を Gemini に作らせる（回答にない事実は作らせない）。
    extra = AI の追加の質問への答えと、セリフの判定（_extra_text）"""
    blocks = []
    for r in responses.values():
        a = r.get("answers", {})
        lines = [f"- {q['label']}: {_format_answer(q, a[q['id']])}" for q in PERSONA_QUESTIONS if _answered(a.get(q["id"]))]
        if lines:
            who = r.get("name") or "（名前なし）"
            blocks.append(f"■ 答えた人: {who}{'（' + r['relation'] + '）' if r.get('relation') else ''}\n" + "\n".join(lines))
    instruction = (
        "以下はある実在の人物について、その家族が答えた質問と回答です（家族ごとに分けてあります）。"
        "この人物になりきって会話するための人物設定を作ってください。\n"
        "条件:\n"
        "・回答に書かれていない事実（経歴・家族・出来事）は作らない。未回答の項目は書かない\n"
        "・1〜5の数字の回答は、数字ではなく話し方・態度の特徴として言葉で書く（例: 冗談 5/5 → よく冗談を言う）\n"
        "・家族で答えが違うときは、両方を残す（例: 孫には甘いが、娘には厳しい）\n"
        "・一人称、話し方（方言・語尾）、口癖、性格、価値観、好きなもの、人生の背景、家族、場面ごとの言い方の例を含める\n"
        "・家族が直した本当の言い方がある場合は、それを最も重く見て、話し方の例にそのまま入れる\n"
        "・家族からの直しの指示があれば、それに合う設定にする（話し方を変える指示なら、話し方の例もそれに合わせる）\n"
        "・家族が入れた資料から分かったことは事実として使ってよい。資料にある本人の文は、話し方の例にそのまま入れる\n"
        "・情報がない項目は、項目ごと書かない（「指定がないため〜」「〜は不明」のような説明は書かない）\n"
        "・セリフの判定の場面は AI が想像したもので、場面に出てくる人物や出来事は事実として扱わない（話し方の手がかりにだけ使う）\n"
        "・場面ごとの言い方の例は、家族が書いた・直した・⭕にしたセリフだけを使い、新しく作らない\n"
        "・箇条書きで、400〜900字程度。前置きや説明文は不要で、設定だけを書く\n\n"
        + "\n\n".join(blocks) + ("\n\n" + extra if extra else "")
    )
    from google.genai import types
    res = client.models.generate_content(model=model, contents=instruction,
                                         config=types.GenerateContentConfig(temperature=0.3, max_output_tokens=1500))
    return (res.text or "").strip()


def _extra_text(data):
    """AI の追加の質問への答えと、セリフの判定（⭕❌・直し）を人物設定づくりに渡す形にする"""
    parts = []
    ex = [e for e in data.get("extra", []) if (e.get("a") or "").strip()]
    if ex:
        parts.append("■ 追加の質問への家族の答え\n" + "\n".join(
            f"- {e['q']}: {e['a'].strip()}（{e.get('respondent') or '家族'}）" for e in ex))
    fb = data.get("feedback", [])
    good = [f for f in fb if f.get("ok")]
    fixed = [f for f in fb if not f.get("ok") and (f.get("correction") or "").strip()]
    bad = [f for f in fb if not f.get("ok") and not (f.get("correction") or "").strip()]
    if good:
        parts.append("■ 家族が「この人らしい」と判定したセリフ\n" + "\n".join(f"- {f['scene']} → {f['line']}" for f in good))
    if fixed:
        parts.append("■ 家族が直した本当の言い方（最も大事な手がかり）\n" + "\n".join(
            f"- {f['scene']} → 本当は: {f['correction'].strip()}（AI の案「{f['line']}」は違う）" for f in fixed))
    if bad:
        parts.append("■ 家族が「この人らしくない」と判定したセリフ（こうは言わない）\n" + "\n".join(f"- {f['scene']} → {f['line']}" for f in bad))
    mats = data.get("materials", [])
    if mats:
        parts.append("■ 家族が入れた資料（手紙・メモ・写真など）から分かったこと\n" + "\n".join(
            f"- [{m['source']}] {x}" for m in mats for x in m.get("facts", [])))
    adj = data.get("adjustments", [])
    if adj:
        parts.append("■ 家族からの直しの指示（新しいものほど優先。答えと食い違うときは指示に従う）\n" + "\n".join(
            f"- {a['text']}（{a.get('respondent') or '家族'}）" for a in adj))
    return "\n\n".join(parts)


def _rebuild(client, model, data, prompt_override=None):
    prompt = prompt_override.strip() if prompt_override else build_persona_prompt(client, model, data["responses"], _extra_text(data))
    merged = {}
    for r in data["responses"].values():  # 前の形との互換用（後から答えた人の答えを優先）
        merged.update({k: v for k, v in r["answers"].items() if _answered(v)})
    data.update(answers=merged, prompt=prompt, updated=time.strftime("%Y-%m-%d %H:%M"))
    with _lock:
        _save_history()
        _write(PERSONA_PATH, data)
        _bump()
    return {**data, "completeness": completeness(data["responses"])}


def _save_history():
    """今の人物設定を前の版として残す（_lock の中で呼ぶ）"""
    if not os.path.exists(PERSONA_PATH):
        return
    os.makedirs(HISTORY_DIR, exist_ok=True)
    import shutil
    shutil.copy(PERSONA_PATH, os.path.join(HISTORY_DIR, time.strftime("%Y%m%d_%H%M%S") + f"_{_uuid.uuid4().hex[:4]}.json"))
    old = sorted(os.listdir(HISTORY_DIR))
    for n in old[:-HISTORY_KEEP]:
        os.remove(os.path.join(HISTORY_DIR, n))


def history_count():
    return len(os.listdir(HISTORY_DIR)) if os.path.isdir(HISTORY_DIR) else 0


def latest_history_stamp():
    """一番新しい前の版の時刻（"YYYYmmdd_HHMMSS"）。↶ で顔・声と新しさを比べるため"""
    names = sorted(os.listdir(HISTORY_DIR)) if os.path.isdir(HISTORY_DIR) else []
    return names[-1][:15] if names else None


def drop_history_since(t):
    """t より後に作った前の版を消す（学習画面の 戻る で人柄を入る前に戻したので、その間の版は ↶ に出さない）"""
    with _lock:
        if not os.path.isdir(HISTORY_DIR):
            return 0
        gone = [n for n in os.listdir(HISTORY_DIR) if n[:15] >= t]
        for n in gone:
            os.remove(os.path.join(HISTORY_DIR, n))
        return len(gone)


def undo():
    """人物設定を1つ前の版に戻す。戻せたら新しい設定、前の版がなければ None"""
    with _lock:
        if not history_count():
            return None
        last = sorted(os.listdir(HISTORY_DIR))[-1]
        os.replace(os.path.join(HISTORY_DIR, last), PERSONA_PATH)
        _bump()
    data = get_persona()
    return {**data, "completeness": completeness(data["responses"])}


def reset_persona():
    """新しく作る（2026-12-15 学習画面）: 人柄を空にする。今の人柄は前の版に残す"""
    with _lock:
        _save_history()
        _write(PERSONA_PATH, {"answers": {}, "prompt": "", "updated": None})
        _bump()


def persona_bytes():
    """今の人柄のファイルの中身（学習画面の控えと比べるため）。なければ None"""
    try:
        with open(PERSONA_PATH, "rb") as f:
            return f.read()
    except OSError:
        return None


def restore_persona(content):
    """学習画面の 戻る: 控えた人柄に戻す（content が None なら空の人柄）。今の人柄は前の版に残す"""
    with _lock:
        _save_history()
        if content is None:
            _write(PERSONA_PATH, {"answers": {}, "prompt": "", "updated": None})
        else:
            with open(PERSONA_PATH, "wb") as f:
                f.write(content)
        _bump()


def _overlap(a, b):
    """a の2文字の組のうち、b にもあるものの割合（言い換えた重複を見分ける）"""
    pa = {a[i:i + 2] for i in range(len(a) - 1)}
    pb = {b[i:i + 2] for i in range(len(b) - 1)}
    return len(pa & pb) / len(pa) if pa else 1.0


def add_material(client, model, name, mime, content, note="", respondent="", relation=""):
    """家族が入れた資料（文章・PDF・写真）から、その人らしさが分かることを取り出して人物設定に足す。
    取り出したこと（facts）も返す（何が足されたかを画面に見せるため）"""
    from google.genai import types
    instruction = (
        "以下はある実在の人物について、その家族が入れた資料です（手紙・メモ・日記・写真など）。"
        "この人物になりきって会話する AI のために、資料から分かることを短い箇条書きで取り出してください。\n"
        "条件:\n"
        "・その人の経歴・出来事・好きなもの・人間関係・価値観・口癖や言い回し・話し方の特徴を取り出す\n"
        "・資料に書かれている・写っていることだけ。推測で事実を作らない（写真なら、写っているものと家族の説明から分かることだけ）\n"
        "・本人の言葉がそのまま書いてあれば、言い回しとして「」付きでそのまま残す\n"
        "・本人が書いた文章（手紙・日記など）なら、話し方の特徴を必ず取り出す: 一人称、方言・語尾（例: 語尾が「〜とる」「〜ぞ」）、"
        "相手の呼び方、よく使う言い回し。さらに、その人らしい文を2〜3個「本人の文: 「…」」の形でそのまま残す\n"
        "・1項目は60字以内、最大15項目。「〜は分からない」「〜は含まれていない」のような説明は書かない\n"
        '・出力は JSON の配列（文字列の配列）\n'
        + (f"\n家族の説明: {note}\n" if note else "")
    )
    if mime.startswith("image/"):
        instruction = (
            "以下はある実在の人物について、その家族が入れた思い出の写真と、家族の説明です。"
            "この人物になりきって会話する AI のために、思い出として話せることを短い箇条書きで取り出してください。\n"
            "条件:\n"
            "・家族の説明はそのまま別に残すので、説明に書かれていることは繰り返さない（言い換えもしない）\n"
            "・写真からは、その人の暮らし・趣味・好きなもの・一緒にいる人・場所・出来事が分かることだけを足す\n"
            "・服の色・背景の色・表情のような、思い出話に使えない見た目のことは書かない\n"
            "・写っていない・説明にないことは作らない。「〜は分からない」のような説明は書かない\n"
            "・1項目は60字以内、最大8項目。分かることがなければ空の配列\n"
            "・出力は JSON の配列（文字列の配列）\n"
            + (f"\n家族の説明: {note}\n" if note else "")
        )
    if mime.startswith("text/"):
        parts = [instruction + "\n【資料】\n" + content.decode("utf-8", errors="replace")[:30000]]
    else:
        parts = [types.Part.from_bytes(data=content, mime_type=mime), instruction]
    res = client.models.generate_content(model=model, contents=parts, config=types.GenerateContentConfig(
        temperature=0.2, max_output_tokens=1500, response_mime_type="application/json"))
    facts = [str(x).strip() for x in json.loads(res.text or "[]") if str(x).strip()][:15]
    if mime.startswith("image/") and note.strip():  # 家族の説明は家族が書いた事実なので、AI に任せずそのまま入れる
        facts = [f"写真の思い出: {note.strip()[:200]}"] + [f for f in facts if _overlap(f, note) < 0.5]
    if not facts:
        raise ValueError("写真だけでは分かることがありませんでした。いつ・どこで・誰と、などの説明を付けてください"
                         if mime.startswith("image/") else "資料から、その人について分かることが見つかりませんでした")
    data = get_persona()
    data.setdefault("materials", []).append({"source": name, "note": note, "facts": facts, "respondent": respondent,
                                             "relation": relation, "time": time.strftime("%Y-%m-%d %H:%M")})
    return {**_rebuild(client, model, data), "added": facts}


def shared_memory():
    return _read(SHARED_MEMORY_PATH, [])


def add_memory_material(client, model, name, mime, content, note="", pid=""):
    """ホームで渡した写真・資料を思い出として覚える（2026-12-15）。姿・声・人柄は変えない。
    話している人を選んでいればその人の記憶に、選んでいなければみんなの思い出に、誰が見せたかを付けて残す"""
    from google.genai import types
    person = list_people().get(pid) if pid and pid != GUEST_ID else None
    who = person.get("name", "") if person else ""
    instruction = (
        "あなたはある人物になりきって会話する AI の記録係です。いま話している相手が、次の" +
        ("写真" if mime.startswith("image/") else "資料") + "を見せてくれました。\n"
        "あとで会話の中で思い出せるように、見せてもらったものを短い箇条書きで記録してください。\n"
        "条件:\n"
        "・「〜を見せてくれた」「〜と話していた」のように、見せてもらった出来事として書く\n"
        "・写っているもの・書いてあることと、相手の説明から分かることだけ。推測で事実を作らない\n"
        "・服の色や背景のような、話題にならない見た目のことは書かない\n"
        "・1項目は60字以内、最大5項目\n"
        "・出力は JSON の配列（文字列の配列）\n"
        + (f"\n相手の説明: {note}\n" if note else "")
    )
    if mime.startswith("text/"):
        parts = [instruction + "\n【資料】\n" + content.decode("utf-8", errors="replace")[:20000]]
    else:
        parts = [types.Part.from_bytes(data=content, mime_type=mime), instruction]
    res = client.models.generate_content(model=model, contents=parts, config=types.GenerateContentConfig(
        temperature=0.2, max_output_tokens=800, response_mime_type="application/json"))
    facts = [str(x).strip() for x in json.loads(res.text or "[]") if str(x).strip()][:5]
    if note.strip():
        facts = [f"見せてくれたもの（{name}）: {note.strip()[:200]}"] + [f for f in facts if _overlap(f, note) < 0.5]
    if not facts:
        raise ValueError("見せてもらったものから、覚えておけることが見つかりませんでした。説明を付けてください")
    now = time.strftime("%Y-%m-%d %H:%M")
    if person:
        with _lock:
            people = list_people()
            if pid in people:
                people[pid]["facts"] = (people[pid].get("facts", []) + [f"{now[:10]} {f}" for f in facts])[-MAX_FACTS:]
                _write(PEOPLE_PATH, people)
                _bump()
    else:
        mem = shared_memory() + [{"who": who, "text": f, "source": name, "time": now} for f in facts]
        with _lock:
            _write(SHARED_MEMORY_PATH, mem[-MAX_SHARED_MEMORY:])
            _bump()
    return facts


def adjust(client, model, text, respondent="", relation=""):
    """家族の言葉での直し（例: もっとくだけた話し方に）を残して人物設定を作り直す"""
    data = get_persona()
    data.setdefault("adjustments", []).append({"text": text.strip(), "respondent": respondent, "relation": relation,
                                               "time": time.strftime("%Y-%m-%d %H:%M")})
    return _rebuild(client, model, data)


def save_persona(client, model, answers, prompt_override=None, respondent="", relation=""):
    """respondent（答えた家族の名前）ごとに回答を残し、全員の回答から人物設定を作る"""
    data = get_persona()
    key = (respondent or "").strip() or "（名前なし）"
    data["responses"][key] = {"name": key, "relation": (relation or "").strip(),
                              "answers": {k: v for k, v in answers.items() if k in _QMAP}, "updated": time.strftime("%Y-%m-%d %H:%M")}
    return _rebuild(client, model, data, prompt_override)


# ----------------------------------------------------------------------------
# AI が答えから追加の質問を考える ／ この人らしいセリフを作って家族に判定してもらう
# ----------------------------------------------------------------------------
_AVOID = "病気・けが・お金・亡くなった人・離婚や争いごと・政治や宗教のような、家族が答えにくい話題は聞かない"


def _ask_json(client, model, instruction, max_tokens=1200):
    from google.genai import types
    res = client.models.generate_content(model=model, contents=instruction, config=types.GenerateContentConfig(
        temperature=0.7, max_output_tokens=max_tokens, response_mime_type="application/json"))
    return json.loads(res.text or "[]")


def _known(data):
    lines = []
    for r in data["responses"].values():
        a = r.get("answers", {})
        lines += [f"- {q['label']}: {_format_answer(q, a[q['id']])}" for q in PERSONA_QUESTIONS if _answered(a.get(q["id"]))]
    return "\n".join(lines) + ("\n\n" + _extra_text(data) if _extra_text(data) else "")


def ai_followups(client, model, n=5, self_mode=False):
    """今の答えを読んで、この人らしく話すためにまだ足りない情報を聞く質問を n 個作る。
    self_mode: 本人が自分のことを答える（2026-12-15 学習画面の 自分を残す）。質問は本人に「あなたは〜」と聞く"""
    data = get_persona()
    asked = [q["label"] for q in PERSONA_QUESTIONS] + [e["q"] for e in data.get("extra", [])]
    if self_mode:
        instruction = (
            "ある人が、自分自身を AI として残そうとしています。AI はこの人になりきって家族と話します。以下はこれまでに分かったこの人の情報です。\n"
            f"この人らしい話し方・考え方・反応を再現するために、本人に聞く質問を {n} 個作ってください。\n"
            "条件:\n"
            "・本人に「あなたは〜」と直接聞く、話して答えやすい具体的で短い質問にする（はい/いいえで終わらない）\n"
            "・思い出話を引き出す質問を半分以上にする（話している声・表情も残すので、長く話せる質問がよい）\n"
            "・話し方（言い回し、相づち、笑い方、怒り方、ほめ方）が分かる質問を必ず含める\n"
            "・答えにくい話題（病気・お金・争いごとなど）は聞かない\n"
            "・すでに聞いた質問と同じことは聞かない\n"
            '・出力は JSON の配列で、各要素は {"q": 質問, "why": この質問で何が分かるか（20字以内）}\n\n'
            f"【すでに聞いた質問】\n" + "\n".join(f"- {a}" for a in asked) + f"\n\n【分かっている情報】\n{_known(data) or '（まだ何もない）'}"
        )
        items = _ask_json(client, model, instruction)
        return [{"q": str(i.get("q", "")).strip(), "why": str(i.get("why", "")).strip()} for i in items if i.get("q")][:n]
    instruction = (
        "ある実在の人物になりきって家族と会話する AI を作っています。以下は家族が答えたその人物の情報です。\n"
        f"その人らしい話し方・考え方・反応を再現するために、まだ足りない情報を聞く質問を {n} 個作ってください。\n"
        "条件:\n"
        "・家族が答えやすい、具体的で短い質問にする（はい/いいえで終わらない）\n"
        "・答えに出てきたこと（仕事、趣味、家族など）を掘り下げる質問を半分以上にする\n"
        "・話し方（言い回し、相づち、笑い方、怒り方、ほめ方）が分かる質問を必ず含める\n"
        f"・{_AVOID}\n"
        "・すでに聞いた質問と同じことは聞かない\n"
        '・出力は JSON の配列で、各要素は {"q": 質問, "why": この質問で何が分かるか（20字以内）}\n\n'
        f"【すでに聞いた質問】\n" + "\n".join(f"- {a}" for a in asked) + f"\n\n【分かっている情報】\n{_known(data) or '（まだ何もない）'}"
    )
    items = _ask_json(client, model, instruction)
    return [{"q": str(i.get("q", "")).strip(), "why": str(i.get("why", "")).strip()} for i in items if i.get("q")][:n]


def add_extra(client, model, items, respondent="", relation=""):
    """追加の質問への答え（items = [{q, a}]）を残して人物設定を作り直す"""
    data = get_persona()
    data.setdefault("extra", [])
    for it in items:
        if (it.get("a") or "").strip():
            data["extra"].append({"q": it["q"], "a": it["a"].strip(), "respondent": respondent, "relation": relation,
                                  "time": time.strftime("%Y-%m-%d %H:%M")})
    return _rebuild(client, model, data)


def ai_lines(client, model, n=3):
    """今の人物設定から「この人ならこう言いそう」というセリフを n 個作る（家族に ⭕❌ で判定してもらう）"""
    data = get_persona()
    judged = [f["scene"] for f in data.get("feedback", [])]
    instruction = (
        "以下の人物設定の人になりきってください。家族が話しかけてくるいろいろな場面を想像し、"
        f"その人が実際に言いそうな返事を {n} 個作ってください。\n"
        "条件:\n"
        "・場面は日常のよくあるもの（あいさつ、報告、相談、雑談、ほめられた、心配された など）から、毎回ちがう種類を選ぶ\n"
        "・返事は話し言葉で1〜2文。一人称・方言・口癖など、設定にある特徴を使う\n"
        "・設定にない事実（経歴・出来事）は作らない。話しかける人は設定に出てくる家族だけにし、"
        "いなければ「家族」とだけ書く（息子・嫁などを勝手に作らない）\n"
        "・相手の呼び方は設定にある呼び方を使う。分からなければ名前で呼ばない（本人のあだ名で相手を呼ばない）\n"
        f"・{_AVOID}\n"
        "・すでに判定してもらった場面と同じものは作らない\n"
        '・出力は JSON の配列で、各要素は {"scene": 家族が言ったこと（例: 孫「テストで100点とったよ」）, "line": その人の返事}\n\n'
        f"【人物設定】\n{data.get('prompt') or _known(data) or '（まだない）'}\n\n【すでに判定した場面】\n" + ("\n".join(judged) or "なし")
    )
    items = _ask_json(client, model, instruction)
    return [{"scene": str(i.get("scene", "")).strip(), "line": str(i.get("line", "")).strip()} for i in items if i.get("line")][:n]


def add_feedback(client, model, items, respondent="", relation=""):
    """セリフの判定（items = [{scene, line, ok, correction}]）を残して人物設定を作り直す"""
    data = get_persona()
    data.setdefault("feedback", [])
    for it in items:
        if it.get("ok") is None:
            continue
        data["feedback"].append({"scene": it["scene"], "line": it["line"], "ok": bool(it["ok"]),
                                 "correction": (it.get("correction") or "").strip(), "respondent": respondent,
                                 "relation": relation, "time": time.strftime("%Y-%m-%d %H:%M")})
    return _rebuild(client, model, data)


# ----------------------------------------------------------------------------
# 家族（話しかける人）
# ----------------------------------------------------------------------------
def list_people():
    return _read(PEOPLE_PATH, {})


# people.json を書き換えるところは、読むところから _lock の中で（顔・声・記憶を別々のスレッドが足すので、
# 読んでから書くまでの間にほかの書き換えが入ると、その分が消える。2026-12-16）
def upsert_person(person):
    with _lock:
        people = list_people()
        pid = person.get("id") or _uuid.uuid4().hex[:8]
        cur = people.get(pid, {"facts": [], "summary": "", "turns_since_update": 0})
        for key in ("name", "relation", "call_name", "notes"):
            if key in person:
                cur[key] = (person.get(key) or "").strip()
        people[pid] = cur
        _write(PEOPLE_PATH, people)
        _bump()
    return pid, cur


def remember_face(pid, feat):
    """カメラで見た顔の特徴をその人に足す（face_id.add_face。写真は残さない）。2026-12-16"""
    import face_id
    with _lock:
        people = list_people()
        if pid not in people or not face_id.add_face(people[pid], feat):
            return False
        _write(PEOPLE_PATH, people)
    return True


def remember_voice(pid, feat):
    """声で話すの1言の声の特徴をその人に足す（voice_id.add_voice。録音は残さない）。2026-12-16"""
    import voice_id
    with _lock:
        people = list_people()
        if pid not in people or not voice_id.add_voice(people[pid], feat):
            return False
        _write(PEOPLE_PATH, people)
    return True


def find_person_by_name(name):
    """名前か呼び方が同じ家族の id（初めて見た顔が、もう登録してある家族だったとき）"""
    n = (name or "").replace(" ", "").replace("　", "")
    if not n:
        return None
    for pid, p in list_people().items():
        for key in ("name", "call_name"):
            v = (p.get(key) or "").replace(" ", "").replace("　", "")
            if v and (v == n or (min(len(v), len(n)) >= 2 and (v.endswith(n) or n.endswith(v)))):  # 山田勇成 と 勇成
                return pid
    return None


def delete_person(pid):
    with _lock:
        people = list_people()
        people.pop(pid, None)
        _write(PEOPLE_PATH, people)
        _bump()


def reset_memory(pid):
    with _lock:
        people = list_people()
        if pid in people:
            people[pid].update(facts=[], summary="", turns_since_update=0)
            _write(PEOPLE_PATH, people)
    path = os.path.join(LOG_DIR, f"{pid}.jsonl")
    if os.path.exists(path):
        os.replace(path, path + f".reset{int(time.time())}")
    with _lock:
        _bump()


# ----------------------------------------------------------------------------
# 会話のシステム指示
# ----------------------------------------------------------------------------
def build_system_instruction(base_rules, pid):
    persona = get_persona()
    person = list_people().get(pid)
    parts = []
    if persona.get("prompt"):
        parts.append("あなたは次の人物です。この人物として、その人らしい口調・一人称・口癖で話してください。\n"
                     "人物設定にないことを聞かれたら、無理に作らず、その人らしくぼかして答えてください。\n"
                     "口癖や決まり文句は毎回使わず、ときどき（数回に1回程度）自然に混ぜる程度にしてください。\n"
                     f"【人物設定】\n{persona['prompt']}")
    else:
        parts.append("あなたは親しみやすい話し相手です。友達のように明るく親しみやすい口調で話してください。")
    if person:
        who = f"{person.get('name', '')}（あなたから見て {person.get('relation') or '関係不明'}）"
        call = person.get("call_name") or person.get("name", "")
        parts.append(f"【今話している相手】{who}。相手のことは {call} と呼んでください。"
                     + (f"\n補足: {person['notes']}" if person.get("notes") else ""))
        if person.get("facts"):
            parts.append("【この相手について覚えていること】\n" + "\n".join(f"・{x}" for x in person["facts"]))
        if person.get("summary"):
            parts.append(f"【この相手と最近話したこと】\n{person['summary']}")
        parts.append("覚えていることは、会話の流れに合うときだけ自然に話題にしてください。毎回持ち出す必要はありません。")
    else:
        parts.append("【今話している相手】名前の分からない来客です。")
    shared = shared_memory()
    if shared:
        parts.append("【見せてもらったもの（話した相手は分からない）】\n" + "\n".join(f"・{m['time'][:10]} {m['text']}" for m in shared[-20:])
                     + "\nこれは思い出として、話の流れに合うときだけ話題にしてください。")
    parts.append(base_rules)
    return "\n\n".join(parts)


def recent_history(pid, n=RECENT_TURNS_IN_HISTORY):
    """直近の発言を [(role, text), ...]（role は user / model）で返す"""
    path = os.path.join(LOG_DIR, f"{pid}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if pid == GUEST_ID:
        # ゲストはだれか分からないので、前に来た別の人との話を次の人に持ち出さないよう、直近の会話だけを流れに使う（2026-12-16）
        since = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - GUEST_HISTORY_SEC))
        rows = [r for r in rows if r.get("t", "") >= since]
    rows = rows[-n:]
    if rows and rows[0]["role"] == "model":  # 履歴は相手の発言から始める
        rows = rows[1:]
    return [(r["role"], r["text"]) for r in rows]


# ----------------------------------------------------------------------------
# 記憶の更新
# ----------------------------------------------------------------------------
def log_turn(pid, user_text, model_text):
    os.makedirs(LOG_DIR, exist_ok=True)
    now = time.strftime("%Y-%m-%d %H:%M")
    with _lock, open(os.path.join(LOG_DIR, f"{pid}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": now, "role": "user", "text": user_text}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"t": now, "role": "model", "text": model_text}, ensure_ascii=False) + "\n")


def replace_last_reply(pid, user_text, model_text):
    """一番新しい返事を書き換える（声で話すでさえぎられたとき、実際に話したところまでにする。2026-12-15）。
    一番新しい返事の1つ前が user_text の発言のときだけ書き換える"""
    path = os.path.join(LOG_DIR, f"{pid}.jsonl")
    with _lock:
        if not os.path.exists(path):
            return False
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        for i in range(len(lines) - 1, 0, -1):
            row = json.loads(lines[i])
            if row.get("role") != "model":
                continue
            prev = json.loads(lines[i - 1])
            if prev.get("role") != "user" or prev.get("text") != user_text:
                return False
            row["text"] = model_text
            lines[i] = json.dumps(row, ensure_ascii=False)
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            return True
    return False


def maybe_update_memory(client, model, pid):
    """数往復ごとに、その相手について分かったことと要約を更新（会話を止めないよう別スレッドで呼ぶ）"""
    with _lock:
        people = list_people()
        person = people.get(pid)
        if not person:
            return
        person["turns_since_update"] = person.get("turns_since_update", 0) + 1
        if person["turns_since_update"] < MEMORY_UPDATE_EVERY:
            _write(PEOPLE_PATH, people)
            return
    convo = "\n".join(f"{'相手' if r == 'user' else 'あなた'}: {t}" for r, t in recent_history(pid, MEMORY_UPDATE_EVERY * 2 + 4))
    instruction = (
        f"あなたは会話の記録係です。相手は {person.get('name', '')}（{person.get('relation', '')}）です。\n"
        "これまでに覚えていること・前回までの要約と、直近の会話から、記憶を更新してください。\n"
        "facts: 相手について分かった事実（好み・予定・出来事・家族・体調など）。短い文で、重複はまとめ、古くなった情報は新しい情報に置き換える。"
        f"最大{MAX_FACTS}個。会話から分からないことは書かない。\n"
        "summary: 最近の会話の流れの要約（200字以内）。次に話すときに思い出せるように。\n"
        'JSON で {"facts": [...], "summary": "..."} の形だけを出力してください。\n\n'
        f"【これまで覚えていること】\n{json.dumps(person.get('facts', []), ensure_ascii=False)}\n"
        f"【前回までの要約】\n{person.get('summary', '')}\n"
        f"【直近の会話】\n{convo}"
    )
    try:
        from google.genai import types
        res = client.models.generate_content(
            model=model, contents=instruction,
            config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=1500,
                                               response_mime_type="application/json"))
        text = re.sub(r"^```(json)?|```$", "", (res.text or "").strip()).strip()
        data = json.loads(text)
        with _lock:
            people = list_people()  # 更新中に変わっている可能性があるので読み直す
            if pid not in people:
                return
            people[pid]["facts"] = [str(x).strip() for x in data.get("facts", []) if str(x).strip()][:MAX_FACTS]
            people[pid]["summary"] = str(data.get("summary", "")).strip()
            people[pid]["turns_since_update"] = 0
            people[pid]["memory_updated"] = time.strftime("%Y-%m-%d %H:%M")
            _write(PEOPLE_PATH, people)
            _bump()
        print(f"🧠 記憶を更新しました [{people[pid].get('name')}]: {len(people[pid]['facts'])}件")
    except Exception as e:
        print(f"⚠️ 記憶の更新に失敗: {e}")
