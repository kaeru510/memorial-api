"""
vc_lab.py - Seed-VC（声変換）の実験を Colab で行う

Gemini 4 Live の声を、学習した声に変換する方式を試すためのもの。voice_lab.py の train_start から
model_name = __seedvc__ で呼ばれる（毎回 GitHub の最新コードで動くので、Colab の再起動は要らない）。

  1. Seed-VC を専用の Python 3.10 環境に用意（初回だけ数分）
  2. 学習なし（事前学習モデル）でリアルタイム変換を再現し、1切れの変換時間を測る
  3. 録音（Drive の Data/<学習データ名>/raw）で追加学習（steps 回、途中 steps/2 回でも保存）
  4. 学習後のモデルで 2 と同じように測る
結果は /content/seedvc_exp/results.zip（音声 flac と times.json）。学習したモデルは Drive の voice/seedvc に保存。
変換する音声と見本は、/api/voice/dataset で model_name=seedvc_eval として送っておく（ref.wav が見本）。
"""
import glob
import os
import shutil
import sys
import time
import zipfile

import voice_lab as vl

SVC_DIR = "/content/seed-vc"
SVC_COMMIT = "51383ef"  # 2025-04-20 の版に固定（手元で試した版と同じ）
SVC_VENV = "/content/svc_venv"
SVC_PY = f"{SVC_VENV}/bin/python"
EXP = "/content/seedvc_exp"
DRIVE_DIR = f"{vl.VOICE_ROOT}/seedvc"
EVAL_DIR = f"{vl.DATA_ROOT}/seedvc_eval"
CONFIG = "configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml"


def setup():
    if os.path.exists(f"{SVC_DIR}/.ready"):
        return
    os.environ["PATH"] = "/root/.local/bin:/root/.cargo/bin:" + os.environ["PATH"]
    vl._log("Seed-VC を取得中...")
    if not os.path.exists(SVC_DIR):
        vl._run(["git", "clone", "-q", "https://github.com/Plachtaa/seed-vc.git", SVC_DIR])
    vl._run(["git", "-C", SVC_DIR, "checkout", "-q", SVC_COMMIT])
    vl._log("Seed-VC 用の Python 3.10 環境を作成中（数分）...")
    vl._run(["pip", "install", "-q", "uv"])
    if not os.path.exists(SVC_PY):
        vl._run(["uv", "venv", "-q", "-p", "3.10", SVC_VENV])
    vl._run(["uv", "pip", "install", "-q", "--python", SVC_PY, "torch==2.4.0", "torchaudio==2.4.0",
             "--index-url", "https://download.pytorch.org/whl/cu121"])
    vl._run(["uv", "pip", "install", "-q", "--python", SVC_PY, "scipy==1.13.1", "librosa==0.10.2",
             "huggingface-hub>=0.28.1,<1", "munch==4.0.0", "einops==0.8.0", "descript-audio-codec==1.0.0",
             "pydub==0.25.1", "transformers==4.46.3", "soundfile==0.12.1", "numpy==1.26.4", "hydra-core==1.3.2",
             "pyyaml", "python-dotenv", "accelerate", "tensorboard"])
    open(f"{SVC_DIR}/.ready", "w").close()


def train_data_dir():
    """学習に使う録音: 感情つきで録り直した myvoice_emo を優先（今の学習した声と同じ録音）"""
    for name in ["myvoice_emo", "myvoice"]:
        d = f"{vl.DATA_ROOT}/{name}/raw"
        if glob.glob(f"{d}/**/*.wav", recursive=True):
            return name, d
    raise RuntimeError(f"学習用の録音が {vl.DATA_ROOT}/*/raw に見つかりません")


def evaluate(tag, ckpt):
    vl._log(f"リアルタイム変換を再現して測定中: {tag}")
    out = f"{EXP}/{tag}"
    shutil.rmtree(out, ignore_errors=True)
    vl._run([SVC_PY, f"{vl.REPO_DIR}/vc_stream_eval.py", SVC_DIR, ckpt or "", EVAL_DIR, f"{EVAL_DIR}/ref.wav", out],
            cwd=SVC_DIR)


def run(steps):
    os.environ["MPLBACKEND"] = "Agg"
    vl.job.update(state="running", model="__seedvc__", started=time.time(), elapsed=None, step=None, total_steps=steps)
    vl._save_status()
    try:
        if not os.path.exists(f"{EVAL_DIR}/ref.wav"):
            raise RuntimeError("変換する音声がありません（/api/voice/dataset に model_name=seedvc_eval で送る）")
        setup()
        os.makedirs(EXP, exist_ok=True)
        evaluate("zeroshot", None)

        name, data = train_data_dir()
        n = len(glob.glob(f"{data}/**/*.wav", recursive=True))
        vl._log(f"{name} の録音 {n} 個で Seed-VC を学習中（{steps} 回）...")
        run_name = f"{name}_{steps}"
        shutil.rmtree(f"{SVC_DIR}/runs/{run_name}", ignore_errors=True)

        def on_line(line):
            if "step" in line.lower():
                vl.job["detail"] = f"Seed-VC 学習中: {line.strip()[:120]}"
                vl._save_status()
        vl._run([SVC_PY, "train.py", "--config", CONFIG, "--dataset-dir", data, "--run-name", run_name,
                 "--batch-size", "2", "--max-steps", str(steps), "--max-epochs", "1000",
                 "--save-every", str(steps // 2), "--num-workers", "0"], cwd=SVC_DIR, on_line=on_line)
        run_dir = f"{SVC_DIR}/runs/{run_name}"
        os.makedirs(DRIVE_DIR, exist_ok=True)
        half = sorted(glob.glob(f"{run_dir}/DiT_epoch_*_step_{steps // 2:05d}.pth"))
        if half:
            evaluate(f"ft{steps // 2}", half[-1])
        final = f"{run_dir}/ft_model.pth"
        shutil.copy(final, f"{DRIVE_DIR}/{run_name}.pth")
        evaluate(f"ft{steps}", final)

        vl._log("結果をまとめています...")
        with zipfile.ZipFile(f"{EXP}/results.zip", "w") as z:
            for p in glob.glob(f"{EXP}/*/*"):
                z.write(p, os.path.relpath(p, EXP))
        vl.job["state"] = "done"
        vl._log(f"完了: {EXP}/results.zip")
    except Exception as e:
        vl.job.update(state="error", detail=f"{type(e).__name__}: {e}")
        print(f"❌ [Seed-VC] {e}", flush=True)
    vl.job["state"] = vl.job["state"] if vl.job["state"] != "running" else "error"
    vl.job["elapsed"] = round(time.time() - vl.job["started"])
    vl._save_status()


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
