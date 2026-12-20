#!/usr/bin/env bash
# Run this project on a Google Colab GPU runtime via the Colab CLI (Linux/macOS/WSL only).
#   ./colab_dev.sh up            start session + upload code + install deps (once)
#   ./colab_dev.sh run "CMD"     upload changed code, run CMD in the project dir on Colab
#   ./colab_dev.sh put LOCAL REMOTE / get REMOTE LOCAL   copy a file to / from the project dir
#   ./colab_dev.sh down          stop the VM (do this when done: it burns compute units)
# Env: COLAB_SESSION (default dev), COLAB_GPU (default T4).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"  # uv tools (colab) when called as `wsl ./colab_dev.sh`
S="${COLAB_SESSION:-dev}"
GPU="${COLAB_GPU:-T4}"
REMOTE=/content/app

sync() {
  # .env is never uploaded (may hold secrets); defaults from code / .env.example apply.
  tar czf /tmp/colab_app.tgz --exclude=.venv --exclude=.cache --exclude=.git \
    --exclude=__pycache__ --exclude='*.ipynb' --exclude=.env --exclude=eval/out --exclude=eval/media .
  colab upload -s "$S" /tmp/colab_app.tgz /content/app.tgz >/dev/null
  echo "import tarfile; tarfile.open('/content/app.tgz').extractall('$REMOTE', filter='data')" | colab exec -s "$S" >/dev/null
}

run() {
  sync
  python3 - "$1" "$REMOTE" <<'PY' | colab exec -s "$S" --timeout 0  # output arrives only at the end
import sys
cmd, cwd = sys.argv[1], sys.argv[2]
# The kernel only shows what Python prints, so capture the child's output and print it.
print(f"import subprocess\nr = subprocess.run({cmd!r}, shell=True, cwd={cwd!r}, capture_output=True, text=True)\n"
      "print(r.stdout + r.stderr, end='')\nprint('[exit]', r.returncode)")
PY
}

case "${1:-}" in
  up)
    colab status -s "$S" >/dev/null 2>&1 || colab new -s "$S" --gpu "$GPU"
    sync
    run "apt-get -qq install -y ffmpeg >/dev/null; pip install -q -r requirements.txt jiwer psutil"
    # faster-whisper's CTranslate2 is built for CUDA 12; Colab's torch ships CUDA 13 libs.
    run "pip install -q nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*' && python -c 'import nvidia.cublas.lib as a, nvidia.cudnn.lib as b; print(a.__path__[0]); print(b.__path__[0])' > /etc/ld.so.conf.d/cuda12.conf && ldconfig && python -c 'import ctypes; ctypes.CDLL(\"libcublas.so.12\"); print(\"cuda12 libs ok\")'"
    ;;
  run)  run "${2:?usage: run \"CMD\"}" ;;
  put)  colab upload -s "$S" "${2:?local file}" "$REMOTE/${3:?remote path}" ;;
  get)  colab download -s "$S" "$REMOTE/${2:?remote path}" "${3:?local path}" ;;
  down) colab stop -s "$S" ;;
  *)    sed -n '2,7p' "$0"; exit 1 ;;
esac
