#!/usr/bin/env bash
# Run a private Ollama process for one browser session. Never pull a model here.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${PYTHON:-.venv/bin/python}
cached="${XDG_CACHE_HOME:-$HOME/.cache}/hua/ollama-0.40.22/ollama"
if [[ $(uname -s) == Darwin && -x "$cached" ]]; then
    ollama=${HUA_OLLAMA_BIN:-$cached}
else
    ollama=${HUA_OLLAMA_BIN:-ollama}
fi
if ! command -v "$ollama" >/dev/null || ! command -v "$python" >/dev/null; then
    echo 'Install Ollama and the A3 Python environment first. See docs/a3.md.' >&2
    exit 1
fi
if [[ $(uname -s) == Darwin ]]; then unset MUJOCO_GL PYOPENGL_PLATFORM; fi
unset HUA_CHAT_KEY HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=16384
port=$("$python" -c 'import socket
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])')
export OLLAMA_HOST="127.0.0.1:$port"
export HUA_CHAT_URL="http://$OLLAMA_HOST/v1/chat/completions"
export HUA_CHAT_MODEL=qwen3-vl:4b
if [[ ${1:-} == --fast ]]; then
    export HUA_CHAT_MODEL=qwen3-vl:4b-instruct
    shift
fi
mkdir -p runs
log=$(mktemp runs/ollama.XXXXXXXX)
"$ollama" serve >"$log" 2>&1 &
server=$!
stop_ollama() {
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap stop_ollama EXIT
echo "Starting local Ollama · $HUA_CHAT_MODEL"
ready=false
for ((i=0; i<30; i++)); do
    if ! kill -0 "$server" 2>/dev/null; then break; fi
    if curl -fs --max-time 1 "http://$OLLAMA_HOST/api/version" >/dev/null; then
        ready=true
        break
    fi
    sleep 0.2
done
if [[ $ready != true ]] || ! kill -0 "$server" 2>/dev/null; then
    echo "Local Ollama failed to start. See $log" >&2
    exit 1
fi
if ! "$ollama" show "$HUA_CHAT_MODEL" >/dev/null; then
    echo "Install $HUA_CHAT_MODEL with ollama pull before starting offline chat." >&2
    exit 1
fi
echo "Local model · $HUA_CHAT_MODEL · server log in $log"
# Pin the provider even if additional chat flags are passed through.
"$python" -m hua.a3 chat --viewer-port 0 "$@" --provider hua.chat:Chat
