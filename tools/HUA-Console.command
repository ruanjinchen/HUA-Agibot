#!/bin/zsh
# Double-click on Mac for manual use, or pass the same flags as 'python -m hua.a3 skydive'.
set -eu
cd "${0:A:h:h}"
unset MUJOCO_GL PYOPENGL_PLATFORM
if [[ ! -x .venv/bin/python ]]; then
    print -u2 'Set up .venv as described in MAC_HANDOFF.md first.'
    exit 1
fi
exec .venv/bin/python -m hua.a3 skydive "$@"
