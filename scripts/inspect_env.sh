#!/usr/bin/env bash
# Stage 1: report what is already installed. Changes nothing.
echo "== OS";        grep -E '^(NAME|VERSION)=' /etc/os-release
echo "== CPU/RAM";   nproc; free -h | awk 'NR<=2'
echo "== Disk";      df -h "$HOME" | tail -1
echo "== Python";    command -v python3; python3 --version; command -v python3.12 || echo "no python3.12 binary"
python3 -c "import ensurepip, venv; print('venv module: ok')" 2>&1 | tail -1
echo "== pip";       python3 -m pip --version 2>&1 | tail -1
echo "== Git";       git --version 2>&1
echo "  user.name:  $(git config --global user.name)"; echo "  user.email: $(git config --global user.email)"
echo "== VS Code";   code --version 2>/dev/null | head -1 || echo "code not on PATH"
