#!/usr/bin/env bash
# Übungsumgebung Schritt 3: Python-Umgebung für den Controller (M1_GPU_PILOT.md
# Abschnitt 2). Als normaler Benutzer, ohne sudo. Der Controller braucht keine
# GPU, aber exakt CPython 3.13.5 und PyTorch 2.10.0 (CPU-Build), weil der
# Pilot die Versionen von Controller und Worker vergleicht.
set -euo pipefail

UV_VERSION="${UV_VERSION:-0.12.22}"
VENV="${VENV:-$HOME/.venvs/ba-m1-gpu-controller}"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null || [ "$(uv --version | cut -d' ' -f2)" != "$UV_VERSION" ]; then
  curl --fail --location --connect-timeout 10 --max-time 120 \
    "https://astral.sh/uv/$UV_VERSION/install.sh" -o /tmp/ba-uv-install.sh
  # In der Doku steht: Skript vor dem Ausführen ansehen (less /tmp/ba-uv-install.sh).
  UV_NO_MODIFY_PATH=1 sh /tmp/ba-uv-install.sh
fi
uv --version

uv python install 3.13.5
[ -d "$VENV" ] || uv venv --python 3.13.5 --seed "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --quiet 'torch==2.10.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -c 'import platform,torch; assert platform.python_version()=="3.13.5"; assert str(torch.__version__)=="2.10.0+cpu"; print("Controller-Umgebung ok:", platform.python_version(), torch.__version__)'
echo "Aktivieren mit: source $VENV/bin/activate"
