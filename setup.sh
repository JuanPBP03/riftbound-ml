#!/usr/bin/env bash
# One-time setup on a new machine (Ubuntu / WSL). Run from the repo folder,
# inside the Python environment you want to use (venv or conda):
#
#     ./setup.sh               # everything
#     ./setup.sh --no-apt      # skip the system packages (no sudo, or already installed)
#
# Steps: alpharune submodule → system packages → Python packages → build the
# C++ module (riftbound_py) and alpharune's riftbound program → check.py.
# Install PyTorch yourself first (see README: the right build depends on your GPU).
# Safe to run again; later runs only rebuild what changed.
set -euo pipefail
cd "$(dirname "$0")"

step() { printf '\n=== %s\n' "$*"; }

step "1/5  alpharune (pinned submodule)"
git submodule update --init --recursive
echo "alpharune at commit $(git -C external/alpharune rev-parse --short HEAD)"

if [[ "${1:-}" != "--no-apt" ]]; then
    step "2/5  system packages (needs sudo)"
    sudo apt-get update
    sudo apt-get install -y build-essential cmake ninja-build git python3-dev python3-venv \
                            libboost-all-dev nlohmann-json3-dev
else
    step "2/5  system packages: skipped"
fi

step "3/5  Python packages"
python -m pip install -r requirements.txt
python -m pip install -e .          # makes `import rbml` work from any folder
if ! python -c "import torch" 2>/dev/null; then
    echo "!! PyTorch is not installed in this environment – see README, then run ./setup.sh again."
    exit 1
fi

step "4/5  build (first time: downloads OpenSpiel, takes several minutes)"
cmake -S native -B build_py -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DPython_EXECUTABLE="$(command -v python)" \
      -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build_py --target riftbound_py riftbound

# Put the module inside the rbml package (`from rbml import riftbound_py`),
# as a link, so rebuilding updates it automatically.
module=$(ls build_py/riftbound_py*.so | head -1)
ln -sf "../$module" rbml/
echo "module: $(basename "$module") → linked into rbml/"

step "5/5  check"
python scripts/check.py

printf '\nAll set. Try:  python scripts/train.py\n'