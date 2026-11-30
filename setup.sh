#!/usr/bin/env bash
# One-time setup on a new machine (Ubuntu / WSL / Google Colab). Run from the
# repo folder, inside the Python environment you want to use (venv or conda):
#
#     ./setup.sh                      # everything
#     ./setup.sh --no-apt             # skip the system packages (already installed)
#     ./setup.sh --cache <folder>     # reuse a previous build stored in <folder>
#
# Steps: alpharune submodule → system packages → Python packages → build the
# C++ module (riftbound_py) and alpharune's riftbound program → check.py.
# Install PyTorch yourself first (see README: the right build depends on your
# GPU; Colab already has it). Safe to run again; later runs only rebuild what
# changed.
#
# --cache: the build takes several minutes, and on Colab every new session
# starts from nothing. With a cache folder (e.g. on Google Drive), the finished
# module and program are saved there after building, and later sessions copy
# them back instead of building. The cache is keyed by everything that must
# match: the native/ code, the alpharune commit, the Python version and the
# Ubuntu version – change any of these and it builds again.
set -euo pipefail
cd "$(dirname "$0")"

APT=1
CACHE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-apt) APT=0; shift ;;
        --cache)  CACHE="$2"; shift 2 ;;
        *) echo "unknown option $1"; exit 1 ;;
    esac
done

# Run as yourself, not with sudo: sudo leaves your Python environment (so the
# packages would go to the wrong Python) and makes root-owned build files.
# Exception: Colab, where everything runs as root anyway.
if [[ $EUID -eq 0 && -z "${COLAB_RELEASE_TAG:-}" ]]; then
    echo "Don't run setup.sh with sudo – run ./setup.sh (it uses sudo only for apt-get)."
    exit 1
fi
SUDO=$([[ $EUID -eq 0 ]] && echo "" || echo "sudo")

# The Python to install into: the active venv/conda environment's.
PYTHON=$(command -v python || command -v python3 || true)
if [[ -z "$PYTHON" ]]; then
    echo "No python found. Activate your environment first (conda activate … / source .venv/bin/activate)."
    exit 1
fi
if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}${COLAB_RELEASE_TAG:-}" ]]; then
    echo "!! No venv or conda environment is active – installing into $PYTHON."
    echo "   (Ubuntu's own python usually refuses pip installs; activate an environment first.)"
fi
echo "Python: $PYTHON ($("$PYTHON" --version))"

step() { printf '\n=== %s\n' "$*"; }

step "1/5  alpharune (pinned submodule + our patches)"
git submodule update --init --recursive
echo "alpharune at commit $(git -C external/alpharune rev-parse --short HEAD)"
# Our changes to alpharune live as patch files in patches/alpharune/, applied
# here on top of the pinned commit (alpharune itself is never edited by hand).
# Each patch is applied once: one that's already in place is skipped.
for patch in patches/alpharune/*.patch; do
    [[ -e "$patch" ]] || continue
    if git -C external/alpharune apply --check "../../$patch" 2>/dev/null; then
        git -C external/alpharune apply "../../$patch"
        echo "applied  $(basename "$patch")"
    elif git -C external/alpharune apply --reverse --check "../../$patch" 2>/dev/null; then
        echo "already  $(basename "$patch")"
    else
        echo "!! $(basename "$patch") does not apply to this alpharune commit"
        exit 1
    fi
done

# Is there a usable cached build?
CACHED=""
if [[ -n "$CACHE" ]]; then
    python_tag=$("$PYTHON" -c 'import sys; print(f"py{sys.version_info.major}{sys.version_info.minor}")')
    ubuntu_tag="ubuntu$(. /etc/os-release && echo "$VERSION_ID")"
    native_tag=$(git rev-parse --short HEAD:native)            # changes when native/ changes
    engine_tag=$(git -C external/alpharune rev-parse --short HEAD)
    patches_tag=$(cat patches/alpharune/*.patch 2>/dev/null | git hash-object --stdin | cut -c1-7)
    CACHED="$CACHE/build_${native_tag}_${engine_tag}_${patches_tag}_${python_tag}_${ubuntu_tag}"
    if [[ -n "$(git status --porcelain native)" ]]; then
        echo "native/ has uncommitted changes – not using the cache for this build."
        CACHED=""
    fi
fi
HAVE_CACHED_BUILD=$([[ -n "$CACHED" && -d "$CACHED" ]] && echo 1 || echo 0)

if [[ $APT -eq 1 ]]; then
    step "2/5  system packages"
    $SUDO apt-get update -qq
    if [[ $HAVE_CACHED_BUILD -eq 1 ]]; then
        # Only the libraries the finished programs need at run time.
        $SUDO apt-get install -y -qq libboost-context-dev libboost-program-options-dev
    else
        $SUDO apt-get install -y -qq build-essential cmake ninja-build git python3-dev python3-venv \
                                     libboost-all-dev nlohmann-json3-dev
    fi
else
    step "2/5  system packages: skipped"
fi

step "3/5  Python packages"
"$PYTHON" -m pip install -q -r requirements.txt
"$PYTHON" -m pip install -q -e .          # makes `import rbml` work from any folder
if ! "$PYTHON" -c "import torch" 2>/dev/null; then
    echo "!! PyTorch is not installed in this environment – see README, then run ./setup.sh again."
    exit 1
fi

if [[ $HAVE_CACHED_BUILD -eq 1 ]]; then
    step "4/5  build: using the cached build in $CACHED"
    mkdir -p build_py/alpharune
    cp "$CACHED"/riftbound_py*.so build_py/
    cp "$CACHED"/riftbound build_py/alpharune/
else
    step "4/5  build (first time: downloads OpenSpiel, takes several minutes)"
    # pybind11's CMake files, if this Python has the pip package (otherwise
    # CMakeLists.txt downloads pybind11 itself).
    pybind11_dir=$("$PYTHON" -m pybind11 --cmakedir 2>/dev/null || true)
    # ALPHARUNE_DIR given explicitly: CMake remembers it in build_py, and an
    # older build folder may still point at a different (unpatched) checkout.
    cmake -S native -B build_py -G Ninja \
          -DCMAKE_BUILD_TYPE=Release \
          -DALPHARUNE_DIR="$PWD/external/alpharune" \
          -DPython_EXECUTABLE="$PYTHON" \
          ${pybind11_dir:+-Dpybind11_DIR="$pybind11_dir"}
    cmake --build build_py --target riftbound_py riftbound
    if [[ -n "$CACHED" ]]; then
        mkdir -p "$CACHED"
        cp build_py/riftbound_py*.so build_py/alpharune/riftbound "$CACHED"/
        echo "saved the build to $CACHED"
    fi
fi

# Put the module inside the rbml package (`from rbml import riftbound_py`),
# as a link, so rebuilding updates it automatically.
module=$(ls build_py/riftbound_py*.so | head -1)
ln -sf "../$module" rbml/
echo "module: $(basename "$module") → linked into rbml/"

step "5/5  check"
"$PYTHON" scripts/check.py

printf '\nAll set. Try:  python scripts/train.py\n'