#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")/.."
python=/usr/bin/python3
tag=$("$python" -c 'import sys; print(sys.implementation.cache_tag)')
dest="$PWD/.runtime/sandbox-$tag"
probe='import numpy; from PIL import Image, ImageDraw; ImageDraw.Draw(Image.new("RGB",(12,12))).text((0,0),"X"); assert Image.Resampling.BILINEAR'
if [[ -d "$dest" ]]; then
    PYTHONPATH="$dest" "$python" -s -c "$probe"
elif ! "$python" -I -c "$probe" 2>/dev/null; then
    mkdir -p .runtime
    stage=$(mktemp -d "$PWD/.runtime/sandbox-deps.XXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    options=(--only-binary=:all: --target "$stage")
    if [[ -n "${RUA_WHEELHOUSE:-}" ]]; then
        options+=(--no-index --find-links "$RUA_WHEELHOUSE")
    fi
    if command -v uv >/dev/null; then
        uv pip install --python "$python" "${options[@]}" 'numpy==1.26.4' 'Pillow==11.3.0'
    else
        "$python" -m pip install "${options[@]}" 'numpy==1.26.4' 'Pillow==11.3.0'
    fi
    PYTHONPATH="$stage" "$python" -s -c "$probe"
    mv -Tn "$stage" "$dest"
fi
