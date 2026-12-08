#!/usr/bin/env bash
set -euo pipefail

: "${HANDSON_PYTHON:?Set HANDSON_PYTHON to the dedicated Isaac Sim 5.1 Python}"
: "${HANDSON_ROOT:?Set HANDSON_ROOT to the HandsOn checkout directory}"
rev=${HANDSON_REV:-1ba76dd1a4a2f6d1da5dadd276bd398caf9864d7}
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
parent="$(dirname "$HANDSON_ROOT")"
mkdir -p "$parent"

fetch_release() {
    git -C "$1" fetch --depth 1 https://github.com/llltttwww/HandsOn.git "$rev"
    git -C "$1" checkout --detach FETCH_HEAD
}

(
    flock -x 9
    if [[ ! -e "$HANDSON_ROOT" ]]; then
        stage=$(mktemp -d "$parent/.handson.XXXXXXXX")
        trap 'rm -rf -- "$stage"' EXIT
        git init -q "$stage"
        fetch_release "$stage"
        mv -T -- "$stage" "$HANDSON_ROOT"
    elif [[ -d "$HANDSON_ROOT/.git" && ! -e "$HANDSON_ROOT/handson" ]] &&
        ! git -C "$HANDSON_ROOT" rev-parse --verify HEAD >/dev/null 2>&1 &&
        [[ -z "$(git -C "$HANDSON_ROOT" ls-files --cached --others)" ]]; then
        # An interrupted older installer may have created only an empty repo.
        fetch_release "$HANDSON_ROOT"
    fi
) 9>"${HANDSON_ROOT}.install.lock"

"$HANDSON_PYTHON" -m pip install -c "$HANDSON_ROOT/requirements/simulator-constraints.txt" \
    -e "$HANDSON_ROOT/handson" -e "$repo_root" "h5py>=3.10,<4"
PYTHONPATH="$repo_root/scripts${PYTHONPATH:+:$PYTHONPATH}" \
    "$HANDSON_PYTHON" -m preflight.environment "$repo_root/configs/handson/openwam.py"
