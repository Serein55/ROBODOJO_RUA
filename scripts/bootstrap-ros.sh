#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "$(realpath -- "$0")")/.." && pwd)
cd -- "$repo_root"

if [[ -r "${RUA_ROS_SETUP:-/opt/ros/jazzy/setup.bash}" || -r .runtime/ros-root/opt/ros/jazzy/setup.bash ]]; then
    exit 0
fi

if [[ "$(uname -m)" != x86_64 ]] || ! /usr/bin/python3 -c 'import sys; assert sys.version_info[:2] == (3, 12)'; then
    echo "Use a native ROS 2 Jazzy installation on this host." >&2
    exit 1
fi
image="${RUA_ROS_IMAGE:-ros:jazzy-ros-base}"
mkdir -pm700 .runtime
tmp=$(mktemp -d "$PWD/.runtime/ros-extract.XXXXXX")
container=
cleanup() {
    if [[ -n "$container" ]]; then docker rm "$container" >/dev/null || true; fi
}
trap cleanup EXIT

docker pull "$image"
container=$(docker create "$image")
mkdir "$tmp/root" "$tmp/lib"
docker export "$container" | tar -xf - -C "$tmp/root"
cp -a "$tmp"/root/usr/lib/x86_64-linux-gnu/lib{lttng-ust,urcu,fmt,spdlog,tinyxml2}*.so.* "$tmp/lib/"
mv -T -- "$tmp/lib" .runtime/ros-libs
mv -T -- "$tmp/root" .runtime/ros-root
rmdir -- "$tmp"
