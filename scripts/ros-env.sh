#!/usr/bin/env bash
bridge_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -r "${RUA_ROS_SETUP:-/opt/ros/jazzy/setup.bash}" ]]; then
    source "${RUA_ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
else
    ros_root="$bridge_dir/.runtime/ros-root"
    ros_prefix="$ros_root/opt/ros/jazzy"
    if [[ ! -r "$ros_prefix/setup.bash" ]]; then
        echo "ROS 2 Jazzy is missing. Install it or run scripts/bootstrap-ros.sh." >&2
        return 1
    fi
    export AMENT_PREFIX_PATH="$ros_prefix"
    export LD_LIBRARY_PATH="$bridge_dir/.runtime/ros-libs:$ros_prefix/lib:$ros_prefix/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PYTHONPATH="$ros_prefix/lib/python3.12/site-packages:$ros_root/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
    export PATH="$ros_prefix/bin:$PATH"
    export ROS_DISTRO=jazzy ROS_VERSION=2 ROS_PYTHON_VERSION=3
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-81}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
# Codex uses a private /dev/shm inside its shell sandbox. Use DDS over loopback UDP.
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
