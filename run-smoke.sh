#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")"

# Backward-compatible entrypoint preserving legacy RUA_* environment variables.
# For general 11-task evaluation, prefer ./run-task.sh.

robo_checkout="${RUA_ROBODOJO:-$PWD/../RoboDojo}"
robo_python="${RUA_ROBODOJO_PYTHON:-$PWD/../miniconda3/envs/RoboDojo/bin/python}"
robo_bin=$(dirname -- "$robo_python")
host_python="$PWD/.venv/bin/python"
key_file="${RUA_DEEPSEEK_KEY_FILE:-/root/.config/robodojo-openrua/deepseek.key}"
gpu="${RUA_GPU:-4}"
task=$("$host_python" robodojo_rua/agent/task_registry.py resolve "${RUA_TASK:-hang_mugs}")
seed="${RUA_SEED:-0}"
layout="${RUA_LAYOUT:-0}"
renderer="${RUA_RENDERER:-cpu}"
model="${RUA_MODEL:-deepseek-flash}"
base_url="${RUA_MODEL_BASE_URL:-https://api.deepseek.com/}"
agent_seconds="${RUA_AGENT_SECONDS:-240}"
record_seconds="${RUA_RECORD_SECONDS:-$agent_seconds}"
max_actions="${RUA_MAX_ACTIONS:-1}"
pickup_args=()
agent="robodojo_rua/agent/codex_agent.py"
smoke_flag=()

if [[ "${RUA_PICKUP_ONLY:-0}" == 1 ]]; then
    pickup_args=(--pickup-only)
fi
if [[ "${RUA_BLIND_PICKUP:-0}" == 1 ]]; then
    pickup_args=(--pickup-only)
    agent="robodojo_rua/agent/direct_agent.py"
fi
if [[ "${RUA_TRUTH_PLACEMENT:-0}" == 1 ]]; then
    if [[ "$task" != classify_objects || "$renderer" != rtx ]]; then
        echo 'Truth placement requires classify_objects and RTX cameras.' >&2
        exit 2
    fi
    pickup_args=(--truth-placement)
    agent="robodojo_rua/agent/direct_agent.py"
fi
if [[ "${RUA_BLIND_PLACEMENT:-0}" == 1 ]]; then
    if [[ "${RUA_TRUTH_PLACEMENT:-0}" == 1 || "$task" != classify_objects || "$renderer" != rtx ]]; then
        echo 'Blind placement requires classify_objects, RTX cameras, and truth placement disabled.' >&2
        exit 2
    fi
    pickup_args=(--blind-placement)
    agent="robodojo_rua/agent/direct_agent.py"
fi
agent_args=("${pickup_args[@]}")
if [[ "${RUA_BLIND_CLASSIFICATION:-0}" == 1 ]]; then
    if [[ "$renderer" != rtx || ${#pickup_args[@]} != 0 ]]; then
        echo 'Blind classification/general mode requires RTX cameras and no pickup/placement mode.' >&2
        exit 2
    fi
    max_actions="${RUA_MAX_ACTIONS:-0}"
    agent_args=(--blind-classification)
    agent="robodojo_rua/agent/direct_agent.py"
fi
if [[ "$agent" == "robodojo_rua/agent/codex_agent.py" && "${RUA_PICKUP_ONLY:-0}" != 1 && "$task" == "hang_mugs" && "$max_actions" == 1 ]]; then
    smoke_flag=(--smoke-test)
fi

if [[ -r /opt/ros/jazzy/setup.bash ]]; then
    ros_python=(/usr/bin/python3)
else
    ros_root="$PWD/.runtime/ros-root"
    ros_python=(
        "$ros_root/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
        --library-path "$ros_root/usr/lib/x86_64-linux-gnu:$ros_root/opt/ros/jazzy/lib:$PWD/.runtime/ros-libs"
        "$ros_root/usr/bin/python3.12"
    )
fi
export PATH="$PWD/.runtime/node-v22.23.2-linux-x64/bin:$PWD/.runtime/codex-runtime/node_modules/.bin:$robo_bin:$PATH"

test -x "$robo_python"
test -x "$host_python"
test -r "$key_file"
"$host_python" robodojo_rua/agent/setup_codex.py .runtime/models.json --model "$model"

(
    set +u
    source scripts/ros-env.sh
    "${ros_python[@]}" -c 'import rclpy; from std_srvs.srv import Trigger'
)

kit_args="--/renderer/multiGpu/enabled=false --/renderer/activeGpu=$gpu"
if [[ -n "${RUA_KIT_ARGS:-}" ]]; then
    kit_args+=" $RUA_KIT_ARGS"
fi
if [[ "$renderer" == cpu ]]; then
    kit_args+=" --/rtx/verifyDriverVersion/enabled=false"
    if [[ -r /etc/vulkan/icd.d/nvidia_icd.json ]]; then
        export VK_DRIVER_FILES="${VK_DRIVER_FILES:-/etc/vulkan/icd.d/nvidia_icd.json}"
    fi
    blender_python="$PWD/.runtime/blender/bin/python"
    "$blender_python" -c 'import bpy'
    sim_args=(--device cpu --cpu-renderer "$blender_python")
elif [[ "$renderer" == rtx ]]; then
    sim_args=(--device cpu)
else
    echo "Unknown RUA_RENDERER value. Use cpu or rtx." >&2
    exit 2
fi

mkdir -p runs
run_dir=$(mktemp -d "$PWD/runs/$task.XXXXXX")
ipc_dir=$(mktemp -d /tmp/robodojo-bridge.XXXXXX)
socket="$ipc_dir/sim.sock"
sim_pid=
bridge_pid=
gateway_pid=
terminate() {
    local pid="$1"
    kill -TERM "$pid" 2>/dev/null || true
    for ((attempt=0; attempt<20; attempt++)); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.25
    done
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
cleanup() {
    if [[ -n "$gateway_pid" ]]; then terminate "$gateway_pid"; fi
    if [[ -n "$bridge_pid" ]]; then terminate "$bridge_pid"; fi
    if [[ -n "$sim_pid" ]] && kill -0 "$sim_pid" 2>/dev/null; then
        if [[ -S "$socket" ]]; then
            "$host_python" -c 'import sys; from robodojo_rua.bridge.ipc import request; request(sys.argv[1], "finish")' "$socket" 2>/dev/null || true
            for ((attempt=0; attempt<120; attempt++)); do
                kill -0 "$sim_pid" 2>/dev/null || break
                sleep 1
            done
        fi
        terminate "$sim_pid"
    fi
    "$host_python" -c 'from pathlib import Path; import sys; [Path(p).unlink(missing_ok=True) for p in sys.argv[1:]]' "$socket" "$ipc_dir/command.sock"
    rmdir -- "$ipc_dir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Artifacts: $run_dir"
env PATH="$robo_bin:$PATH" CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 \
    ACCEPT_EULA=Y PRIVACY_CONSENT=N \
    "$robo_python" -u robodojo_rua/sim/sim_worker.py --robodojo "$robo_checkout" --run-dir "$run_dir" --socket "$socket" \
    --seed "$seed" --layout "$layout" --task "$task" --max-actions "$max_actions" \
    --record-seconds "$record_seconds" --kit_args="$kit_args" "${sim_args[@]}" "${pickup_args[@]}" > "$run_dir/simulator.log" 2>&1 &
sim_pid=$!
deadline=$((SECONDS + 240))
until [[ -S "$socket" ]]; do
    if ((SECONDS >= deadline)) || ! kill -0 "$sim_pid" 2>/dev/null; then
        echo "RoboDojo did not start. See $run_dir/simulator.log." >&2
        exit 1
    fi
    sleep 1
done
(
    set +u
    source scripts/ros-env.sh
    export ROS_LOG_DIR="$run_dir/ros-logs"
    exec "${ros_python[@]}" -u robodojo_rua/bridge/ros_bridge.py --socket "$socket" --frames "$run_dir"
) > "$run_dir/ros-bridge.log" 2>&1 &
bridge_pid=$!
(
    set +u
    source scripts/ros-env.sh
    export ROS_LOG_DIR="$run_dir/ros-logs"
    gateway_args=()
    if [[ "$agent" == "robodojo_rua/agent/codex_agent.py" ]]; then
        gateway_args=(--public-frames "$run_dir/observations")
    fi
    exec "${ros_python[@]}" -u robodojo_rua/bridge/ros_gateway.py "$ipc_dir/command.sock" "${gateway_args[@]}"
) > "$run_dir/ros-gateway.log" 2>&1 &
gateway_pid=$!
for ((attempt=0; attempt<20; attempt++)); do
    [[ -S "$ipc_dir/command.sock" ]] && break
    kill -0 "$gateway_pid" 2>/dev/null || break
    sleep 0.25
done
./robotctl observe --socket "$socket" > "$run_dir/initial-state.json"
agent_status=0
"$host_python" -u "$agent" --run-dir "$run_dir" --key-file "$key_file" --socket "$ipc_dir/command.sock" \
    --task "$task" --seconds "$agent_seconds" --model "$model" --base-url "$base_url" \
    "${agent_args[@]}" "${smoke_flag[@]}" || agent_status=$?
./robotctl observe --socket "$socket" > "$run_dir/final-state.json" || true
if ((agent_status != 0)); then
    exit "$agent_status"
fi
if ((${#smoke_flag[@]} > 0)); then
    "$host_python" scripts/verify_run.py "$run_dir"
fi
