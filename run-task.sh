#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")"

host_python="$PWD/.venv/bin/python"

usage() {
    cat <<'EOF'
Usage: ./run-task.sh [options]

Options:
  --task NAME          RoboDojo task name or alias (e.g. classify_objects, play_xylophone,
                       pack_obj_into_box, stack_bowls_rand). Default: $RUA_TASK or classify_objects
  --mode MODE          Agent mode: codex (OpenRUA Codex coding agent, default) or direct
                       (direct Responses-API restricted tool loop)
  --gpu ID             Physical GPU index for Isaac Sim RTX rendering (default: $RUA_GPU or 7)
  --seed N             Evaluation seed (default: $RUA_SEED or 0)
  --layout N           Layout index (default: $RUA_LAYOUT or 0)
  --renderer rtx|cpu   Camera renderer (default: $RUA_RENDERER or rtx; make_toast requires rtx)
  --seconds N          Agent wall-clock time limit in seconds (default: $RUA_AGENT_SECONDS or 3600)
  --max-actions N      Control step budget; 0 uses the task's native step_lim (default: 0)
  --record-seconds N   Output video duration; 0 encodes actual captured length (default: 0)
  --model NAME         Model slug (default: $RUA_MODEL or deepseek-v4.1-flash-1017)
  --base-url URL       Responses API base URL (default: $RUA_MODEL_BASE_URL)
  --key-file PATH      Plaintext API key file (default: $RUA_DEEPSEEK_KEY_FILE or .runtime/tokenplan.key)
  --perception         Enable host-side Grounded-SAM2 + Depth Anything V2 gateway (default in codex+rtx)
  --no-perception      Disable host-side perception gateway
  --perception-gpu ID  Physical GPU index for host perception gateway (default: same as --gpu)
  --keep-frames        Keep all raw intermediate PNG/JPG frames after run finishes (default: prune once MP4 is saved)
  --smoke-test         Run 1-step shoulder-jog ROS integration smoke test (codex mode only)
  --list-tasks         List all 11 configured tasks, aliases, and step limits
  -h, --help           Show this help message
EOF
}

task="${RUA_TASK:-classify_objects}"
mode="${RUA_MODE:-codex}"
gpu="${RUA_GPU:-7}"
seed="${RUA_SEED:-0}"
layout="${RUA_LAYOUT:-0}"
renderer="${RUA_RENDERER:-rtx}"
agent_seconds="${RUA_AGENT_SECONDS:-3600}"
max_actions="${RUA_MAX_ACTIONS:-0}"
record_seconds="${RUA_RECORD_SECONDS:-0}"
model="${RUA_MODEL:-deepseek-v4.1-flash-1017}"
base_url="${RUA_MODEL_BASE_URL:-https://discovery-api.intern-ai.org.cn/v1}"
key_file="${RUA_DEEPSEEK_KEY_FILE:-$PWD/.runtime/tokenplan.key}"
perception="${RUA_PERCEPTION:-auto}"
perception_gpu="${RUA_PERCEPTION_GPU:-}"
keep_frames="${RUA_KEEP_FRAMES:-0}"
smoke_test=0

while (($# > 0)); do
    case "$1" in
        --task) task="$2"; shift 2 ;;
        --mode) mode="$2"; shift 2 ;;
        --gpu) gpu="$2"; shift 2 ;;
        --seed) seed="$2"; shift 2 ;;
        --layout) layout="$2"; shift 2 ;;
        --renderer) renderer="$2"; shift 2 ;;
        --seconds) agent_seconds="$2"; shift 2 ;;
        --max-actions) max_actions="$2"; shift 2 ;;
        --record-seconds) record_seconds="$2"; shift 2 ;;
        --model) model="$2"; shift 2 ;;
        --base-url) base_url="$2"; shift 2 ;;
        --key-file) key_file="$2"; shift 2 ;;
        --perception) perception=1; shift ;;
        --no-perception) perception=0; shift ;;
        --perception-gpu) perception_gpu="$2"; shift 2 ;;
        --keep-frames) keep_frames=1; shift ;;
        --smoke-test) smoke_test=1; shift ;;
        --list-tasks)
            exec "$host_python" robodojo_rua/agent/task_registry.py list
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

canonical_task=$("$host_python" robodojo_rua/agent/task_registry.py resolve "$task")
if [[ "$canonical_task" != "$task" ]]; then
    echo "Resolved task alias '$task' -> '$canonical_task'"
fi
task="$canonical_task"

if [[ "$mode" != codex && "$mode" != direct ]]; then
    echo "Invalid --mode '$mode'. Use 'codex' or 'direct'." >&2
    exit 2
fi
if [[ "$task" == "make_toast" && "$renderer" != "rtx" ]]; then
    echo "Task 'make_toast' contains an articulated toaster and requires --renderer rtx." >&2
    exit 2
fi

robo_checkout="${RUA_ROBODOJO:-$PWD/../RoboDojo}"
robo_python="${RUA_ROBODOJO_PYTHON:-$PWD/../miniconda3/envs/RoboDojo/bin/python}"
robo_bin=$(dirname -- "$robo_python")
export PATH="$PWD/.runtime/node-v22.23.2-linux-x64/bin:$PWD/.runtime/codex-runtime/node_modules/.bin:$robo_bin:$PATH"

test -x "$robo_python"
test -x "$host_python"
test -r "$key_file"

if [[ "$mode" == codex ]]; then
    scripts/prepare-sandbox-python.sh
    "$host_python" robodojo_rua/agent/setup_codex.py .runtime/models.json --model "$model"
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
    (
        set +u
        source scripts/ros-env.sh
        "${ros_python[@]}" -c 'import rclpy; from std_srvs.srv import Trigger'
    )
fi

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
    echo "Unknown renderer '$renderer'. Use cpu or rtx." >&2
    exit 2
fi

mkdir -p runs
run_dir=$(mktemp -d "$PWD/runs/${task}.s${seed}_l${layout}.${mode}.XXXXXX")
ipc_dir=$(mktemp -d /tmp/robodojo-bridge.XXXXXX)
socket="$ipc_dir/sim.sock"
agent_socket="$socket"
perception_socket=""
sim_pid=
bridge_pid=
gateway_pid=
perception_pid=

if [[ "$perception" == auto ]]; then
    if [[ "$mode" == codex && "$smoke_test" == 0 ]]; then
        perception=1
    else
        perception=0
    fi
fi
if [[ -z "$perception_gpu" ]]; then
    perception_gpu="$gpu"
fi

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
    if [[ -n "$perception_pid" ]]; then terminate "$perception_pid"; fi
    if [[ -n "$gateway_pid" ]]; then terminate "$gateway_pid"; fi
    if [[ -n "$bridge_pid" ]]; then terminate "$bridge_pid"; fi
    if [[ -n "$sim_pid" ]] && kill -0 "$sim_pid" 2>/dev/null; then
        if [[ -S "$socket" ]]; then
            "$host_python" -c 'import sys; from robodojo_rua.bridge.ipc import request; request(sys.argv[1], "finish")' "$socket" 2>/dev/null || true
            for ((attempt=0; attempt<180; attempt++)); do
                kill -0 "$sim_pid" 2>/dev/null || break
                sleep 1
            done
        fi
        terminate "$sim_pid"
    fi
    if ((keep_frames == 0 && smoke_test == 0)) && [[ -d "$run_dir" ]]; then
        "$host_python" scripts/prune_run_frames.py --quiet "$run_dir" 2>/dev/null || true
    fi
    "$host_python" -c 'from pathlib import Path; import sys; [Path(p).unlink(missing_ok=True) for p in sys.argv[1:]]' "$socket" "$ipc_dir/command.sock" "$ipc_dir/perception.sock"
    rmdir -- "$ipc_dir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Task: $task | Mode: $mode | Seed: $seed | Layout: $layout | GPU: $gpu"
echo "Artifacts: $run_dir"

env PATH="$robo_bin:$PATH" CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 \
    ACCEPT_EULA=Y PRIVACY_CONSENT=N \
    "$robo_python" -u robodojo_rua/sim/sim_worker.py --robodojo "$robo_checkout" --run-dir "$run_dir" --socket "$socket" \
    --seed "$seed" --layout "$layout" --task "$task" --max-actions "$max_actions" \
    --record-seconds "$record_seconds" --kit_args="$kit_args" "${sim_args[@]}" > "$run_dir/simulator.log" 2>&1 &
sim_pid=$!

deadline=$((SECONDS + 240))
until [[ -S "$socket" ]]; do
    if ((SECONDS >= deadline)) || ! kill -0 "$sim_pid" 2>/dev/null; then
        echo "RoboDojo did not start. See $run_dir/simulator.log." >&2
        exit 1
    fi
    sleep 1
done

if [[ "$mode" == codex ]]; then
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
        exec "${ros_python[@]}" -u robodojo_rua/bridge/ros_gateway.py "$ipc_dir/command.sock" --public-frames "$run_dir/observations"
    ) > "$run_dir/ros-gateway.log" 2>&1 &
    gateway_pid=$!
    for ((attempt=0; attempt<20; attempt++)); do
        [[ -S "$ipc_dir/command.sock" ]] && break
        kill -0 "$gateway_pid" 2>/dev/null || break
        sleep 0.25
    done
    agent_socket="$ipc_dir/command.sock"
    if ((perception == 1)); then
        mkdir -p "$run_dir/observations" "$run_dir/workspace/_perception"
        perception_socket="$ipc_dir/perception.sock"
        env PATH="$robo_bin:$PATH" CUDA_VISIBLE_DEVICES="$perception_gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID \
            "$robo_python" -u robodojo_rua/perception/perception_gateway.py "$perception_socket" \
            --frames-dir "$run_dir/observations" --out-dir "$run_dir/workspace/_perception" \
            --out-prefix "/workspace/_perception" > "$run_dir/perception.log" 2>&1 &
        perception_pid=$!
        p_deadline=$((SECONDS + 180))
        until [[ -S "$perception_socket" ]]; do
            if ((SECONDS >= p_deadline)) || ! kill -0 "$perception_pid" 2>/dev/null; then
                echo "Perception gateway did not start. See $run_dir/perception.log." >&2
                exit 1
            fi
            sleep 1
        done
    fi
fi

./robotctl observe --socket "$socket" > "$run_dir/initial-state.json"

agent_status=0
if [[ "$mode" == codex ]]; then
    extra=()
    if ((smoke_test == 1)); then extra+=(--smoke-test); fi
    if [[ -n "$perception_socket" ]]; then extra+=(--perception-socket "$perception_socket"); fi
    "$host_python" -u robodojo_rua/agent/codex_agent.py --run-dir "$run_dir" --key-file "$key_file" \
        --socket "$agent_socket" --task "$task" --seconds "$agent_seconds" \
        --model "$model" --base-url "$base_url" "${extra[@]}" || agent_status=$?
else
    "$host_python" -u robodojo_rua/agent/direct_agent.py --run-dir "$run_dir" --key-file "$key_file" \
        --socket "$agent_socket" --task "$task" --seconds "$agent_seconds" \
        --model "$model" --base-url "$base_url" --general || agent_status=$?
fi

./robotctl observe --socket "$socket" > "$run_dir/final-state.json" || true

if ((agent_status != 0)); then
    exit "$agent_status"
fi
if ((smoke_test == 1)); then
    "$host_python" scripts/verify_run.py "$run_dir"
fi
