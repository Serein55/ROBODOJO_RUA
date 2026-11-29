# RoboDojo-OpenRUA

用 OpenRUA 和 DeepSeek 控制 RoboDojo 的 ARX X5 双臂机器人，评测 11 个桌面操作任务。所有感知、规划与控制策略严格仅消费仿真公开导出的观测（任务说明、头部/双腕 RGB 图像、公开相机内外参、机器人本体状态与剩余步数），**零真值泄漏**，面向真机 ROS 2 可部署设计。成功率取各回合最终 `episode_success` 的平均值。

---

## 系统架构与最新能力

- **三路 Unix Socket 隔离架构**：Codex 沙盒（`bubblewrap`）与宿主隔离，仅通过只读公开帧目录与三个受控网关交互：
  - `/command.sock`：动作执行与公开状态查询（[ros_gateway.py](robodojo_rua/sim/ros_gateway.py)）
  - `/model.sock`：宿主转发 LLM 请求
  - `/perception.sock`（`--perception` 开启）：宿主非特权视觉感知服务（[perception_gateway.py](robodojo_rua/perception/perception_gateway.py)），集成 GroundingDINO + SAM 2.1 + Depth Anything V2（`bfloat16` + 本地缓存优先），仅读取公开帧，提供开放词分割、在线桌面仿射深度标定、双视角三角化、容器内腔测量（`measure_container`）和圆沿拟合（`measure_rims`）等工具（[perception_tools.py](robodojo_rua/agent/workspace_template/perception_tools.py)）。
- **最小全局 Prompt + 任务族 Skill 隔离**：[prompts.py](robodojo_rua/agent/prompts.py) 仅保留通用核心原语，任务族复合原语与领域知识完全隔离在 [skills/](robodojo_rua/agent/skills/)（`core.md`、`stack_and_order.md`、`bin_sort.md`、`rim_nesting.md`、`oriented_pack.md`、`precision_insert.md`、`hook_hang.md`、`tool_use_bimanual.md`）。
- **运动控制与安全增强**（[robot_tools.py](robodojo_rua/agent/workspace_template/robot_tools.py)）：
  - 实时腕部手眼外参导出（RTX 模式）与双视角三角化 / 立柱高度反推（`vertical_line_z`）；
  - 3D 障碍物禁行区与抬升优先绕障搬运；
  - 通用 6-DoF 手腕姿态规划（`reorient_in_hand`、`stand_upright`、`pick_and_stand_upright`、`radial_approach_yaw`）；
  - 连续余弦 S 曲线流式轨迹控制（`_stream_pose_path`，每步 `<= 1.1 cm`、`<= 8°`，仅在终点停稳）与空闲臂自动避让（`park`），大幅减少停顿式插补抖动和双臂碰撞。

---

## 运行

默认从相邻的 `../RoboDojo` 加载仿真，使用项目的 `.venv` 启动 agent；`--perception` 默认使用 `../miniconda3/envs/RoboDojo/bin/python` 加载视觉模型。完整相机评测需要支持 Isaac Sim RTX 渲染的 GPU 节点。

```bash
./run-task.sh --list-tasks
./.venv/bin/python robodojo_rua/agent/prompts.py --task insert_tubes --mode codex

# 推荐配置：Codex + 公开感知网关（支持独立 --perception-gpu 避免与仿真争抢显存）
export RUA_DEEPSEEK_KEY_FILE=/path/to/api-key
./run-task.sh --task stack_blocks --mode codex \
  --gpu 1 --perception --perception-gpu 0 \
  --seed 0 --layout 0 --renderer rtx --max-actions 0

# Direct 模式（仅调用注册函数）
./run-task.sh --task stack_blocks --mode direct --gpu 0 --seed 0 --layout 0
```

- **codex**：可在独立工作区编写 Python，调用 `robot_tools` / `perception_tools` 并查看图像；通过 `bubblewrap` 隔离宿主文件与网络。
- **direct**：仅能调用注册机器人函数；CPU 渲染仅提供头部视角，`make_toast` 需要 RTX。
- `--max-actions 0` 使用任务原生步数上限；可用 `--model`、`--base-url`、`--seconds`、`--perception` / `--no-perception`、`--perception-gpu`、`--keep-frames` 调整配置，详见 `./run-task.sh --help`。
- **磁盘空间自动清理**：每回合在三视角录像（`*_continuous_3view.mp4`）编码完成后，会自动清理中间原始帧（`observations/`、`video_frames/`、`video_output_frames/`、`video_cam_*.jpg` 及中间 `cam_head_*.png`），仅保留录像、首尾帧、JSON 结果与日志（约减少 90% 空间占用）；如需保留全部原始帧请加 `--keep-frames`，清理历史记录可用 `./.venv/bin/python scripts/prune_run_frames.py runs/*`。
- **并发注意**：默认 `ROS_DOMAIN_ID=81`（见 [ros-env.sh](scripts/ros-env.sh)），同机并行跑多个回合需显式隔离 `ROS_DOMAIN_ID`。

---

## 当前评测进展（Codex + DeepSeek + Perception）

以下为当前已实测的代表性单回合结果（均遵循零真值泄漏）：

| 任务 | 最佳已测结果 | 步数 / 上限 | 备注 |
|---|---|---|---|
| `align_blocks` | **Success** | 62 / 200 | 稳定通过 |
| `classify_objects` | **Success (100)** | 793 / 1100 | 通过 |
| `play_Xylophone` | **Success** | 154 / 500 | 通过 |
| `stack_blocks` | **Success (100)** | 394 / 550 | 升级感知与控制后由 `15 -> 100`，耗时缩短 3x |
| `stack_bowls_random` | `l0`: **Success (100)** / `l1`: `0` | 558 / 800 | `l0` 满分，但 `l1` 远端后中碗超出垂直下抓工作空间 |
| `insert_tubes` | **40 / 100**（插稳 2/3 管） | 454 / 500 | 通用腕姿规划实现 0 连续 IK 报错，受步数上限卡在最后一管 |
| `pack_objects_into_box` | **10 / 100** | 1300 / 1300 | 已能装入单物，跨箱搬运时前臂连杆易扫动纸箱 |
| `hang_mugs` | **0 / 100**（已多次精准贴近/单次挂上未归位） | 750~800 / 800 | 见下文核心瓶颈分析 |
| `make_toast` / `sort_nesting_dolls_by_size` / `sweep_blocks` | `0`（仅早期基线） | — | 尚未做针对性通用原语迭代 |

---

## 当前面临的核心问题

经过 `stack_bowls_random`、`pack_objects_into_box`、`insert_tubes`、`hang_mugs` 多轮实测复盘，当前系统存在以下 **5 类核心瓶颈**，直接限制多 layout 泛化与高难度精密任务的成功率：

### 1. 运动学可达性与连杆碰撞盲区
- **垂直下抓（`down_quat`）工作空间受限**：ARX X5 从肩部 `(±0.30, -0.45)` 出发，保持末端垂直朝下时水平有效半径仅约 `0.50 m`；在 `stack_bowls_random (layout=1)` 等场景中，落在桌面后中区域的物体无法直达，需要自动切换为前倾（`tilt_quat`）或跨臂/桌面预拉近策略。
- **仅校验末端（TCP）避障，缺少前臂/肘部连杆碰撞检查**：当前 3D 禁行区仅对夹爪中心做路径规划；在 `pack_objects_into_box` 等有高大障碍物（纸箱/杯架）的任务中，左臂伸向右侧区域时，即便末端高于障碍物，**肘部与前臂连杆仍可能扫翻箱子或撞歪架子**。
- **大角度轴向转腕受 J6 限位与连续 IK 约束**：持物旋转 `> 120°` 时，单次 SLERP 容易触发 J6 限位或反向绕行耗费过多步数，需要更稳健的对称角选择或自动两段转腕。

### 2. 低摩擦接触与无力控滑落问题
- **开环位置控制 + 低摩擦刚体易滑脱**：仿真中陶瓷杯、塑料管、薄壁碗表面摩擦较低且无触觉/力矩反馈。虽然连续 S 曲线流式控制（`_stream_pose_path`）已基本消除移动抖动，但**抓取瞬间偏心、提拉微滑（约 `0.5~1.5 cm` 重力下沉）、以及长距离横向变向时的惯性**仍会导致薄壁/曲面物体滑落或姿态漂移。
- **薄壁夹持后的状态判别脆弱**：碗沿、杯沿的夹爪闭合宽度仅 `0.015~0.04`，极易与“虚抓/仅夹到边缘”混淆，目前只能靠事后视觉核验发现，缺乏更早期的抓取稳固性判断。

### 3. 3D 视觉感知在细小/遮挡/斜视结构上的精度瓶颈
- **单目深度抹平悬空细杆**：Depth Anything V2 在 `hang_mugs` 的细木挂杆、`insert_tubes` 的细架孔位上会把前景细结构与背景桌面平滑混合（深度偏差可达数厘米），必须依赖多视角三角化或立柱几何约束。
- **斜视单视角对 `Z` / `Y` 耦合误差敏感**：头部相机俯角约 `30°`，在 `hang_mugs` 的穿孔对准中，高度差 `dz` 与前后差 `dy` 在图像 `v` 轴上高度耦合。哪怕定位仅偏 `1.5~2.0 cm`（且叠加提杯重力下沉），就会出现把手紧贴挂杆下沿滑过却未套住的情况，而 LLM 在单张斜视图下容易误判调整方向（如把偏低误判为偏高）。
- **关键几何语义依赖手工测量/LLM 读图**：杯子把手朝向、穿孔中心、倾斜角等细粒度 3D 关键点尚未自动化提取，仍靠 LLM 读图点选像素再反投，一旦像素点选偏差几个像素就会放大为厘米级 3D 误差。

### 4. 精密接触任务的闭环视觉伺服不足
- 目前的 `slide_and_release`、`insert_vertical` 主要依赖**开环轨迹 + 一次暂停静态检查**，缺少“边接近边基于腕部相机实时追踪目标孔/杆尖残差”的**连续视觉伺服（IBVS/PBVS）**。
- 在 `hang_mugs`（毫米级把手穿孔 + 30° 上翘挂杆）与 `insert_tubes`（窄口竖直插孔）中，仅靠开环起止点很难在所有随机 layout/物体尺寸下一次性严丝合缝。

### 5. Agent 规划效率、步数/时长预算与工程稳定性
- **目标排序与试错成本高**：在多物体任务（`hang_mugs`、`insert_tubes`、`pack_objects_into_box`）中，Agent 有时会先选需要大角度转腕或易干涉的难目标，耗尽 `300~500` 步或 `300s` 时长预算后才切到简单同侧目标，导致来不及收尾归位（`return_home` 未完成则直接影响终局计分）。
- **长链路交互延迟**：每轮调用 LLM + 写脚本 + 多次视觉核验，在 `800~1300` 步上限任务上通常耗时 `10~17` 分钟；若超时截断在归位前，已完成的子目标也无法得分。
- **多任务显存与环境依赖**：Isaac Sim RTX 渲染与感知模型（GroundingDINO + SAM 2.1 + DAv2，`bfloat16` 峰值约 `3.0 GB`）共卡易在显存紧张节点 OOM，需要显式通过 `--perception-gpu` 分卡运行。

---

## 结果与复现

每回合写入 `runs/<任务>.s<seed>_l<layout>.<模式>.<随机后缀>/`：
- `final-state.json`：读取最终 `episode_success` 与 `score`；
- `task-result.json`（codex）/ `policy-result.json`（direct）：记录步数、耗时和退出状态；
- `bridge.jsonl`、`perception.log` 与 `*_continuous_3view.mp4` 三视角录像供评测后复盘。
- 工具返回的 `ok` 仅表示机械动作完成，过程分和已执行动作数均不能代替终局判定。

[任务清单](tasks.yaml) · [任务策略](robodojo_rua/agent/prompts.py) · [技能文档](robodojo_rua/agent/skills/) · [动作工具](robodojo_rua/agent/workspace_template/robot_tools.py) · [感知网关](robodojo_rua/perception/perception_gateway.py) · [改进想法](改进想法.md)

`run-smoke.sh` 保留旧的联调和真值调试入口。单物体抓取记录可用 `scripts/verify_lift.py` 离线校验；这些调试结果单独统计。
