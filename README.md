# RoboDojo-OpenRUA

用 OpenRUA 的 Codex 编程 Agent 控制 RoboDojo 中的 ARX X5 双臂，目标是在固定控制步数内完成 11 个桌面任务，并适应新的 seed 和 layout。Agent 在回合工作区写 Python，根据头部和双腕 RGB、相机标定、关节状态及夹爪开度决定下一步。物体定位、轨迹预演和执行守卫由宿主网关提供。当前实测覆盖见下方的[代表性结果](#代表性结果)。

## 相对上游的改动

本机使用 OpenRUA 0.33.1。上游已经支持 Codex、ROS 2、会话存储和 RoboTwin 的双 ARX X5。本仓库直接调用上游的 `CodexConversation`、`Session`、`Execution` 和 `SQLiteStore`，在其上增加以下三部分。[上游对照版本](https://github.com/terminalworld/OpenRUA/tree/1e460cdd6c9ac8e4533e216218f223aa1e951c39) · [本仓库会话入口](robodojo_rua/agent/codex_agent.py)

| 增量 | 本仓库提供的能力 |
| --- | --- |
| RoboDojo 接入与评测边界 | 统一启动 Isaac Sim、选择任务与布局、执行原生步数上限。公开观测按字段筛选，宿主单独归档评测结果。 |
| RGB 感知与受约束执行 | 三视角深度、细特征三角化、版本化障碍快照，以及考虑双臂、持物、剩余步数和归位的轨迹预演与执行。 |
| 面向操作的编程工作区 | 逐回合隔离 Codex，提供统一 Python 工具、11 份任务 Skill 和任务族原语，保存代码、图像、动作回执与模型会话以便复盘。 |

## 从观测到动作

```mermaid
flowchart LR
    A["Codex 沙盒<br/>Python 工作区与任务 Skill"]
    C["CPU 控制网关<br/>公开观测 · 预演 · 执行"]
    G["GPU 感知网关<br/>分割 · 深度 · 极线匹配"]
    S["RoboDojo / Isaac Sim<br/>双臂 · 相机 · 评测器"]
    H["宿主回合目录<br/>会话 · 录像 · 终局评分"]
    A -->|"observe / preview / run"| C
    A -->|"segment / query_points"| G
    C -->|"控制命令"| S
    S -->|"RGB、标定与本体读数"| C
    C -->|"公开帧"| G
    G -->|"带版本的障碍几何"| C
    G -->|"掩码、尺寸、点位与来源"| A
    C -->|"观测、预算与停止原因"| A
    S -->|"私有评测记录"| H
```

1. **启动与隔离。** 每个回合有独立目录、套接字和 Codex 工作区。宿主将初始头部网格图作为图像输入，并把公共帧目录只读挂载到沙盒。Agent 可在工作区写脚本，经公开控制或感知接口读图、发动作。仿真私有套接字、物体真值、评分和宿主运行目录均在沙盒之外。ROS 2 桥与工作区的 Unix RPC 共用 CPU 网关。[启动器](run-task.sh) · [沙盒挂载](robodojo_rua/agent/sandbox.py) · [公开观测字段](robodojo_rua/bridge/ros_gateway.py)
2. **从 RGB 量物体。** GroundingDINO 按文本找实例，SAM 2.1 输出掩码。工作区收集同一观测的头部、双腕图像及标定。独立感知卡上的 DA3 用相机内外参联合推理，再用可见桌面样本校正深度，按掩码几何上界限制异常高度。桌面参考来自首帧多视角估计，证据不足时报告名义桌高。测量输出携带深度来源、实际视角数、校正方式和截断标记。[工作区视觉接口](robodojo_rua/agent/workspace_template/robot_vision.py) · [DA3](robodojo_rua/perception/da3_backend.py) · [测量与校正](robodojo_rua/perception/perception_gateway.py) · [桌面估计](robodojo_rua/sim/table_plane.py)
3. **从像素量细特征。** 对枝尖、杯把边缘等局部特征，`query_points` 在辅助视角沿极线搜索，经单应变换比较 RGB 图像块，再对通过检查的对应点三角化。DA3 深度可辅助排除匹配到后方背景的点。匹配失败时返回深度回退来源。调用方能据此决定是否复核腕图、补视角或修正相对位姿。感知进程还将物体与手工标记整理成盒体、杆体等障碍。几何变化才会同步新的碰撞版本。[极线匹配](robodojo_rua/perception/epipolar_match.py) · [场景快照](robodojo_rua/perception/scene_model.py)
4. **先预演，再执行。** `rt.preview(plan)` 在 CPU 上做严格动作 schema 校验（拦截 `gripper`/`trajectory`/`move_ee` 未知或缺失字段），计算 IK、双臂和持物胶囊的扫掠碰撞、预计轨迹步数、回零开销及剩余额度，消耗 0 个控制步。支持 `support_ids`/`support_obstacle` 显式支撑面语义（末段下落仅放行持物胶囊接触指定支撑面，同时开启精确指尖胶囊检查）；`place_world` 与 `place_in_bin_world` 对高空自由空间搬运/撤离段优先 0 步预演快速 `space="joint"` 轨迹并在需要时自动回退笛卡尔。工作区可将返回的 `plan_digest`、`observation_id` 连同同一计划交给 `rt.run`。网关逐步执行，按适用守卫检查跟踪误差、开度和预算，并保存各臂持物状态供后续脚本接续搬运。[工作区运动接口](robodojo_rua/agent/workspace_template/robot_motion.py) · [CPU 执行器](robodojo_rua/bridge/motion.py) · [ARX X5 运动学](robodojo_rua/agent/workspace_template/arx5_kinematics.py)
5. **用回执决定下一段。** `execute_tube_macro` 将抓取、转正、搬运、相对视觉修正、插入和撤离纳入单管预算，同一 `attempt_id` 可跨脚本沿用截止步。`plan_hook_hang` 搜索挂杯姿态，`slide_and_release` 根据滑行中的实测夹爪开度决定是否中止。`pick_rim` 支持 0 步 12 方位角自动扫角与碰撞预检；`calibrate_tool_offset` 用多视角射线线性最小二乘标定手持工具末端偏移，`strike_points` 支持按网关上限自动分块连续敲击并返回纯 RGB 视觉触键反馈。RGB、`gap_mm` 和跟踪误差提供间接证据，不能直接测出接触力、承重或是否入座。通用契约和任务 Skill 指导 Agent 选物、视觉优先分类、检查视图和处理失败。[任务原语](robodojo_rua/agent/workspace_template/task_primitives.py) · [通用契约](robodojo_rua/agent/skills/core.md) · [任务策略](robodojo_rua/agent/skills/)

读取现有帧、查询深度和预演都不会推进仿真，但会占用墙钟时间。移动空闲腕以补视角、视觉伺服的位置修正，以及张爪、撤离和回零都会消耗控制步。

### 核心网关架构与实测效果图

![宿主侧纯 RGB 3D 感知网关](docs/images/rgb_3d_perception_gateway.png)

![CPU 轨迹预演与执行守卫网关](docs/images/cpu_motion_guard_gateway.png)

## 运行

在已配置的 Linux 宿主上，从仓库根目录运行。启动器默认从 `../RoboDojo` 加载任务，用 `../miniconda3/envs/RoboDojo/bin/python` 运行仿真和感知。可通过 `RUA_ROBODOJO` 和 `RUA_ROBODOJO_PYTHON` 覆盖这两个路径。宿主会话使用 `.venv/bin/python`。本地还需要可用的 Codex、Node、bubblewrap、ROS 2 Jazzy 和对应模型权重。ROS 和沙盒 Python 的准备逻辑位于 [scripts/](scripts/)。

```bash
./run-task.sh --list-tasks
./run-task.sh --help

# 示例卡号：GPU 0 用于 RTX，GPU 2 用于感知
./run-task.sh --task insert_tubes --seed 0 --layout 3 \
  --auth chatgpt --codex-home .runtime/codex-auth --model gpt-6.2-sol \
  --effort low --renderer rtx --gpu 0 --perception-gpu 2 --max-actions 0
```

- **模型与认证。** 示例显式选择 `gpt-6.2-sol`，并要求指定的 Codex 目录已有 `auth.json`。启动器的缺省配置为 `--auth api-key` 和 `deepseek-v4.1-flash-1017`。使用兼容 Responses API 的服务时，可传 `--base-url`、`--key-file` 和 `--model`。
- **深度后端。** `--depth-backend auto` 根据物理卡号选择。独立感知卡默认 DA3，在感知服务就绪前加载权重。省略 `--perception-gpu` 时感知与渲染共卡，默认 DAv2 以节省显存。可显式传 `da3` 或 `dav2`。深度后端由启动器选择，与 Codex 使用的模型独立。要确认某次测量确实走完三视角和桌面仿射校正，应查该回合 `perception.log` 中的 `mode=da3_3view_posed`、`views=3`、`calibration=table_affine` 及 `clamped` 计数。视角或桌面样本不足时须看该次回执。
- **DA3 文件。** 源码目录 `.runtime/da3_src` 或 `RUA_DA3_SRC` 应包含 `depth_anything_3/api.py`。项目验证过的权重为 `depth-anything/DA3NESTED-GIANT-LARGE-1.1`，修订号 `b2359bdf726fb44ef62acca04d629dcf158053e7`。将该版本的 `config.json` 和 `model.safetensors` 放在 `.runtime/da3_models/depth-anything/DA3NESTED-GIANT-LARGE-1.1/`，也支持本机 Hugging Face 缓存。[模型加载逻辑](robodojo_rua/perception/da3_backend.py)
- **预算与策略。** `--max-actions 0` 使用任务原生上限，`--seconds` 单独限制 Agent 墙钟时间。`--no-task-skill` 关闭本任务的专用提示，保留通用契约和工作区工具。`--practice` 允许 Agent 在当前工作区记录经验。

## 任务与控制预算

| 任务 | 操作 | 控制步上限 |
| --- | --- | ---: |
| `align_blocks` | 用三角尺推齐三个方块 | 200 |
| `classify_objects` | 将物体分类放入三个篮子 | 1100 |
| `hang_mugs` | 用杯把将三个杯子挂上架 | 800 |
| `insert_tubes` | 将三根管竖直插入架孔 | 500 |
| `make_toast` | 两片面包入槽后压下拨杆，要求 RTX | 1400 |
| `pack_objects_into_box` | 按朝向装入四件物体 | 1300 |
| `play_Xylophone` | 持槌从左至右敲击全部琴键 | 500 |
| `sort_nesting_dolls_by_size` | 将五个套娃从小到大排成一行 | 1050 |
| `stack_blocks` | 将三个方块稳定叠成塔 | 550 |
| `stack_bowls_random` | 在杂物间将三个碗正向套叠 | 800 |
| `sweep_blocks` | 双臂持刷、簸箕将方块扫入 | 1000 |

任务注册表将木琴以外的十项任务标记为需要回零。预算需覆盖最后的张爪和双臂返回初始位。任务规范、别名和上限以[任务注册表](tasks.yaml)为准。

## 代表性结果

下表列出历史单回合结果。首次插管 layout 3 和 layout 4 使用同一源码摘要、`gpt-6.2-sol`、`low` 和 DA3，可直接比较。layout 3 复测使用后续源码。现有样本不足以估计跨 seed、跨 layout 通关率。[改进记录与回执](改进方案.md)

| 任务 | Seed / layout | 结果 | 已用步 / 上限 |
| --- | --- | --- | ---: |
| `insert_tubes` | 0 / 3 | 40 分，未通关 | 440 / 500 |
| `insert_tubes` | 0 / 3，复测 | 官方 40 分，两管入孔、第三管留桌，双臂严格回零。[阶段耗步](改进方案.md#插管-layout-3-复测) | 406 / 500 |
| `insert_tubes` | 0 / 3，随动观察重试 | 官方 40 分，初始双视图标定零步，两管入孔，严格回零。[对照记录](改进方案.md#插管-layout-3-随动观察重试) | 405 / 500 |
| `insert_tubes` | 0 / 3，侧向入孔与双臂抓取复测 | 官方 100 分，三管入孔。配对抓取预演拒绝后由右臂完成。右臂尚未严格回零时回合结束。[复测记录](改进方案.md#插管-layout-3-侧向入孔与双臂抓取) | 453 / 500 |
| `insert_tubes` | 0 / 4 | 100 分，通关 | 458 / 500 |
| `pack_objects_into_box` | 0 / 1 | RoboDojo 官方 100 分，通关。桥接过程分为 0 | 1276 / 1300 |
| `pack_objects_into_box` | 0 / 2，改动前 | 官方 25 分，车和鞋入箱，严格回零 | 1244 / 1300 |
| `pack_objects_into_box` | 0 / 2，入口策略复跑 | 官方 50 分，车、鞋和锤子经正面入箱，严格回零 | 1211 / 1300 |
| `make_toast` | 0 / 3 | 本次人工中止时官方 25 分，首片入远槽，第二片搬运滑落。[原线程访谈与修订](改进方案.md#烤面包-layout-3-中止与改进) | 627 / 1400 |
| `make_toast` | 0 / 3，复测 | 官方 100 分，两片入槽，拨杆压下，回零途中结束。[同布局复测](改进方案.md#烤面包-layout-3-复测) | 557 / 1400 |
| `sweep_blocks` | 0 / 0 | 官方 0 分，两块粉色积木入盘，黄块留在唇口外，严格回零 | 969 / 1000 |
| `sweep_blocks` | 0 / 0，唇口复核策略复跑 | 官方 100 分，三块全部入盘。双爪全开，双臂回零途中回合结束 | 863 / 1000 |
| `hang_mugs` | 0 / 0 | 100 分 | 674 / 800 |
| `hang_mugs` | 0 / 1 | 中止时 40 分 | 621 / 800 |
| `sort_nesting_dolls_by_size` | 0 / 0、0 / 1 | 两个回合均记录成功 | 1034、881 / 1050 |
| `play_Xylophone` | 0 / 3 | 通关（`episode_success: true`，多视角槌头标定 + 纯视觉触键复核 + 分块连敲） | 406 / 500 |
| `stack_blocks` | 0 / 3 | 官方 100 分，通关（三层居中叠稳并严格回零） | 485 / 550 |
| `stack_bowls_random` | 0 / 3 | 官方 100 分，通关（杂物中三碗套叠，含腕视歪碗自检扶正） | 656 / 800 |
| `classify_objects` | 0 / 1 | 官方 40 分，6 件分类全对、入篮 5 件，末笔因预算不足释放回零 | 1071 / 1100 |
| `classify_objects` | 0 / 5 | 官方 100 分，通关（视觉优先分类 + `place_in_bin_world` 关节加速） | 1044 / 1100 |

早期 s0/l0 记录中，`align_blocks`、`classify_objects`、`play_Xylophone`、`stack_blocks` 和 `stack_bowls_random` 已通关。`make_toast` 的 s0/l3 历史记录为 504 步、中止时 50 分。装箱两次实测的回执和原线程访谈见 [layout 1](改进方案.md#装箱-layout-1-原线程访谈)、[layout 2](改进方案.md#装箱-layout-2-实测与原线程访谈) 和[同布局入口策略复跑](改进方案.md#装箱侧面与正面入口复跑)。扫块的交接、扫向和入盘验证见[原线程复盘](改进方案.md#扫块-layout-0-skill-验证)。

## 定位代码与复盘

| 入口 | 适合查什么 |
| --- | --- |
| [agent/](robodojo_rua/agent/) | 会话启动、凭据配置、沙盒挂载、提示词和任务 Skill |
| [robot_tools.py](robodojo_rua/agent/workspace_template/robot_tools.py) | 沙盒内 `import robot_tools as rt` 可用的运动、视觉和任务原语 |
| [perception/](robodojo_rua/perception/) | 实例分割、深度后端、极线匹配与回合内的障碍快照与版本 |
| [bridge/](robodojo_rua/bridge/) | 公开观测、RPC 与 ROS 2 接入、碰撞和预算执行守卫 |
| [sim/](robodojo_rua/sim/) | RoboDojo 回合生命周期、相机帧、动作下发、录像与私有评测 |
| [scripts/](scripts/) | 环境准备、录像编码、帧清理和已完成或中止回合的结果汇总 |

回合输出到本机 `runs/<任务>.s<seed>_l<layout>.codex.<后缀>/`。用 `python scripts/summarize_runs.py runs` 汇总已有记录。`task-result.json` 记录终局成功标记、分数和步数。`perception.log` 可核实实际深度路径。`bridge.jsonl`、`codex.events.jsonl`、`conversation.sqlite`、`workspace/` 与三视角录像用于对照模型决策和真实执行。缺终局回执的回合单独标记。默认在录像生成后清理中间帧，逐帧复盘时可在启动前传 `--keep-frames`。本机运行环境、认证和回合归档均由 Git 忽略。
