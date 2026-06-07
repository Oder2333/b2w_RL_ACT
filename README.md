# B2W RL + ACT 机器人比赛项目

> 面向 Unitree B2W 轮足机器人 + Piper 机械臂的仿真比赛项目。项目将强化学习运动控制、ACT 模仿学习、RGB-D 感知和任务级状态机组合成一个可部署的比赛方案。

![Head camera with target overlay](head_yellow_overlay.png)

## 项目亮点

- 在 Isaac Sim / Isaac Lab 中搭建 B2W 训练环境，并注册自定义平地速度跟踪任务。
- 使用 RSL-RL PPO 训练可导出的 B2W 底盘运动策略，实现稳定移动与速度指令跟踪。
- 集成 ACT 模仿学习基线，使用 DETR-VAE、ResNet18 视觉编码和 temporal action aggregation 完成机械臂动作预测。
- 在最终 `solution.py` 中实现基于头部 RGB-D 相机的黄色目标检测、水平对准、靠近与停止逻辑。
- 将训练配置、推理代码、调试截图和短视频整理为适合 GitHub 展示和实习面试讲解的项目包。

## 展示素材

| 内容 | 预览 |
| --- | --- |
| 头部 RGB 相机 | ![Head RGB](head_rgb.png) |
| 末端 RGB 相机 | ![EE RGB](ee_rgb.png) |
| 黄色目标检测调试图 | ![Yellow overlay](head_yellow_overlay.png) |

视频结果：

- [RL 底盘运动 baseline](rl_baseline_taskb_b2wpiper.mp4)
- [ACT + Piper 机械臂 baseline](act_baseline_taske_piper.mp4)
- [机械臂 primitive 测试](arm_primitive_test_b2wpiper.mp4)
- [机械臂 action index 测试](arm_index_test_b2wpiper.mp4)

## 技术栈

- 仿真平台：Isaac Sim 5.1.0，Isaac Lab 2.3.2
- 强化学习：RSL-RL PPO，PyTorch，TorchScript policy export
- 模仿学习：ACT，DETR-VAE，ResNet18 visual backbone，Transformer decoder
- 机器人平台：Unitree B2W + Piper arm
- 传感器输入：head RGB-D，end-effector RGB-D，proprioception
- 比赛接口：`AlgSolution.predicts(obs, current_score)`

## 仓库结构

```text
.
|-- solution.py                         # 最终任务级解决方案入口
|-- demo/                               # 推理服务、RL/ACT baseline、Docker demo
|   |-- solution_rl.py                  # TorchScript RL 底盘策略推理
|   |-- solution_act.py                 # ACT 机械臂策略推理
|   |-- server.py                       # FastAPI 推理服务
|   `-- policy.pt                       # 轻量导出的 RL policy
|-- source/atec_rl_lab/                 # Isaac Lab extension 和训练配置
|   `-- atec_rl_lab/
|       |-- train/locomotion/velocity/  # B2W 速度跟踪训练任务
|       |-- train/act/                  # ACT 模型组件
|       |-- tasks/task_b/               # Task B 环境、奖励和终止条件
|       `-- utils/cartesian_controller.py
|-- docs/internship-showcase.md         # 面试/实习展示详细讲稿
|-- *.png                               # RGB-D 截图和感知调试图
`-- *.mp4                               # 评估和调试视频
```

本地原始压缩包、Word 文档、PDF 资料和训练日志已通过 `.gitignore` 排除，避免仓库过大，也让 GitHub 首屏更清晰。

## 系统架构

```mermaid
flowchart LR
    Obs["RGB-D + Proprioception"] --> Perception["黄色目标检测"]
    Perception --> FSM["任务状态机: Search / Align / Approach / Stop"]
    FSM --> Cmd["底盘速度指令"]
    Cmd --> RL["RSL-RL 运动策略"]
    Obs --> ACT["ACT 机械臂策略"]
    RL --> Action["Full Robot Action"]
    ACT --> Action
```

## RL 底盘运动控制

底盘策略被设计为 B2W 平地速度跟踪策略。训练侧在 Isaac Lab 中注册自定义 Gym 环境：

```python
gym.register(
    id="ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "...flat_env_cfg:UnitreeB2WFlatEnvCfg",
        "rsl_rl_cfg_entry_point": "...rsl_rl_ppo_cfg:UnitreeB2WFlatPPORunnerCfg",
    },
)
```

训练与可视化命令：

```bash
python scripts/rsl_rl/train.py --task ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0 --headless
python scripts/rsl_rl/play.py --task ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0 --load_run <run_name>
```

导出的策略在 [`demo/solution_rl.py`](demo/solution_rl.py) 中加载。该模块负责从比赛环境的 `proprio` 中重建训练时的 policy observation，并将 12 维腿部策略输出映射回完整机器人 action vector。

## ACT 机械臂策略

[`demo/solution_act.py`](demo/solution_act.py) 展示了 ACT 推理流程：

- 从 checkpoint 中读取 state/action 归一化统计量；
- 将 RGB 输入 resize 到 `224 x 224`，并使用 ImageNet mean/std 归一化；
- 使用 ResNet18 + Transformer + DETR-VAE 输出多步动作序列；
- 使用 30 个 action queries 和 temporal aggregation 平滑动作；
- 在正式 rollout 前增加 zero action 和 home pose 过渡，减少初始位姿偏差。

这部分可以体现对模仿学习策略部署细节的理解：模型结构之外，还需要处理观测格式、动作尺度、时序聚合和初始状态稳定性。

## 最终任务控制器

最终 [`solution.py`](solution.py) 在 RL policy 外层加入了一个可解释的任务状态机：

1. `SEARCH_ROTATE`：原地旋转搜索黄色目标。
2. `BLIND_FORWARD`：长时间看不到目标时短距离前进，改变视角。
3. `ALIGN_X`：根据目标在头部相机中的 x 方向偏差修正 yaw。
4. `APPROACH`：保持目标居中的同时缓慢靠近。
5. `STOP_NEAR_OBJECT`：深度距离小于阈值时停止。

黄色目标检测结合了 RGB 阈值、颜色比例和连通域筛选；深度图在目标中心附近取 median patch，用于判断减速和停止。这种“学习策略 + 规则状态机”的组合，比单纯端到端策略更容易调试，也更适合比赛中处理局部可见、遮挡和观测抖动。

## 项目能体现的能力

- 能够搭建机器人仿真训练环境，并把任务注册到 Isaac Lab / Gym 工作流中。
- 熟悉 RL policy 从训练、导出到比赛推理接口的完整链路。
- 理解 ACT/DETR-VAE 这类模仿学习方法的模型输入、动作输出和时序推理方式。
- 能够处理真实工程里的 observation slicing、action scaling、policy wrapper 和 fallback 控制逻辑。
- 会用截图、overlay 和短视频沉淀调试证据，让项目更容易被面试官快速理解。

详细讲解稿见：[docs/internship-showcase.md](docs/internship-showcase.md)。
