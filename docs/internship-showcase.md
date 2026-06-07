# 实习展示讲稿：B2W RL + ACT 机器人比赛项目

## 1. 项目概述

这是一个面向 Unitree B2W 轮足机器人和 Piper 机械臂的仿真比赛项目。项目目标是在 Isaac Sim / Isaac Lab 环境中完成机器人运动控制、机械臂动作预测和任务级决策，并最终封装成比赛接口可调用的 `AlgSolution`。

这个仓库整理成了适合实习展示的版本：包含最终推理代码、Isaac Lab 训练扩展、RL/ACT baseline、调试截图和短视频。面试时可以从“系统架构 - RL 训练 - ACT 推理 - 最终任务控制 - 结果展示”这条线来讲。

## 2. 问题背景

机器人平台由三部分组成：

- B2W 轮足底盘，用于快速移动和速度跟踪；
- Piper 机械臂，用于末端操作任务；
- head / end-effector RGB-D 相机以及 proprioception 状态输入。

这个项目的难点不是单独训练一个模型，而是把多个模块接起来：仿真任务注册、强化学习训练、模仿学习推理、动作尺度映射、视觉检测、状态机控制，以及比赛接口封装。

## 3. 系统架构

```mermaid
flowchart TD
    A["Isaac Sim / Isaac Lab"] --> B["自定义 atec_rl_lab 扩展"]
    B --> C["B2W 速度跟踪任务"]
    C --> D["RSL-RL PPO 策略"]
    D --> E["TorchScript policy.pt"]
    E --> F["demo/solution_rl.py"]

    G["示教数据 / baseline"] --> H["ACT DETR-VAE 策略"]
    H --> I["demo/solution_act.py"]

    J["Head RGB-D Camera"] --> K["黄色目标检测"]
    K --> L["有限状态机控制器"]
    L --> M["速度指令 overlay"]
    M --> F
    F --> N["比赛 action 输出"]
    I --> N
```

可以把整个系统理解成两层：

- 学习层：RL 负责底盘稳定移动，ACT 负责机械臂动作预测。
- 任务层：状态机负责把视觉目标转化为速度指令和阶段切换。

## 4. RL 底盘运动控制

### 环境搭建

项目使用 Isaac Sim 5.1.0 和 Isaac Lab 2.3.2，在 `source/atec_rl_lab` 下添加自定义 extension。B2W 速度跟踪任务的关键文件包括：

- `source/atec_rl_lab/atec_rl_lab/train/locomotion/velocity/config/wheeled/unitree_b2w/flat_env_cfg.py`
- `source/atec_rl_lab/atec_rl_lab/train/locomotion/velocity/config/wheeled/unitree_b2w/rough_env_cfg.py`
- `source/atec_rl_lab/atec_rl_lab/train/locomotion/velocity/config/wheeled/unitree_b2w/agents/rsl_rl_ppo_cfg.py`

平地训练环境注册为：

```text
ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0
```

训练命令：

```bash
python scripts/rsl_rl/train.py --task ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0 --headless
```

可视化验证命令：

```bash
python scripts/rsl_rl/play.py --task ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0 --load_run <run_name>
```

### PPO 配置

B2W flat policy 的 PPO 配置重点：

- `num_steps_per_env = 24`
- `max_iterations = 50000`
- actor/critic hidden dims 为 `[512, 256, 128]`
- activation 使用 `elu`
- `learning_rate = 1e-3`
- `schedule = adaptive`
- `gamma = 0.99`
- `lam = 0.95`
- `desired_kl = 0.01`

这些配置对应一个比较标准的 RSL-RL on-policy 训练流程，适合先得到稳定、可部署的底盘运动策略。

### 推理部署

导出的 TorchScript policy 放在 `demo/policy.pt`。`demo/solution_rl.py` 做了几件关键工程工作：

1. 从比赛环境的 `obs["proprio"]` 中切出 base angular velocity、gravity、joint position、joint velocity 和 previous action。
2. 重新拼接成训练时 policy 期望的 observation。
3. 将外部任务控制器给出的 `fixed_velocity_commands` 注入 policy 输入。
4. 把 12 维腿部 action 映射到比赛环境的完整 action vector。
5. 处理训练侧 action scale 和环境侧 action scale 的差异。

这部分是项目很重要的工程价值：不仅训练了策略，还把策略真正接到了比赛 runtime 里。

## 5. ACT 机械臂模仿学习

ACT baseline 位于 `demo/solution_act.py`。整体流程是：

1. 读取 checkpoint 中的 `norm_stats`。
2. 根据 checkpoint 判断是否启用 RGB backbone。
3. 使用 ResNet18 + Transformer + DETR-VAE 预测 action sequence。
4. 使用 30 个 action queries。
5. 用 temporal aggregation 平滑当前动作输出。
6. 将模型输出从归一化空间还原到环境 action 空间。

ACT 侧还加入了一个实用的启动流程：

- 前若干步输出 zero action，让环境稳定；
- 用 PD 控制把机械臂拉到 teleop home pose；
- 清空 action history；
- 再开始 ACT policy rollout。

这样做可以降低初始关节角偏差对模仿学习策略的影响，也更接近真实机器人部署时对 initial state 的要求。

## 6. RGB-D 感知与最终任务状态机

最终 `solution.py` 并不是简单调用 policy，而是在 RL locomotion 外面加入了目标搜索逻辑。

### 黄色目标检测

检测输入：

- `obs["image"]["head_rgb"]`
- `obs["image"]["head_depth"]`

检测逻辑：

- 将 RGB 兼容处理为 `uint8`；
- 用多组 RGB 阈值筛黄色区域；
- 使用 `min(R, G) - B` 作为黄色分数；
- 使用 normalized RGB ratio 降低光照影响；
- 如果有 OpenCV，则用 connected components 找最大黄色连通域；
- 如果没有 OpenCV，则回退到 NumPy 坐标均值；
- 在目标中心附近从 depth 图取 median patch 作为距离估计。

### 状态机

| 状态 | 行为 |
| --- | --- |
| `SEARCH_ROTATE` | 原地旋转，搜索黄色目标。 |
| `BLIND_FORWARD` | 长时间未发现目标时短距离前进，改变视角。 |
| `ALIGN_X` | 根据目标在图像中的水平偏差修正 yaw。 |
| `APPROACH` | 向目标前进，同时小幅修正 yaw。 |
| `STOP_NEAR_OBJECT` | 深度距离达到阈值后停止。 |

这种设计的优势是可解释、易调参、容易通过日志定位问题。比赛环境中视觉可能不稳定，使用显式状态机可以让系统在目标丢失、只看到物体边缘、深度无效等情况下有 fallback 行为。

## 7. 结果材料

仓库中保留了适合展示的轻量素材：

- `rl_baseline_taskb_b2wpiper.mp4`：RL 底盘运动策略评估。
- `act_baseline_taske_piper.mp4`：ACT + Piper 机械臂 baseline。
- `arm_primitive_test_b2wpiper.mp4`：机械臂 primitive 测试。
- `arm_index_test_b2wpiper.mp4`：机械臂 action index 验证。
- `head_rgb_step_*.png`：任务过程中头部相机观测。
- `head_yellow_overlay.png`：黄色目标检测 overlay。

这些素材可以在面试中快速证明：项目不是只有代码，还经历了可视化验证和调试闭环。

## 8. 工程取舍

### 为什么 RL 和状态机结合？

RL policy 擅长连续控制，但任务目标需要更明确的语义决策。状态机负责“找目标、对准、靠近、停止”，RL policy 负责把速度指令变成稳定运动。这样比完全端到端更容易调试，也更适合比赛时间有限的场景。

### 为什么 ACT 和底盘 RL 分开？

底盘移动和机械臂操作的数据分布、动作空间、训练目标都不同。底盘更适合 velocity-conditioned RL，机械臂轨迹更适合 ACT 这类模仿学习方法。分开训练和部署可以降低系统复杂度。

### 为什么不把完整压缩包直接传 GitHub？

原始压缩包包含训练日志、缓存、`.git` 和大文件，不适合作为展示仓库。当前版本保留核心源码、策略文件、媒体证据和技术说明，更适合面试官快速阅读。

## 9. 面试讲述要点

- 我在 Isaac Lab 中注册了 B2W 速度跟踪任务，并基于 RSL-RL PPO 训练底盘策略。
- 我处理了训练环境和比赛推理环境之间的 observation/action 格式差异。
- 我集成了 ACT 模仿学习 baseline，包括 RGB 预处理、action query、temporal aggregation 和归一化还原。
- 我用 RGB-D 黄色目标检测和状态机，把低层 locomotion policy 变成可执行的任务方案。
- 我通过 overlay 图片和短视频记录调试结果，方便展示系统行为和工程过程。

## 10. 后续改进方向

- 将手写黄色阈值替换为学习式检测或分割模型，提高光照和纹理鲁棒性。
- 让底盘移动和机械臂操作支持更紧密的调度，减少串行动作带来的时间损耗。
- 补充成功率、平均完成时间、碰撞率等定量指标。
- 为 observation slicing 和 action mapping 增加轻量单元测试，降低接口变更风险。
