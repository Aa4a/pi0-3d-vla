# 第 0 课：课程地图与学习路线

## 这门课要解决什么

给你一段机器人示范视频：机械手抓住一个物体，把它移动到目标位置。模型要同时回答两个问题：

1. **去哪里？** 输出一张和目标帧对齐的二维空间 mask，标出动作的目标区域。
2. **做什么？** 输出一句自然语言指令，例如 `put the red block on the blue pad`。

这个问题和“图像分类”最大的区别是：信息在**时间**里。抓取瞬间、物体运动轨迹、最终停下的位置，都可能影响答案；所以我们要讨论 3D 视频 VAE、时空 token 和跨 token attention。

## 一句话架构

> 3D 视频 VAE 把视频变成时空 latent tokens；这些 tokens 和可学习的 mask queries、指令 tokens 一起进入一个 Transformer。mask queries 在同一个联合 self-attention 里读视频记忆（信息流等价于 query 对 memory 的 cross-attention，但没有独立 cross-attention 子层）后输出目标 mask；指令 tokens 用因果语言建模输出文本。

先看：[架构图详解](05a_architecture_diagram.md)（VAE 怎么加、Transformer 怎么改、要不要 VAE decoder）。完整的 token 布局与可见性规则见 [README 的模型结构](../README.md#模型结构读完这一段就能看懂全仓库) 和 [第 3 课](03_pi0_to_video_vla.md)。新增的 prompt-conditioned timed-plan 任务见 [05f](05f_prompt_conditioned_plan.md)。

## 8 课路线

| 课 | 核心问题 | 读哪里 | 学完的检验标准 |
|---|---|---|---|
| 1. 问题与数据 | 输入输出张量是什么？mask 到底表示什么？ | [01_problem_and_data.md](01_problem_and_data.md)、`synthetic.py` | 能解释 target-space mask 与分割 mask 的区别；能自己写出一个 batch 的 shapes |
| 2. 3D 视频 VAE | 视频怎么变成 token？为什么是 causal？ | [02_3d_video_vae.md](02_3d_video_vae.md)、`vae.py` | 能手推 `8×64×64 → 2×8×8`；能解释 stride=2 时为什么 pad 是 `k-s` |
| 3. 改造 Transformer | π0 原来做什么？我们改了哪里？ | [03_pi0_to_video_vla.md](03_pi0_to_video_vla.md)、`model.py`、`transformer.py` | 能画出三种 token 的 attention 可见性矩阵，并说明为什么 mask 分支不能读文本 |
| 4. 损失与指标 | 两个输出怎么一起训练？指标怎么不骗人？ | [04_training_and_losses.md](04_training_and_losses.md)、`losses.py`、`metrics.py` | 能解释 `labels` 为什么左移；能区分 teacher-forced exact 与自由生成 exact |
| 5. 完整前向 | 从一段手抓视频到 mask + 指令，张量怎么一步步变？ | [05_forward_walkthrough.md](05_forward_walkthrough.md)、`vae.py`、`model.py`、`transformer.py` | 能合上书写出每个张量的形状，解释结构化 attention 与两个输出头 |
| 6. 真实机器人 | 玩具和真实数据差多远？ | [06_real_robot_and_scale.md](06_real_robot_and_scale.md)、`wan_adapter.py` | 能列出一份真实数据的 schema 和至少 5 个工程风险 |
| 7. 研究路线 | 下一步怎么发论文/做系统？ | [07_research_roadmap.md](07_research_roadmap.md) | 能提出一个只改一个变量的消融实验 |
| 8. 对照你的去字幕 | SAM2 的 mask 经验怎么迁移？ | [08_from_your_subtitle_mask.md](08_from_your_subtitle_mask.md) | 能说清保留了什么、去掉了什么、为什么 3D 版本更容易/更难点在哪 |

## 三种读法

### 读代码路线（不需要 GPU，不需要装 PyTorch）

1. 先看 `README.md` 的模型结构，建立全局图；
2. 读第 2 课，对照 `src/pi0_3d_vla/vae.py` 的 `CausalConv3d` 和 `TinyCausalVAE`；
3. 读第 3 课，对照 `src/pi0_3d_vla/model.py` 的 `forward()` 和 `transformer.py` 的 `build_structured_attention_mask()`；
4. 读第 4 课，对照 `losses.py`；
5. 读第 8 课，对照你的 `sam2_training/train.py`。

### 动手路线（可选；本轮教学不执行代码）

本轮只做原理与架构教学。下面命令只是将来你自己验证时用，命令的说明见 `src/pi0_3d_vla/train.py` 与 `infer.py` 顶部 docstring：

```text
pytest
python -m pi0_3d_vla.train_vae --steps 200 --out runs/vae_tiny     # 可选
python -m pi0_3d_vla.train --steps 300 --batch-size 16 --out runs/tiny
python -m pi0_3d_vla.infer --checkpoint runs/tiny/checkpoint.pt --out artifacts/demo_prediction.png
```

### 研究路线

直接看 [第 7 课](07_research_roadmap.md)：把语言头之后补上 flow matching action expert，把 bilinear 上采样换成高分辨率 mask decoder，再把 tiny VAE 换成 Wan2.1。

## 读之前先知道的边界

- 本仓库的**玩具数据**是几何图形合成视频，只用于验证模型结构和训练管线，不代表真实机器人性能；
- v0.1 输出的是**自然语言指令**，不是可执行的低层动作；π0 官方输出的是 action chunks（连续动作），这部分的差异在第 3、7 课会讲清楚；
- 本仓库写于无本地 PyTorch 的教学环境：语法和静态检查已通过，测试与训练留给有 PyTorch 的机器 / CI；不伪造训练曲线或预测图；
- 不要把你粘贴到聊天里的任何 token 写进仓库、README、日志或 git remote。若 token 曾经出现在聊天/截图中，建议用完后在 GitLab/GitHub 设置里撤销并重新生成。

## 每课建议的思考题

1. 如果目标 mask 改成“动作完成后物体的轮廓”，标签和现在的“目标垫子区域”有什么不同？需要改 loss 吗？
2. 如果把整个视频顺序打乱，哪些输出会受影响？这说明了视频时序信息的哪一部分是必要的？
3. 如果推理时只能看到视频的前 4 帧，你还能预测最终目标 mask 吗？这对应 causal 还是 non-causal 的模型设计？
4. 如果把 mask queries 从可学习参数换成“最后一帧每个空间位置的特征”，模型会更简单还是更难训练？
5. 为什么语言分支用因果 attention，而 mask 分支对整段视频双向可见？

> 读完一课可以只改一个小变量做实验（例如 `d_model=64`、`n_layers=2`、去掉 Dice loss），观察 loss 和验证 IoU 的变化。小步、单变量，是这个仓库推荐的学习习惯。
