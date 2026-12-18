# 第 7 课：研究路线——从"目标 mask + 指令"到可执行动作

v0.1 只做两件事：预测目标空间 mask、预测自然语言指令。它不输出可执行动作。这一课按优先级列出下一步能做的扩展和最小消融。

## 1. 第一优先级：补 action expert（flow matching）

π0 的 action expert 做的事：从高斯噪声出发，用 flow matching/conditional flow 去噪，生成未来一段连续动作 chunk。我们的仓库目前没有 `state` 输入、没有动作头，也没有动作标签。

最小改造思路：

1. 在输入侧加 `state_tokens`（关节角、夹爪状态等），与 video tokens 拼接；
2. 加一组可学习的 `action_tokens`（每个 token 对应未来一个时间步的一组关节）；
3. 动作分支读取 video tokens + state tokens（以及已有文本摘要），用另一个前馈头/专家权重输出速度场 `v_θ(action_t, t, context)`；
4. 训练目标：`x_t = (1−t)·noise + t·action` 之类的线性插值，回归目标速度 `action − noise`，用 MSE；
5. 语言指令可以用 teacher forcing 或作为条件；评估要按 action error / rollout success，不是 token accuracy。

这样输出就变成三件事：目标 mask、instruction、action chunk。注意动作是**连续值**，不要硬套语言 cross entropy；π0 官方代码用的是 action expert + flow matching。

## 2. Mask 分支的升级（按收益排序）

### 2.1 高分辨率 mask decoder

当前：`mask_head → 8×8 → bilinear → 64×64`，边缘会糊。可加：

- 多尺度 VAE 中间 feature（skip connection）融合；
- 类似 Mask2Former/SAM2 的像素解码器：逐步上采样 + 3×3 conv + 与 query 交叉注意；
- 在字幕带/桌面区做 ROI 裁剪后再上采样，提升有效分辨率。

### 2.2 presence / objectness / IoU 辅助头

- `presence`：这张图有没有目标区域？空 mask 时用 BCE 监督；
- `objectness`/`IoU`：给预测 mask 一个质量分数，推理时用来过滤或者排序；
- 这些头共享 mask query hidden state，只多几个线性层。

### 2.3 几何条件

- 相机内参/外参、机器人基座坐标、多视角；
- 目标 mask 画在图像空间还是 BEV/3D？如果要"3D 目标空间"，可以加 3D query 或深度头。

## 3. 时间建模与实时化

- 当前视频 tokens 双向可见，是 offline 设定；在线机器人要看**过去/当前**帧，需要把 video token 的时间可见性改成 causal（每帧只能看自己和之前的帧）；
- 逐帧 mask 的下游需求：如果是"每一步该往哪里看"的 affordance，要加时间维的 mask head；v0.1 只有最后一帧的单张 mask；
- 3D VAE 的 4× 时间压缩让逐帧输出很粗，需要逐帧 refinement 头或在解码端上采样——这是你的字幕 mask 经验里已经遇到的同一类问题。

## 4. 推荐的消融实验清单（一次只改一个变量）

| 编号 | 改动 | 观察指标 | 想回答什么 |
|---|---|---|---|
| A | 去掉 `allowed[i,m]`（文字不看 mask queries） | 语言 loss、生成 exact、mask IoU | mask 表示是否真的帮助了语言 |
| B | 把 mask queries 换成 video tokens 直接线性头 | 参数量、mask IoU | query 头的必要性 |
| C | 把 mask loss 的 Dice 权重设 0 | mask IoU/Dice | Dice 是否真的缓解稀疏前景 |
| D | `image_size` 64→128→256 | 参数量、显存、mask 边界 | 分辨率瓶颈 |
| E | VAE 冻结 vs 端到端微调 | 训练成本、重建误差、IOU | tokenizer 微调值不值 |
| F | 只给最后一帧 vs 给完整 8 帧 | mask IoU / instruction | 时序信息贡献 |
| G | 交换 instruction token（保持视频不变） | mask logits 差值 | 是否泄漏文本（应为 0） |
| H | 合成模板数 4→更多，或加入真实数据 | 生成 exact / 人工验收 | 泛化与数据配方 |

## 5. 长期方向

- **π0.5 式分层**：先输出高层的子任务/文字，再以它为条件输出动作；
- **多任务共享 trunk**：掩码、指令、动作、抓取点共享同一视觉记忆；
- **跨 embodiment**：不同机械臂、不同相机，用 state prompt 或 adapter；
- **可验证性**：生成动作后是否真的把物体放到 mask 区域？闭环成功率最终才是金标准；
- **数据引擎**：如何自动产生目标 mask 标签、如何过滤失败示范、如何避免把旧模型的错误当监督（伪标签循环）。

## 6. 自测题

1. 为什么 action expert 不能直接用语言 cross entropy 训练？动作和 token 的概率分布有什么差别？
2. 如果加 action tokens，它们应该能看哪些 token？video tokens 还能看它们吗？用一张可见性表画出来。
3. 你的字幕 mask 是逐帧的 2D 小 mask，本仓库是最后一帧的一张目标区域 mask。若要把"逐帧 mask"加入这个模型，最小改动是什么？
4. 设计一个只改一个变量的实验，证明 3D VAE 的 temporal compression 对 instruction 学习有贡献。
