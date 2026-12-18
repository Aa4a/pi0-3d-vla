# 第 8 课：对照你的去字幕 mask——哪些经验能搬过来

你在 `huanjing/python-ai` 里做的是"给定字幕视频，预测/生成逐帧要擦除的字幕 mask"。本仓库做的是"给定机器人抓放视频，预测最后一帧相机视角下的目标区域 mask"。两者都是视频条件 mask 预测，但语义、时间粒度、监督信号不同。这一课只做架构层面的比较。

## 1. 你的 SAM2 去字幕实现（要点）

- 输入是一段 2D 字幕视频；
- 用首帧框/prompt 编码器提供 prompt；
- 冻结 image encoder（Hiera Large），训练 mask decoder、memory attention、memory encoder、object pointer 等小模块；
- `prompt token` 作为 query 读图像/记忆特征，mask decoder 输出**逐帧** 2D mask；
- 目标是字幕字形/描边，通常由 OCR/CV 或人工提供；训练集包含空帧、淡入淡出、移动字幕等。

核心直觉：**强视觉 tokenizer 冻结 + 一侧是视觉 memory，另一侧是 query，query 读 memory，mask 用监督直接学。**

## 2. 本仓库保留了什么

| SAM2 去字幕 | pi0-3d-vla |
|---|---|
| 冻结强 image encoder | 冻结视频 VAE（toy 可先预训练再冻结） |
| prompt token / mask token 当 query | 可学习的 `mask_queries` |
| query 对视觉特征做 cross-attention | query 与 video tokens 在同一个 self-attention 里，带结构 mask（等价于 query 对 memory 的注意力） |
| mask decoder 输出 2D mask，直接监督 | mask_head → 2D mask，BCE + soft Dice 直接监督 |

## 3. 改变了什么，为什么

1. **从"逐帧 mask"变成"最终目标空间 mask"**：这是任务定义的改变，不是模型偷懒。机器人要知道"去哪儿"，而示范视频的结果帧给出了目标区域。很多机器人任务只需要一张 mask，而不是每帧字幕的轮廓。
2. **去掉了 prompt**：这里不需要用户画框，目标区域要从视频里学。如果保留首帧框 prompt，那是 "prompt-conditioned segmentation" 的另一条线。
3. **2D image encoder → 3D 视频 VAE**：全视频的时空 latent token 都是 memory；query 可以看到所有帧（v0.1 offline 设定）。
4. **加了语言分支**：同一个 trunk 还要输出 instruction，这是 SAM2 去字幕没有的；两条分支通过结构化 attention 控制谁能看谁。
5. **时间粒度粗**：VAE 的 4× 时间压缩让 token 时间分辨率远低于字幕 SAM2 的逐帧 memory。要逐帧 mask 就需要额外的 refinement 头或在解码端上采样。
6. **空间分辨率**：mask 来自 8×8 latent 的 bilinear 上采样，边缘比 SAM2 的 mask decoder 粗；后续需要多尺度 decoder 或 ROI。

## 4. 你的经验里可以直接迁移的

- **先定义清楚 mask 语义**（目标区域 vs 物体最终轮廓），不要混标签；
- **空 mask / 空帧要有 presence 约束**（你在字幕训练里已经用 presence/IoU 头处理字幕消失）；
- **拒绝伪标签循环**：如果 target mask 来自上一版模型预测，旧模型漏掉的地方永远不会被监督；字幕项目里你已经踩过这个坑；
- **按源片段/视频隔离验证集**，不要同一段轨迹的相邻帧进 train 和 val；
- **验证看最终回贴后的结果，不只看 mask IoU**：字幕里是"回贴后残字率"，这里是"目标区域是否合理、指令是否描述了正确动作"；
- **处理淡入淡出与低对比**：字幕中的细边/半透明，在这边对应细笔画/目标区域边缘在低分辨率 latent 中被平均掉。

## 5. 不能直接迁移的

- SAM2 的 memory bank 和逐帧传播专门服务"同一物体在时间上延续"；这里目标区域只由最终帧的语义决定，无需显式 memory bank；
- 字幕的 OCR/CV 先验在机器人里没有对应物；不要为 mask 预测加一个"OCR-like"的硬先验；
- 字幕 mask 的像素级标签可以通过文本渲染精确得到；机器人目标 mask 往往需要人工/仿真/跟踪标注，噪声更大。

## 6. 自测题

1. 如果把本仓库的 mask 分支改成"逐帧预测"，需要改哪些张量形状和哪几处代码？
2. SAM2 的 `memory attention` 和本仓库的 `mask_queries → video tokens` 在信息流上有什么相似与不同？
3. 为什么说本仓库没有 prompt，但 mask query 仍然是一种"query"？
4. 你的字幕训练里用过 presence/IoU 辅助损失，如果要给本仓库加，最小改动是什么？
