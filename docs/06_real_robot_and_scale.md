# 第 6 课：从玩具到真实机器人——数据、VAE、词表与算力

这一课不运行训练，只讲"如果真要做，哪些地方必须重做"。toy 的 64×64、8 帧、17 词词表只是用来验证张量和 loss 的。

## 1. 先看清 toy 和真实之间差在哪

| 维度 | toy | 真实抓放 |
|---|---|---|
| 分辨率 | 64×64 | 通常 ≥ 224×224，480p 很常见 |
| 帧数 | 8（可被 4 整除） | Wan VAE 要 4n+1：9 / 17 / 33 帧 |
| latent | 4 通道，压缩 4×/8× | Wan VAE 16 通道，同样 4× 时间 / 8× 空间 |
| 语言 | 17 个 token 的固定模板 | 开放词表，需要真正的 tokenizer/LLM 词表 |
| 数据 | 几何图形合成 | 真机、真相机、真手、真物体、真光照 |
| 标注 | 程序直接生成 | 人工或算法标注，有噪声，可能为空 |
| mask | 16×16 目标垫 | 目标区域/目标位置，标注协议必须先定死 |

## 2. 真实数据的 schema

一条样本至少要有：

```text
video:        可解码的 RGB 片段，固定 T/H/W 与 fps
target_mask:  和视频最后一帧对齐的 2D 二值图 [1, H, W]
instruction:  自然语言字符串（或多个可接受表述）
可选: robot_state, gripper_state, camera intrinsics/extrinsics, object ids, episode id
```

### 先把 mask 定义写进 dataset card

对"抓红块放到蓝垫"这种任务，下面几种 mask 都能叫"目标 mask"，但训练出来行为完全不同：

1. **目标容器/垫子的区域**（本仓库 v0.1 采用）；
2. **物体最终停稳后的轮廓**；
3. **所有可行落点的概率热图**。

还要写明：mask 对应哪一帧（最后一帧？固定参考帧？）、相机是固定还是运动、是否允许空 mask、是人工画框/分割/跟踪自动标注、各标注员的一致性如何。

### 数据划分里的坑

- 按 **episode / 场景 / 物体实例** 划分 train/val，不能把同一段轨迹相邻帧随机拆开；
- 留出没见过的颜色×位置组合、不同背景、不同起始位置，才能测组合泛化；
- 若相机移动，"最后一帧的像素坐标"与机器人基坐标系的关系会随相机位姿变化；v0.1 只监督图像空间 mask，默认相机固定或只评图像空间；
- **空 mask**：真实数据里没有目标区的帧或失败样本要有 presence 约束，否则 Dice 对全 0 很弱。

## 3. 把 tiny VAE 换成 Wan2.1 VAE

`wan_adapter.py` 已经提供了一个薄封装 `WanVAEAdapter`，接口与 tiny 相同：`encode`、`decode`、`latent_shape`。

要改的只有配置：

```text
frames   → 9 / 17 / 33（T = 4n+1）
latent   → 16 通道
latent 时间长度 = 1 + (T−1)//4
latent 空间 = H//8 × W//8
```

Wan VAE 的 latent 有 `latents_mean / latents_std`，adapter 默认把 latent 归一化后再送进 Transformer，解码前再反归一化。预训练 VAE 建议冻结（`--freeze-vae`），当作固定的视觉 tokenizer；不要一开始就微调它。

**token 数会爆**：toy 只有 `Nv=128`。例如 9 帧、480×480 → latent `3×60×60` → `Nv=10800`。自注意力的计算量随序列长度平方增长（`N=10800` 时 `N²` 上亿），再加上 `mask queries` 和 instruction，直接全注意力不现实。真实系统需要至少一种：

- 更低的分辨率 / 稳定 ROI 裁剪；
- 更大的 patch / 更强的时空 token 压缩；
- 分层或多尺度 encoder；
- 局部/稀疏注意力或 window attention。

这也是"把 π0 加进 3D 视频 VAE"最大的工程矛盾：视频 latent 的 token 数远超单张图片。

## 4. 语言词表与语言头

toy 的 `ToyVocab` 只有 17 个 id，且指令是 4 个模板。真实数据要：

- 换成真正的 tokenizer（BPE/SentencePiece）和词表，`vocab_size` 可能是几万；
- `token_embedding`、`lm_head` 和 `instruction_pos_embed` 相应变大；
- 或者直接用预训练 VLM/LLM 的 embedding 和 head，保留其语义先验；
- 真实 instruction 不是唯一字符串，评测不能只看 `exact_match`，还要看语义正确性/人工验收。

## 5. 真实训练的顺序建议

1. **先过拟合一小批**（2–4 条 clip）：loss 能降、mask 能重合、instruction 能复述——否则是模型/标签/形状问题；
2. 固定 VAE 冻结；先只在少量真实数据上训练 transformer 的两个头；
3. 加入更多场景、指令多样性；用独立 val episode 选 checkpoint；
4. 先看 mask IoU/Dice 和语言逐 token 准确率，再用真实画面可视化检查；
5. 显存不够时先缓存 VAE latent（冻结 VAE 的好处），而不是改模型结构。

## 6. 真实机器人上最容易被忽略的五个风险

1. **相机视角漂移**：mask 是图像空间监督，换机位/换相机时需要重标或加几何条件；
2. **标注噪声**：bounding box 不是 pixel mask；"目标垫区域"的人工标注也可能有 5–10 px 抖动；
3. **分布泄漏**：同一 episode 的帧进入 val，会让 IoU 虚高；
4. **动作语义 vs 目标位置**：自然语言指令可能只描述动作（"pick up the block"）而不说目标位置，监督信号会互相冲突（第 1 课讨论过）；
5. **空 mask / 失败示范**：要决定是丢弃还是用 presence head 表达"没有可行目标"。

## 7. 自测题

1. 如果真实片段有 33 帧、480×640，Wan VAE 的 latent 形状是多少？`Nv` 是多少？
2. 如果把 `image_size` 从 64 改成 480，`mask_queries` 数量会怎么变？为什么不能简单保留 64 个 query？
3. 真实数据里指令既有 "put the red block on the blue pad" 又有 "pick up red block"，二者对 mask 标签是否都合理？
4. 如果同一段视频的最后一帧被相机移动了，原来的目标 mask 标签还能直接用吗？还缺什么输入？

下一课：把这条路线的研究扩展（action expert、高分辨率 mask decoder 等）逐项列出，并给出可以做的小消融。
