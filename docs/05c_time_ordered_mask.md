# 05c：去字幕 mask 是逐帧有时间顺序的——这能怎样用于 3D 视频 VLA？

## 1. 你的去字幕代码确实是“mask 视频”

我重新读了 `huanjing/python-ai/sam2_training/` 和 `clients/codex` 的 mask 链路，确认你的输出不是一张静态 mask：

- `sam2_training/train.py` 的 Dataset 每个 clip 读 8 张图 + 8 张 `masks/{t:05d}.png`，返回
  `images [T,3,H,W]`、`masks [T,H,W]`；`batch()` 把它变成 `masks[:, None]`，即 `[T,1,H,W]`；
  训练 loss 对每一帧 `t` 分别算：`20×focal + dice + IoU 回归 + presence`，再对 8 帧取平均。
- `sam2_training/make_dataset.py` / `make_moving_dataset.py` 为每个时间步写入 `masks/{t:05d}.png`，
  T 帧有 T 张对齐的像素标签（含空帧）。
- `clients/codex` 的 `repair_mask` 也是逐帧输出：`records=[{frame, path, pixels}]`，每一帧一张
  ROI-local PNG；`color_match`、`restore_compose` 都按帧读取它。

所以你说的对：**它是有时间顺序的 mask 序列**，形状是 `[B,T,1,H,W]`（或按帧一堆 PNG）。
这和小仓库 v0.1 现在的 `mask_logits [B,1,H,W]`（只对应最后一帧的 goal region）是两种任务设定。

## 2. 为什么“有时间顺序”仍不能直接和 VAE latent 对齐

两边都有时间轴，但**时间轴的分辨率/语义不同**：

| | 你的字幕 mask | 3D VAE latent |
|---|---|---|
| 形状 | 每一帧 `H×W` 的像素 mask | 压缩后的 `T'×H'×W'` 个时空 token |
| 时间步长 | 原始视频帧，逐帧 | 4 帧一步（toy：8→2；Wan：`1+(T−1)//4`） |
| 时间语义 | 这一帧哪些笔画要擦 | 一个 latent 槽是若干帧压缩后的特征 |
| 用途 | 操作/替换的像素 support | 给 Transformer 的视频 memory |

因此**不能拿 `mask[t]` 去监督 `latent[t]`**（下标根本对不上）。
在 Wan 的约定里，一个 latent 帧对应“第一帧单独 + 之后每 4 帧一组”；本仓库 tiny VAE 里一个 latent 帧感受野约覆盖到 `4t'+3` 帧（且因果卷积会携带历史）。
做监督时你需要显式选择时间聚合协议，例如：

```text
slot 0 ← mask[0..3]         （取 OR / max / 均取最后一个时间步）
slot 1 ← mask[4..7]
...
```

或者用 Wan 的 `1 + (T−1)//4` 分组：第一个 latent 对第 0 帧，之后每 4 帧一组。
**选哪种要写进数据协议并保持一致**，不要默默做错位配对。

## 3. 如果要把本仓库改成“逐帧 mask 输出”

现在的 `mask_queries` 只有 `H'·W'` 个（空间网格），输出只有一张 mask。要输出时间序列 mask，需要改三处：

### 方案 A：slot 级 mask head

```text
mask_queries: [1, T'·H'·W', d]    （或 factorized：空间 query + 时间 slot embedding）
mask_hidden:  [B, T'·H'·W', d]
mask_logits:  [B, T', 1, H', W'] → bilinear 时间/空间上采样
```

训练目标用上面“每 4 帧聚合到 1 个 slot”的 mask；
inference 得到的是槽级 mask，再按帧复制或上采样。

但要注意：**一个槽里的 4 帧共用同一张 mask**，无法表达逐字出现/淡出这种帧级变化。
你的字幕数据里有很多淡入淡出帧，这个问题你在 SAM2 那边也遇到过。

### 方案 B：槽级底座 + 逐帧 refinement 头（推荐）

VAE latent 的时间压缩决定了它不适合独立表达每一帧的精细状态（即使复制 4 份跑 mask 头，输入特征也相同）。
更稳妥的是：

```text
槽级 VAE latent ─► slot mask logits  [B,T',H',W']
                              │（nearest/线性上采样到 T 帧）
                              ▼
每帧原始 RGB ─► 轻量 frame refiner：Conv2d/邻帧差分
                              │
                              ▼
                frame logits [B,T,1,H,W] → 逐帧 BCE/Dice
```

refinement 头可以看：当前帧 RGB、CLEAR/原视频差分、邻帧变化、槽级 logit。
最后一层零初始化 → 初始等于槽级 mask，之后再学逐帧修正。
这样时间顺序由 frame refiner 专门恢复，VAE 只提供粗时间语义。

### 方案 C：直接复用你的逐帧 mask 数据做辅助任务

你的 SAM2 数据集有精确的逐帧 mask、空帧、淡入淡出，可以用它做两种事：

1. **时间对齐预训练**：让 3D 视频 latent / mask decoder 先学“每一帧的像素支撑”这一 dense 预测，
   再迁移到机器人的 target-space mask；
2. **辅助 head**：主任务之外加逐帧 mask 监督（multi-task），帮助视频 token 保留时间/文字区域敏感性。

但注意：**字幕 mask ≠ 目标空间 mask ≠ 连续动作**。
逐帧 mask 是“哪里”的 dense 标签，不是关节轨迹；它不能替代 action expert/flow matching。
它可以给视觉 token 提供时间有序的监督信号，但不等于解决了动作顺序对齐问题。

## 4. 结论

- 你的判断是对的：去字幕输出是 `[B,T,1,H,W]` 的**时间有序 mask**；
- 本仓库 v0.1 输出的是**最后一帧的一张目标区域 mask**（`[B,1,H,W]`），这不是笔误，是任务定义；
- 要让 VAE latent 和这种逐帧 mask 配合：**先在时间上按 VAE 的压缩规律做 slot 聚合，再用逐帧 refinement（或时间 query）恢复帧级细节**；
- 如果需要的是**连续动作**，mask 的时间顺序仍然不能直接变成动作顺序，动作要用独立的 action expert + flow matching 来产生。

## 5. 时间顺序是谁提供的？因果卷积负责什么？

不是“因果卷积创造了时间顺序”。更准确的分工是：

| 组件 | 负责什么 | 不负责什么 |
|---|---|---|
| 5D tensor 的 `T` 维 | 保存输入帧的排列下标 0..T−1 | 不决定因果关系 |
| `CausalConv3d` | 限制信息流：时间 t 的输出只能读 ≤t 的输入（左侧 pad `k−s`）；卷积核沿时间滑动也会使用局部相邻帧 | 不生成绝对时间戳，不把顺序告诉 Transformer |
| 时间下采样（stride） | 决定压缩粒度与块对齐：tiny `z[t']` 对应到输入帧 `4t'+3` 的块（并带因果历史）；Wan 是 `1 + (T−1)//4` | 不天然提供位置编码 |
| Transformer 的 `video_pos_embed` | 让 self-attention 区分第几个时空 token；展平顺序是 time→H→W | 不提供因果性 |
| 文本的因果 attention mask 与位置编码 | 让指令有前后次序 | 与 VAE 卷积无关 |

**要点：**

- 如果去掉 `video_pos_embed` 并把 video token 顺序打乱，标准 self-attention 是置换等变的：它只看 token 集合，不知道“哪帧在前”。
- `CausalConv3d` 的“因果”只是：**输出 t 不偷看未来帧**，因此可以做流式/分块编码；它和“Transformer 能否知道时间顺序”是两件事。
- 逐帧 mask 模式里的时间顺序来自：`T'` 个 slot mask query 的顺序 + 时间上的插值/refiner（以及 `T` 帧目标的逐帧监听）；不是来自卷积本身。
- 连续动作的顺序同样不是 VAE 因果卷积给的：它来自 `H` 个 action token 的排列/位置编码与 flow-matching 监督。

### Wan2.1 的 Transformer 本身是双向的

不要把它和 Wan VAE 的 causal conv 混淆：

- 官方 [Wan2.1 `wan/modules/model.py`](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py) 的 `WanSelfAttention.forward` 调用 `flash_attention(...)` 时没有传 `causal=True`；`flash_attention` 的默认值是 `causal=False`，默认 `window_size=(-1,-1)` 是全序列 attention；
- `WanT2VCrossAttention` 对文本 context 的 cross-attention 同样没有 causal mask；T5 文本本身也是 encoder 表示；
- Wan DiT 用 3D RoPE（`rope_apply(..., grid_sizes=(f,h,w), freqs)`）编码帧/高/宽位置，所以即使 attention 是双向的，模型仍然知道时间顺序；
- 它的生成过程是扩散去噪：在一个去噪步内，整段噪声 latent 的所有 token 一起双向 attention；"时间上的先后"是循环去噪的 step，不是 token 的 causal 自回归；
- **VAE 的 causal conv** 只出现在像素↔latent 的编解码器里。两者可以同时成立：VAE causal + DiT bidirectional。
