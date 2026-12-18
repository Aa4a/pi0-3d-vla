# 第 5 课：一次完整前向——从手抓视频到目标空间 mask 和指令

> 这一轮只做**原理与架构教学**，不执行代码。下面的数字都是按 toy 配置从源码手推出来的。

## 0. 先把整条链路放在一张图里

```text
机器人手抓物体移动的视频 V            [B, 3, T, H, W]
        │
        ▼  TinyCausalVAE.encode（或冻结的 Wan VAE）
时空 latent z                       [B, Cz, T', H', W']
        │ flatten(T',H',W') + Linear
        ▼
video tokens                        [B, Nv, d]

可学习的 mask_queries                [1, Nm, d]
指令 input_ids                       [B, L]
        │ embedding + position
        ▼
instruction tokens                  [B, L, d]

        x = concat(video, mask_queries, instruction)   [B, Nv+Nm+L, d]
        │
        ▼  N × TransformerBlock（同一份权重）
        ├── mask_hidden      [B, Nm, d] ── mask_head ──► mask_logits [B, 1, H, W]
        └── instruction_hidden [B, L, d] ── lm_head   ──► instruction_logits [B, L, V]
```

这一课只回答一个问题：**上面每一行的形状为什么是这样，以及这些设计各自在防什么、换来了什么。**

## 1. 输入是一段 3D 视频，不是一张图

默认 toy 输入：

```text
video: float32 [B, 3, 8, 64, 64]       # B 条示范，RGB ∈ [-1, 1]
```

语义是"机械手抓住物体，把它移动到目标位置"的**完整示范片段**。这里没有机器人状态、没有关节角、没有动作输入。

为什么要看完整段，而不是最后一帧？

- 最后一帧只能看到结果，不能区分"手刚才把物体移到垫子上"和"物体本来就在垫子上"。
- 抓取、运动、放下的过程里，物体的运动方向、目标容器是否被手遮挡，都可能影响目标区域和指令用词。
- 所以这个 v0.1 的 Transformer 对**整段视频的 latent tokens 双向可见**。这是一个 offline（看完整个片段再回答）的模型；不是实时流式控制模型。

还要注意一个容易混淆的词：

- **VAE 的因果**：`CausalConv3d` 保证 VAE 在时间上不读未来帧（编码第 t 个 latent 不会偷看第 t+1 帧以后）。
- **Transformer 的视频可见性**：视频 tokens 之间是**双向**的，因为完整片段已经给定，模型可以看完再回答。

这两件事不矛盾：因果性是 VAE 的结构属性，双向是 VLA trunk 的推理设定。

## 2. 3D VAE：视频怎么变成 token

`TinyCausalVAE` 把 5D 张量 `[B, 3, T, H, W]` 编码成 `[B, Cz, T', H', W']`。

默认 Toy 配置：

```text
时间压缩：4×       （T = 8  →  T' = 2）
空间压缩：8×       （H = W = 64 → H' = W' = 8）
latent 通道：Cz = 4

z: [B, 4, 2, 8, 8]
```

三步（都在 `vae.py` 里）：

1. **stem + causal 3D conv 编码**：空间用 3×3 卷积，时间用 1×3×3 kernel 的因果卷积；
2. **下采样**：`temporal_downsample=(False, True, True)`，`spatial_downsample=(True, True, True)`，
   所以总时间 stride 是 `2×2 = 4`，总空间 stride 是 `2×2×2 = 8`；
3. **diagonal Gaussian bottleneck**：`to_latent` 输出 2×Cz 个通道，chunk 成 `mean, logvar`。
   训练时采样 `z = mean + ε·exp(0.5·logvar)`；推理时默认用 `mean` 当确定性 latent。

### 为什么 causal padding 是 `k - s`

对时间 kernel 大小 `k=3`、时间 stride `s`，源码在左侧 pad `k - s` 帧：

- `s=1`：pad 2，普通 causal conv；输出 t 只看输入 ≤ t；
- `s=2`：pad 1，输出 t 的窗口覆盖输入 `2t−1, 2t, 2t+1`；它代表"以 2t+1 结尾的一块"，仍然只看已经出现的帧，而且不会把最后一帧丢掉。

这不是装饰性的细节：如果错用 `pad k−1=2`，stride=2 的 conv 会把 T=8 压成 4 而不是 2，或丢掉最后一帧。

### latent 怎么变成 video tokens

```python
z.flatten(2).transpose(1, 2)   # [B, 4, 2, 8, 8] → [B, T'·H'·W', 4] = [B, 128, 4]
video_proj(z)                  # [B, 128, d]
video_pos_embed                # 可学习位置编码，[1, 128, d]
```

所以 `Nv = T'·H'·W' = 2·8·8 = 128`。展平顺序是 **time → height → width**，每个 token 对应一个时空小块，不是一个像素，也不是一个物体。

换成 Wan2.1 VAE 时：`T' = 1 + (T−1)//4`（T 必须是 4n+1），空间仍然 /8，`Cz=16`。第 6 课会讲怎么接。

## 3. Mask queries：一组可学习的"解码位置"

```python
self.mask_queries = nn.Parameter(torch.zeros(1, latent_h * latent_w, d))
# 默认 toy：latent_h = latent_w = 8 → Nm = 64，形状 [1, 64, d]
```

初始化是 `normal(0, 0.02)`，训练中更新。**每个 query 不是对应一个物体，而是对应 latent 空间网格中的一个位置**；它们共同组成一张 `8×8` 的粗 mask。这与 DETR 的 object queries、SAM2 的 mask token 是同一族思想里的"用 query 去读 memory"，但这里 query 没有 prompt——它直接从视频里学"目标区域在哪"。

为什么不在 `video_tokens` 上直接接一个分割 head，而要加这些 query？

- 给 mask 分支一组**专用**的 hidden state，与文字分支可以分开监督；
- query 在 latent 网格上排布，`mask_head` 只需 `d→1`，跟 VAE 通道数解耦；
- query 之间可以双向 attention，能互相协调"这张 mask 整体是什么形状"。

它们不能读文字（见下节），所以 mask 的答案不能从 instruction 里"抄"出来。

## 4. 指令 tokens 与 teacher forcing

词表 toy 是 17 个 token：4 个 special（pad/bos/eos/unk）+ 13 个词。句子形如
`put the red block on the blue pad`。

```text
tokens     = [BOS, put, the, red, block, on, the, blue, pad, EOS]   长 10
input_ids  = tokens[:-1]                                             [B, 9]
labels     = tokens[1:]                                              [B, 9]
```

```python
instruction_tokens = token_embedding(input_ids) + instruction_pos_embed[:, :L]
# [B, L, d]
```

训练时位置 j 的 logits 预测 `labels[j]`（右移一位）。不要把 `labels` 也当输入喂进去，否则成了复制输入。

## 5. 一次 joint self-attention，三条可见性规则

把三段拼成同一个序列：

```text
x = [ video_tokens | mask_queries | instruction_tokens ]
     [ B, Nv, d   ]   [ B, Nm, d  ]    [ B, L, d      ]

默认 B 任意、Nv=128、Nm=64、L=9 时，N = 201。
```

注意：这里**没有另外的 cross-attention 模块**。mask query 读视频、文字读视频，全部发生在同一个 `SelfAttention` 里，只是用一张 `[1,1,N,N]` 的布尔 `attn_mask` 限制"谁可以看谁"。`True = 允许看`：

| Query ＼ Key | video tokens | mask queries | instruction tokens |
|---|---|---|---|
| video tokens | ✅ 双向 | ❌ | ❌ |
| mask queries | ✅ | ✅ 双向 | ❌ |
| instruction tokens | ✅ | ✅ | ✅ 仅 causal（看过去和当前） |

对应 `build_structured_attention_mask()` 的 6 行：

```python
allowed[v, v] = True
allowed[m, v] = True
allowed[m, m] = True
allowed[i, v] = True
allowed[i, m] = True
allowed[i, i] = torch.tril(ones)
```

逐条解释设计动机：

1. **mask → 不看 text**：mask 是"目标在哪"，训练标签里 instruction 往往直接包含目标颜色/位置（`on the blue pad`）。如果 mask queries 能看 instruction，它会从答案里抄位置，评测时文本分布一变就崩。测试 `test_mask_head_does_not_read_instruction_tokens` 交换两句不同 instruction，断言 mask logits 完全不变。
2. **video → 不看 mask/text**：如果 video tokens 能读文字，文字信息就会通过 `text → video → mask` 的间接路径漏进 mask，第 1 条就失效。所以 video 的可见性只保留 `[v,v]`。
3. **text → 看 video + mask + 因果 text**：instruction 需要视频内容；也可以看 mask queries 这个已学到的"目标在哪里"的内部表示，帮助说 `on the blue pad` 这类空间关系。这是内部表示，不是标签泄漏。也可以做消融把 `allowed[i,m]` 关掉。
4. **text → 因果**：自回归生成第 j 个词时只能看 `<bos>` 和之前的词，`torch.tril` 实现这一点。

`F.scaled_dot_product_attention` 接收布尔 mask（True=allowed）。方向搞反会变成"只能看自己"或"全都能看"，测试里专门防这个。

## 6. 两个输出头：从 hidden state 到最终张量

```text
h = RMSNorm(TransformerBlocks(x))          [B, N, d]
mask_hidden = h[:, Nv:Nv+Nm]               [B, 64, d]
instruction_hidden = h[:, Nv+Nm:]          [B, L, d]
```

**mask 分支**：

```text
mask_head(mask_hidden)        Linear(d→1)      [B, 64, 1]
reshape                                       [B, 1, 8, 8]
bilinear interpolate → 64×64                  [B, 1, 64, 64] = mask_logits
```

`mask_logits` 是 **最后一帧相机视角下的一张 2D mask**，不是逐帧视频 mask（第 1 课定义）。`sigmoid` 后变成每个像素"属于目标区域"的概率；默认正像素只有 16×16 的小方块（6.25%），所以训练时加 soft Dice。

**instruction 分支**：

```text
lm_head(instruction_hidden)   Linear(d→V)      [B, L, 17] = instruction_logits
```

训练用 next-token cross entropy（labels 的 padding 为 -100）。推理 `generate()` 从 `[BOS]` 开始 greedy 解码；每轮前向都会产出 mask logits，但 mask queries 不依赖已生成的文本，所以各轮 mask logits 等价，返回最后一轮的即可。

### 默认数值一览（读完应能自己复述）

| 量 | 默认 toy 值 |
|---|---|
| video | `[B, 3, 8, 64, 64]` |
| latent z | `[B, 4, 2, 8, 8]` |
| Nv（video tokens） | `2·8·8 = 128` |
| Nm（mask queries） | `8·8 = 64` |
| L（instruction 前缀） | BOS + 8 个词 = 9 |
| 总序列长度 N | `128+64+9 = 201` |
| d_model / 层数 / heads | 128 / 4 / 4 |
| mask_logits | `[B, 1, 64, 64]`（来自 8×8 bilinear 上采样） |
| instruction_logits | `[B, 9, 17]` |

## 7. 和 π0 的关系，别误会

π0 的官方任务是：当前观测 + 语言 prompt → 连续 action chunk，核心是 VLM trunk + action expert（flow matching）。本仓库**借了**"一个 trunk，多种专用 output query"这个架构直觉，但 v0.1 做了三处不同：

- 输入是**整段视频的时空 latent tokens**，不是单帧图像 + prompt；
- 语言是**输出**（video → instruction），不是输入 prompt；
- 没有 robot state、没有 action chunks、没有 flow matching action expert（这是第 7 课的研究路线）。

所以不要把它理解成"加载 π0 权重"或"把 π0 塞进 VAE"。它是一套 **π0-style 的 video-native 双头模型**：视频共享 memory，mask query 头负责"目标空间 mask"，因果语言头负责"指令"。

## 8. 自测题（先不运行，靠想）

1. 默认 toy 下若把 `T` 改为 16、`image_size` 改为 32，`Nv`、`Nm` 各是多少？latent 网格还是 8×8 吗？
2. 如果只把 `allowed[m, i]` 改成 True，哪个现有测试会失败？为什么会导致 train/test gap？
3. mask queries 可不可以从 `8×8` 增加到 `16×16`？如果增加，`mask_head` 输出和 bilinear 上采样需要改哪里？参数量会变吗？
4. 把 `CausalConv3d` 的时间 pad 从 `k−s` 改成 `k−1`，stride=2 的那层输出长度会变成多少？VAE 的 `latent_shape()` 检查会怎样？
5. 用一句话解释：为什么 VAE 是 causal 的，而 video tokens 的 attention 是双向的？

下一课（第 6 课）会把 toy 换成真实机器人数据时，需要动的四处——数据、VAE、词表、显存——逐一讲清楚。
