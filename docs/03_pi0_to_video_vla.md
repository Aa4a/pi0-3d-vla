# 第 3 课：从 π0 到视频 VLA —— Transformer 改了哪里

## 1. 先对齐一下：π0 原本做什么

π0 是 Physical Intelligence 提出的 vision-language-action 模型（论文 [arXiv:2410.24164](https://arxiv.org/abs/2410.24164)，开源实现 [openpi](https://github.com/Physical-Intelligence/openpi)）。它要解决的问题是：

> 给定当前相机图像、语言指令和机器人本体状态，直接输出接下来一小段**连续动作**。

其核心组件（高层面）：

- **预训练 VLM 主干**：π0 用 PaliGemma（SigLIP 视觉编码器 + Gemma 语言模型）作为语义知识来源；
- **action expert**：一组额外的 Transformer 参数，用 **flow matching** 把高斯噪声去噪成连续的 action chunk（而不是把每个关节角离散成 token 做分类）；
- 训练目标是根据机器人示范数据做行为克隆；推理时从噪声积出动作。

后来 π0.5 进一步加入层级式预测：模型先产生一个**高层子任务文本**，再以它为条件产生低层动作（并配合知识隔离训练提升开放世界泛化；见 [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) 与 openpi README）。

但注意：官方的输入是“当前观测 + 语言 prompt”，输出是“动作”。**我们的任务方向不同**：

```text
我们的任务:  示范视频 → 目标 mask + 自然语言指令
π0:         观测图像 + 指令 → 动作 chunk
```

所以这里不是把官方 π0 权重拿来直接跑，而是借用它的架构直觉，做一个 **video-native 的新策略**。

## 2. “把 π0 加入 3D 视频 VAE” 在本仓库里的准确含义

这句话可以有很多理解，我们把 v0.1 的边界说清楚：

- ✅ 用 **3D 视频 VAE** 作为视频 tokenizer，把整段示范视频变成时空 latent tokens；
- ✅ 把 π0 的 **VLM 式 Transformer 主干**改造成统一的多模态 token 序列，使它消费这些视频 latent tokens；
- ✅ 增加 π0 原本没有的 **mask queries + mask head**，输出目标空间 mask；
- ✅ 增加 **因果语言头**，输出自然语言指令（思想接近 π0.5 的高层文本子任务，但这里文本是对示范动作的完整说明）；
- ❌ v0.1 没有 flow matching action expert，不输出 action chunk；
- ❌ 没有加载或修改官方 π0 / π0.5 权重，也没有 PaliGemma；
- ❌ 没有把 π0 参数“塞进” VAE 的瓶颈；VAE 和 Transformer 是两个模块，通过 latent tokens 连接。

一句话：

> **VAE 决定“视频被表示成什么 token”，Transformer 决定“在这些 token 上如何读、如何写出两个答案”。**

## 3. 对照表：官方 π0 vs 本仓库 v0.1

| 维度 | π0 / openpi（官方） | 本仓库 v0.1（教学） |
|---|---|---|
| 视觉输入 | 当前观测图像（多相机），由 VLM 的 SigLIP 编码 | 完整示范视频 clip，由 3D VAE 编码成时空 tokens |
| 语言 | 输入 prompt（任务指令）作为条件 | 输出自然语言指令（视频 → 文本） |
| 机器人状态 / 动作 | 输入 state，输出 action chunks | 无 state 输入；不输出动作（路线图） |
| 主干 | PaliGemma VLM + action expert 两套专家 | 一个小 Transformer，所有 token 共享权重 |
| 输出头 | flow matching 动作专家 | mask queries → mask logits；text tokens → vocab logits |
| Attention | 既有视觉/文本的 prefix 结构，也有动作 token 的专门 mask | 三段式结构化 mask：video / mask queries / instruction |
| 参数量 | 十亿级（依具体 checkpoint） | 玩具配置约 `d_model=128, L=4`，几 M 参数；tiny VAE 另外约 0.7M 量级 |
| 训练数据 | 大规模真实机器人数据 | 合成几何抓放视频（仅用于验证管线） |
| 目的 | 通用机器人策略 | 讲清楚 π0 式视频 VLA 的张量、注意力和 loss |

## 4. 我们的 token 布局

对单个 clip，Transformer 的输入序列是：

```text
[ video tokens (Nv) | mask queries (Nm) | instruction prefix (L) ]
```

其中：

- `video tokens`：`z.flatten(2).transpose(1,2)` 得到 `[B, Nv, Cz]`，再经过 `video_proj: Cz → d` 和可学习的 `video_pos_embed [1,Nv,d]`；
- `mask queries`：`nn.Parameter [1,Nm,d]`，每个 query 对应 latent 空间网格中的一个位置（`Nm = H'·W'`）；
- `instruction tokens`：`token_embedding(input_ids) + instruction_pos_embed[:, :L]`。

Toy 默认 `B=2, T=8, H=W=64` 时：

```text
Nv = 2 × 8 × 8 = 128
Nm = 8 × 8 = 64
L  = 9   （BOS + 8 个词的 prefix；labels 是 8 个词 + EOS）
N  = 201 tokens
d  = 128

x: [B, 201, 128]
→ 4 个 TransformerBlock（每层 4 heads）
→ 最后 RMSNorm
├─ mask_hidden:   x[:, 128:192]      [B, 64, 128]
│    mask_head → [B,64,1] → reshape [B,1,8,8] → bilinear → [B,1,64,64]
└─ text_hidden:   x[:, 192:201]      [B, 9, 128]
     lm_head → [B, 9, 17]  next-token logits
```

`model.forward()` 中输出被命名为 `mask_logits` 和 `instruction_logits`；`return_aux=True` 时额外返回 `latents` 和 `video_tokens` 便于调试。

## 5. 真正被改造的部分：结构化 attention mask

打开 `src/pi0_3d_vla/transformer.py` 的 `build_structured_attention_mask()`：

```python
allowed = torch.zeros(total, total, dtype=torch.bool)
allowed[v, v] = True                  # video → video（双向）
allowed[m, v] = True                  # mask → video
allowed[m, m] = True                  # mask → mask（双向）
allowed[i, v] = True                  # text → video
allowed[i, m] = True                  # text → mask
allowed[i, i] = torch.tril(ones)      # text → text（因果）
```

`F.scaled_dot_product_attention` 接收这个 `[1,1,N,N]` 的布尔 mask，`True` 表示该 query 可以看该 key。逐条解释设计原因：

### 5.1 video → video：双向

输入是**完整的示范片段**，不是实时控制的一帧。视频 latent 帧 0 可以看后面的 latent 帧，因为目标 mask 依赖于整个运动终点。视频 tokens 不需要看到 mask queries 或 instruction：它们只是被读的 `memory`，保持彼此之间双向融合即可。

### 5.2 mask → video + mask：不读 text

Mask 是“目标在哪”；在真实部署中，不能依赖模型自己已经生成的指令文本才能定位目标。更重要的是训练时如果让 mask queries 看到 instruction tokens，而 instruction 恰好包含颜色词，模型会走捷径（从文本读答案而不是从视频读），评测时一旦文本分布变化或生成错误，mask 也会跟着错。屏蔽 text 后：

- mask 分支和文本生成分支的输入信息独立；
- `test_mask_head_does_not_read_instruction_tokens` 会交换两句不同的指令，断言 mask logits 完全不变；
- 训练时 mask loss 和 language loss 都只通过共享的视频 token 梯度影响主干，不会通过文本标签相互泄漏。

Mask queries 之间允许双向 attention：它们共同组成一张 mask，需要互相协调（避免两个相邻 query 对同一物体的目标判断冲突）。

### 5.3 instruction → video + mask + 因果 instruction

文本是自回归的：生成第 `j` 个词时，只能看到 `<BOS>`、`w_0..w_{j-1}`、视频内容和 mask queries，不应看到未来的词。用 `torch.tril` 实现因果性；训练时 labels 是右移一位的 token 序列。`test_instruction_attention_is_causal` 会修改指令末尾的两个词，检查前面位置的 logits 不变。

为什么让文本也看到 mask queries？因为 mask queries 是对目标区域的抽象表示，可以提供“目标位置”的连续特征，帮助区分 `on the blue pad` 这类空间关系；同时 mask queries 已经被监督为“目标区域”，这不是标签泄漏，而是模型内部的一种表示。你也可以做个消融实验，把 `allowed[i, m] = False`，看会发生什么（这是很好的小研究问题）。

### 5.4 video 不读 mask/text

为了严格保证“mask 输出不依赖 text”，video tokens 也不能反过来读 mask/text tokens（否则会通过 `video→mask` 路径间接把 text 信息传回）。所以 `allowed[v, :]` 只有 `[v, v]` 为真。

## 6. 为什么用可学习的 mask queries，而不是直接上采样视频特征

你可能会问：为什么不像语义分割那样把 video tokens 解码回图，而要多加 query tokens？

1. **对齐目标空间、而不是重建**：mask queries 在 latent 网格上初始化（`Nm=H'·W'` 个 query），每个 query 在同一个联合 self-attention 里汇总所有帧中与它有关的信息（query 读 video 的 K/V，信息流上等价于 cross-attention；实现上没有独立 cross-attention 子层）。模型可以直接学“目标在画面中的位置”，不受“当前物体在哪”的 feature 主导；
2. **解耦输出分辨率与编码器通道**：query 是 `d_model` 维，`mask_head` 是 `d→1`；即使换 VAE 隐通道数（4→16），也只需要改 `video_proj`，mask 头不变；
3. **类比 SAM2/DETR 的 mask tokens / object queries**：你的字幕 mask 也是由 prompt tokens 经 cross-attention 汇聚图像信息产生的；这里的 mask queries 是**不依赖用户框 prompt 的可学习版本**——训练数据里已经告诉我们“目标在哪”，推理时不需要框；
4. **两个输出共享一个 trunk**：mask query 和 text tokens 都从同一组视频 tokens 读取信息，视觉语义（颜色、物体身份、目标位置）只需学一份。

#### 这个简化版的具体取舍

- Mask queries 是**按位置**的可学习 embedding（每个 latent 网格位置一个参数），不是 DETR 那种“任意数量的 object queries”；因此输出固定分辨率、固定单张 mask；
- 没有 multi-scale mask decoder：`mask_head → 8×8 → bilinear` 比较粗糙，真实实验应改成用多尺度 VAE/encoder features 的 mask decoder（第 7 课）；
- 没有 objectness / presence / IoU 辅助头：合成任务里每张图都有目标，真实数据可能有空 mask；
- 没有在 mask 输出上加 CRF / 形态学后处理；训练 inference 都直接用 0.5 阈值。

## 7. π0 的影子在哪里

| π0 的要点 | 我们在哪体现 | 差异 |
|---|---|---|
| 在预训练 VLM 的 token 序列上做多模态融合 | 视频 tokens / mask queries / text tokens 同一 Transformer，共享 attention | 我们不是从预训练 VLM 初始化；toy 用随机初始化从头学 |
| 不同输出用专门权重/头（action expert） | mask queries + mask_head 是专用 mask 分支；lm_head 是专用文本分支 | 我们的 mask/text “experts” 共享 Transformer 权重，只用 query 类型区分 |
| 连续动作用 flow matching（不是离散分类） | v0.1 不做动作；future work 加 action tokens + flow matching head | 路线图第一项 |
| π0.5 层级式：先高层文本子任务，再低层动作 | 我们先做“视频 → instruction”这一层，也可以把生成的 instruction 作为后续 action expert 的条件 | 官方是 conditioned on prompt 提出子任务；我们是由示范视频总结指令 |

## 8. 代码走读路线

建议按这个顺序读：

1. `config.py`：`ModelConfig`，特别看 `max_frames/image_size/max_instruction_tokens` 与 VAE 配置；
2. `vocab.py`：`toy_vocab()`，确认 `pad=0, bos=1, eos=2, unk=3`；
3. `transformer.py`：`build_structured_attention_mask` → `SelfAttention.forward` 中 SDPA 的 `attn_mask` 参数；
4. `model.py` 的 `__init__`：`video_proj`、`video_pos_embed`、`mask_queries`、`token_embedding`、`instruction_pos_embed` 的形状；
5. `model.py` 的 `forward`：从 `video` 到 `latents` 到 `x = [video | mask | text]`，再 `split` 出两个 head；
6. `model.py` 的 `generate`：greedy decode 循环如何只做前向、如何屏蔽特殊 token、如何恢复 `model.training` 状态。

## 9. 常见错误与检查

| 错误 | 后果 | 我们怎么防 |
|---|---|---|
| instruction tokens 没加 position embedding | 模型无法知道词序；loss 不稳定 | `instruction_pos_embed[:, :L]`；测试生成 token |
| 用 `nn.MultiheadAttention` 的 `attn_mask` 时把 bool 语义搞反 | 只能看自己或全看，验证 loss 异常 | 统一用 `F.scaled_dot_product_attention` + bool `True=allowed`；`test_structured_attention_block_pattern` |
| 用同一个 full attention 给所有 token | mask 偷看文本；训练指标虚高，生成时崩溃 | 结构化 mask；专门的非泄漏测试 |
| 只测试 final loss 下降 | 可能只是 mask 或语言一个分支在学习 | 分别记录 `mask_loss`、`language_loss`、`mask_iou`、`token_acc` |
| 把 label 当 input 直接输入 | teacher forcing 泄漏，训练 loss 虚低 | `input_ids = tokens[:-1]`, `labels = tokens[1:]`；见第 4 课 |
| token 展平顺序训练/推理不一致 | 换了 `flatten` 顺序模型就失效 | 固定 `z.flatten(2)` 的 (T,H,W) 顺序；位置编码与之一一对应 |

## 10. 练习

1. 设 `Nv=128, Nm=64, L=9`。结构化 mask 中总共有多少个 True？提示：算 `Nv² + Nm·Nv + Nm² + L·(Nv+Nm) + L(L+1)/2`。
2. 如果在 `build_structured_attention_mask` 中把 `allowed[m, i]` 设为 True，哪些现有测试会失败？为什么这可能导致 train/test gap？
3. 把 `mask_queries` 数量从 `Nm` 改成 `Nm/4`（每 2×2 latent 块一个 query），输出 mask 上采样会怎样？这个消融会改变参数量和边界质量吗？
4. 思考：如果要在同一模型上再输出 action chunk，你会把 action tokens 放在序列的哪个位置？它们应该能看哪些 token？flow matching 的 time condition 如何注入？读完 [第 7 课](07_research_roadmap.md) 再回答。
