# 05b：VAE latent 和指令文本是怎么“对齐”的？

## 1. 一句话回答

**靠拼接进同一条序列后的联合 self-attention（带结构化的可见性 mask）做隐式对齐；没有单独的 cross-attention 模块，也没有显式的词—帧/词—patch 对齐监督。**

## 2. 代码里实际发生的事

三种 token 各自带位置编码后，拼成一条序列：

```text
video_tokens        [B, 128, d]   + video_pos_embed
mask_queries        [B,  64, d]   （可学习的位置查询）
instruction_tokens  [B,   9, d]   + instruction_pos_embed
        └──────────────┬────────────────┘
                       ▼
x = [ video_tokens | mask_queries | instruction_tokens ]   [B, 201, d]
```

`model.py` 中没有任何"把 video 和 text 逐位对齐"的操作，只是 `torch.cat(..., dim=1)`。
位置编码只负责各自序列内部的顺序：video 是 time→height→width 的时空顺序，text 是词序。
**没有**把词 k 绑到某一帧或某一 patch 的对应表。

接着，一个 `SelfAttention` 对整条 `x` 计算一次 Q/K/V，并用 `[1,1,201,201]` 的布尔 `attn_mask` 限定可见性：

```text
对第 j 个 instruction token 的 query：
  可以看  全部 128 个 video token
        + 全部 64 个 mask query
        + instruction 的第 0..j 个 token（因果）
  不可以看 instruction 的未来 token
```

也就是说，每个词位置的 query 对**所有帧、所有空间位置**的视频 token 做一次 softmax 加权聚合（这是"多对多"的注意力，不是一对一配对）。它自己决定把注意力放在哪些 video token 上；权重是学出来的，不是规则指定的。每一层都可以重新做这件事，所以到高层时文本 hidden state 已经混合了视频信息。

反过来：

- video token 只能看 video token，**看不到**文本；
- mask query 可以看 video 和 mask query，**看不到**文本；
- instruction token 可以看 video、mask query，并按因果看 instruction。

## 3. “对齐”是训练信号逼出来的

没有 CLIP 式对比学习，也没有词—帧定位标签。对齐完全靠两个监督：

```text
language loss: CE(instruction_logits, next_token)
mask loss:     BCE + 0.5·softDice(mask_logits, target_mask)
```

语言分支要正确预测下一个词（例如 `blue`、`pad`），就必须在视频 tokens 里找到与目标颜色/位置相关的证据。于是 attention 从随机初始化逐渐学会读哪些时空 token。这是**隐式、任务驱动**的对齐，不是可解释的 word-to-frame 对应，也不保证 attention 权重就是人类理解的对齐。

## 4. 那它是 joint attention 还是 cross-attention？

**实现是带结构化 mask 的联合 self-attention（joint self-attention）。**

- 一条 `x`、一个 `qkv=Linear(d,3d)`、一套 QKV 投影参数、一个 softmax；
- `mask` 决定哪些 query-key 对有效；
- "instruction 的 Q 看 video 的 K/V" 是这张联合 attention 矩阵里的一个子块（cross-modal 子块）。
- 从**信息流**看它确实等价于 instruction→video 的 cross-attention；但代码里没有第二个 cross-attn 子层、没有另一套 K/V 投影。

## 5. 为什么不用独立的 cross-attention？

对这个 toy 模型：joint masked self-attention 已经**覆盖**了 cross-attention 能做的事，而且是更一般的写法：

- 只要 mask 某一个子块，就得到 cross-attention；不 mask 就是 self-attention；
- video→video、mask→video、text→video、text→mask、text→causal text 五种关系可以在一张 `[N,N]` 里一次表达，不需要五套模块；
- 三类 token 共用同一个 block 的权重和 residual stream，参数量更少、代码更好对照测试（如"交换 instruction，mask logits 不变"）；
- π0 / 现代 VLM 的 decoder-only 主流做法也是把视觉前缀 token 与文本 token 拼成一条序列，用 attention mask 控制可见性（prefix-LM），而不是再加一个 encoder-decoder cross-attention 模块。

代价与取舍：

- 联合 attention 是稠密的 `N×N`，被 mask 掉的非法对也占内存/计算（`N=201` 的 toy 无所谓；真实视频 `Nv=10800` 时就是大问题，需要稀疏/分块/ROI 或 cross-attn 反向优化）；
- 如果以后想冻结一个预训练语言 decoder，只在中间插视频条件（Flamingo/Perceiver 风格），独立 cross-attention adapter 会更自然，因为它不破坏原 decoder 的 self-attn 权重；
- 如果 vision 和 language 的宽度不同，或者视频 memory 不能参与 self-attention 更新，分开的 Q/K/V 两套模块也更合适。

**结论**：当前选择是"先在一个统一序列里把三类 token 用 mask 控制可见性"，简单、统一、便于教学；真正的显式 word-frame 对齐和独立 cross-attn 留给以后的真实规模实验。

## 6. 如果“指令”指连续动作（π0 的 action chunk），这套对齐还成立吗？

**不成立。** 上面的对齐只适用于**离散文本 token**。v0.1 的 `instruction_logits [B,L,17]` 是自然语言词表上的分布；仓库里没有连续动作头。如果目标是像 π0 那样输出连续 action chunk（每个控制时刻的一串关节/夹爪值），VAE latent 和动作之间**没有一对一的时间对齐**，也不能直接复用 `token_embedding` / `lm_head` / cross-entropy。

先纠正一个容易混淆的事实：**VAE latent 不是没有时间序列，而是时间轴被压缩了。**

- 本仓库 `TinyCausalVAE`：`[B,3,8,64,64] → z [B,4,2,8,8]`，有 `T'=2` 个按时间排列的 latent 帧；展平时是 time→H→W，`video_pos_embed` 也对每个时空位置编码。
- Wan2.1 官方 `WanVAE_.encode`：`iter_ = 1 + (t - 1) // 4`，把时间帧按 **1、4、4、4…** 分组编码，输出仍带时间维：`T' = 1 + (T−1)//4`（33 帧 → 9 个 latent 帧，81 帧 → 21 个）。来源：[Wan-Video/Wan2.1 wan/modules/vae.py](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py)。
- 所以准确说法是：**latent 有时间顺序，但一个 latent 帧代表 4 个输入帧的压缩特征，不是逐帧 token，也没有和动作步一一对应的时钟。**

三个根本差异：

1. **时间粒度不同**。toy `T=8 → T'=2`：一个 latent 时间槽覆盖 4 个输入帧；Wan VAE 下 `T=33 → T'=9`。而动作可能按 10/30/50 Hz 给出，action chunk 长度 H 由控制频率和预测时域决定，和 `T'` 没有固定关系。比如 2 个 latent 槽不可能与 8 个动作步逐项配对。
2. **表示不同**。VAE latent 是视频的时空特征；动作是连续向量（如 7 维关节 + 夹爪）。它不是词表里的离散 id，`CrossEntropy` 和 `lm_head` 不适用。
3. **因果关系不同**。当前 Transformer 的 video tokens 双向看完整段视频（offline 设定）。在线控制时，t 时刻的动作只能看 t 及之前的观测；需要把 video token 的时间可见性改成 causal，或另设 observation encoder。

**正确的接法是 π0-style action expert + flow matching，而不是把动作塞进文本词表：**

```text
video tokens ──┐
mask queries ──┼──►（共享/交叉注意力 memory）
text tokens ───┤              ▲
state tokens ──┘              │ 条件读取（conditioning）
                              │
             action queries A[0:H]   （H 个可学习 query，H 与 Nv 独立）
                              │
                    action expert：连续向量 + flow matching
                    x_t = (1−t)·noise + t·action
                    预测速度 v_θ(x_t, t, context) → MSE
```

- **action queries** 的长度 `H` 由预测时域决定，不需要等于 latent 槽数；每个 action query 读 video memory，这是"条件化"而不是"逐项对齐"。
- 动作分支有自己的连续输出维度（如 7/14 维），用 flow matching / 回归训练；π0 还为 action expert 使用独立的专家权重，而不是和文本共用 `lm_head`。
- 如果要让动作和视觉有更细的**时间局部性**：给 action query 加对应未来步的相对时间位置编码、用多尺度/per-frame 视觉特征，或在时间上对齐两边的步长；但 attention conditioning 本身不需要数学上的等长配对。
- 若在线部署：video tokens 必须只能看过去帧，并且当前 state token 要作为输入；不能把"看完整段演示视频"的能力直接当成控制时的观测。

### π0 官方实现是怎么做的（已核对 openpi 源码）

对照 [Physical-Intelligence/openpi 的 pi0.py](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)：

- `embed_prefix()`：图像 tokens + tokenized prompt（pi0 的 state token 在 suffix 一侧），prefix 内部用 `ar_mask=False` 双向可见；
- `embed_suffix()`：`state_proj(obs.state)` 一个 state token（π0.5 没有），`action_in_proj(noisy_actions)` 得到 **H 个连续动作 token**（`[B, action_horizon, width]`，如 H=50），再加 timestep 编码；它们不是词表 id；
- `make_attn_mask()`：用累积 mask 实现 block-causal — **prefix 看不见 state/action，action queries 可以看全部有效 prefix keys 和全部 action tokens**（所以不是 encoder-decoder 独立 cross-attention，而是带块结构的联合 attention，配两套专家权重）；
- `compute_loss()`：采样噪声和 t，构造 `x_t = t·noise + (1−t)·actions`、目标 `u_t = noise − actions`，用 `mean(square(v_t − u_t))` 训练；`sample_actions()` 则从噪声迭代 `x ← x + dt·v_t`；
- 因此动作的**时间顺序**来自 H 个后缀 token 的排列/位置编码和 flow-matching 监督；条件来自 action query 对 prefix memory 的注意力。**π0 没有把图像 patch 数/时间槽与动作步做一一对齐。**

把这里从图像 tokens 换成 3D VAE tokens 时，做法应相同：**给 video tokens 保留时间位置（3D RoPE/时间 embedding），H 个 action queries 通过 attention 读完整（或因果可见的）video memory；H 与 `T'` 无需相等，也没有一一配对的要求。** 如果希望动作能明确区分“哪一帧”，需要额外设计（相对时间 embedding、帧级特征分支等），这是工程选择，不是公式上的必然。

所以如果你指的是连续动作指令：**你的判断是对的——当前 v0.1 的"joint self-attention → 文本词表"没有连续动作输出，也没有视频 latent 到动作的逐项对齐。** 连续动作需要单独设计 action expert（[第 7 课](07_research_roadmap.md) 的第一优先级），文本分支的对齐经验不能原样复用。
