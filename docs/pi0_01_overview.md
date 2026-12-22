# π0 第一讲：不是视频生成，而是“视觉—语言—动作”的连续动作策略

> 这一讲按官方 [openpi π0 实现](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) 和 [π0 论文 (arXiv:2410.24164)](https://arxiv.org/abs/2410.24164) 讲。先建立整体心智模型，不涉及我们仓库的 toy VAE。

## 1. π0 的输入输出

π0 是一个 **VLA（Vision-Language-Action）策略**，不是视频生成模型：

```text
输入：当前多相机图像 + 语言指令 + 机器人当前状态
输出：未来 H 步的连续动作 chunk  [B, H, D]
```

openpi 的 `Pi0Config` 默认值：

```text
action_horizon = 50
action_dim     = 32
image          = 3 路 224×224 RGB
                 base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb
prompt         = tokenized language, pi0 max_token_len = 48
```

注意：

- 输入是**当前**多视角图像，不是一段未来视频；
- 输出是**一次前向、同时生成 50 个未来动作向量**，不是逐 token 自回归；
- 它不输出语言，也不输出 mask/视频；语言是新观测里的**条件 prompt**；
- 30 维/32 维 action 只是统一接口的 padded 维度，具体机器人动作语义由数据 transform 定义。

## 2. 模型由两个“专家”组成

openpi 的配置：

```python
paligemma_variant = "gemma_2b"       # 视觉语言前缀
action_expert_variant = "gemma_300m" # 动作专家
```

| 部分 | 结构 | 权重 | 处理什么 |
|---|---|---|---|
| 视觉语言前缀 | PaliGemma = SigLIP-So400m/14 + Gemma-2B | 预训练 VLM 权重 | 3 路图像、语言 prompt |
| action expert | Gemma-style decoder，约 300M | 独立一套权重 | state token、带噪动作 tokens |

两个部分**不是**“VLM 先输出一个向量再喂给一个小 MLP”这么简单；它们共同处在 Transformer 的注意力中，地位类似同一序列里的两类 token。action expert 的 300M 权重负责把“视觉/语言上下文”变成动作速度场。

### token 布局

```text
prefix（双向）： [ 3×图像 tokens | prompt tokens ]
suffix（动作专家）： [ state_token | action_tokens × H ]
```

openpi 里图像经 SigLIP 后的 patch tokens 每张约 256 个（224/14 = 16 → 16×16），三张图约 768 个；prompt 最多 48 个；suffix 是 `1 + 50 = 51` 个 token。

### 可见性（`make_attn_mask` + `mask_ar`）

π0 不是全双向，也不是全因果：

| Query ＼ Key | image + prompt（prefix） | state token | action tokens |
|---|---|---|---|
| image + prompt | ✅ 双向 | ❌ | ❌ |
| state token | ✅ | ✅ | ❌ |
| action tokens | ✅ | ✅ | ✅（动作 chunk 内部互相可见） |

代码里的 `mask_ar` 是 `[False...前缀] + [True, True, False, ..., False]`，再用累积和比较得到 `[B,N,N]` 可见性：

- prefix 只能看 prefix；
- state token 能看 prefix 和自身，但看不到动作；
- **所有 action token 都能看完整 prefix、state 以及所有 action tokens**（所以动作 chunk 内部不是因果的）；
- 也就是说，π0 用的是结构化 mask 的联合注意力，而不是单独一个 cross-attention 子层。

## 3. 动作专家：flow matching，不是分类

设动作 chunk 为 `a [B,H,D]`，高斯噪声为 `ε ~ N(0,I)`。

### 训练

```text
采样 t ∈ [0.001, 1]（代码用 Beta(1.5,1)·0.999 + 0.001）
x_t = t·ε + (1 − t)·a
目标速度 u_t = ε − a

suffix tokens:
  state_token = state_proj(obs.state)
  action tokens = action_in_proj(x_t)       # [B,H,D] → [B,H,width]
  加 timestep embedding（action_time_mlp）

把 suffix 和 prefix 一起送入 Transformer（block mask 如上）
v_t = action_out_proj(suffix_out[:, -H:])   # [B,H,D]

loss = mean( (v_t − u_t)² )
```

关键点：

- **动作是连续向量**，用 flow matching 回归速度场；
- 没有 `action_vocab`、没有 CE；`π0-FAST` 才是使用 action tokenizer 的自回归路线；
- 50 个动作 token 是 50 个未来时间步的连续动作，**同一次前向并行生成**。

### 推理

```text
从 x_1 ~ N(0,I) 开始
for t = 1 → 0（例如 10 步）:
    用 state、x_t、t 形成 suffix
    v_t = action_out_proj(action_expert(prefix_KV, suffix))
    x ← x + dt·v_t
返回 x_0 [B,50,32]
```

实际 openpi 实现会：

1. 先用 prefix 做一次前向并缓存 KV；
2. 每个去噪步只重算 state+action suffix，让它 attend 已缓存的 prefix KV；
3. 用 `action_out_proj` 取最后 H 个 token 的速度。

这比“每个动作步都重跑完整 VLM”便宜很多。

## 4. 为什么 π0 能做泛化

- **预训练 VLM 初始化**：PaliGemma 已经具备很强的视觉/语言语义；
- **大规模机器人预训练**：openpi README 说 base checkpoint 预训练于 10k+ 小时机器人数据；
- **action chunk 一次输出**：降低高频控制中逐步推理的累积误差；
- **flow matching 处理连续多模态动作分布**：比离散 token 回归/分类更适合高精度关节和末端控制；
- **多相机 + state**：不是只靠单张 RGB。

## 5. π0 vs π0.5 vs π0-FAST

| | π0 | π0.5 | π0-FAST |
|---|---|---|---|
| 动作头 | flow matching | flow matching（+知识隔离） | 自回归 action tokenizer |
| state 位置 | suffix 的连续 state token | 离散化到语言 tokens 中 |  -  |
| 时间注入 | action MLP 混合 timestep | action expert 的 adaRMSNorm | - |
| 定位 | 通用 VLA flow policy | 更好开放世界泛化的升级 | 快速自回归动作 |

本讲聚焦 π0 的 flow-matching 路径。

## 6. π0 与我们的 pi0-3d-vla、SCAIL-2 的区别

| | π0 (openpi) | 本仓库 pi0-3d-vla toy | SCAIL-2 |
|---|---|---|---|
| 视觉输入 | 当前多相机图像（SigLIP tokens） | 整段 3D 视频的 VAE latent tokens | reference + driving video latents |
| 文本 | 输入条件（PaliGemma prompt） | 默认是输出；plan 模式为输入 prompt | UMT5 条件 |
| 输出 | 连续 action chunk `[B,50,32]` | mask + 文字/时间计划 | 生成视频 latent |
| 训练目标 | flow matching | BCE/Dice + CE | flow matching |
| 关键机制 | 两专家 + block mask + action expert | 单个 Transformer + 结构 mask | in-context mask + RoPE |

所以如果把 π0 当参考，核心不是“再加一个姿态/深度头”，而是：

**前缀编码视频/语言/状态 → 独立的 action tokens 通过 attention 读前缀 → flow matching 回归连续动作。**

## 7. 自测题

1. π0 的 action expert 与 PaliGemma 是共享权重还是独立权重？它们如何信息交互？
2. 为什么 action tokens 之间可以互相看，而 prefix 看不到 action tokens？
3. 推理时为什么可以缓存 prefix 的 KV，而每个去噪步只需重算 suffix？
4. 若把 H 从 50 改成 10，哪些张量形状会变？训练目标是否要改？
5. 若把输入从“当前多相机图像”换成“3D 视频的 VAE latent tokens”，最需要新增的是什么条件？
