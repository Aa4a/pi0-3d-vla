# 05d：把 v0.1 从“单帧目标 mask”改造成“有时间顺序的逐帧 mask”

> **状态：本蓝图已落地为可选实现**（`ModelConfig(temporal_mask=True)` / `train.py --temporal-mask`，可选 `temporal_refiner=True` / `--temporal-refiner`）。默认配置仍是原来的单帧 v0.1。本页保留为设计和读代码的索引。
>
> 目标：让 mask 输出和你的去字幕一样是 `[B,T,1,H,W]`；但保留“槽级底座 + 逐帧 refinement”这个关键设计，因为 VAE 的时间轴是 4× 压缩的。

## 1. 当前 v0.1 vs 目标

| | 当前 v0.1 | 目标 |
|---|---|---|
| 输出 mask | `[B,1,H,W]`（最后一帧目标区域） | `[B,T,1,H,W]`（逐帧） |
| mask queries | `H'·W'` 个，只覆盖空间 | `T'·H'·W'` 个，或时间 slot 与空间 query 做 factorized 组合 |
| 监督 | `mask [B,1,H,W]` | `mask [B,T,1,H,W]`（按 VAE 时间槽聚合后训练） |
| loss | BCE + soft Dice（单帧） | 逐帧/逐槽 BCE + Dice，可加 presence / focal |
| 语义 | 动作结束的目标区域 | 每一帧的 mask 语义要单独定义（物体？目标？字幕？） |

**先定语义**：如果只是把最后一帧的目标区域复制到所有 T 帧，逐帧输出没有增加信息。
真正需要时间顺序的监督是“每帧目标不同/会出现消失”（例如你的字幕 mask、逐帧物体区域、逐帧 affordance）。

## 2. 最小可行改造：给 mask queries 加时间维

### config.py

```python
@dataclass
class ModelConfig:
    ...
    temporal_mask: bool = False   # 默认不破坏 v0.1
```

### model.py 的 __init__

```python
self.n_mask_slots = self.latent_t if config.temporal_mask else 1
self.n_mask_tokens = self.n_mask_slots * self.latent_h * self.latent_w
self.mask_queries = nn.Parameter(torch.zeros(
    1, self.n_mask_tokens, d
))
```

toy `T=8 → T'=2` 时：mask queries 从 `64` 变成 `2×8×8=128`，
总序列长度从 `128+64+9=201` 变成 `128+128+9=265`。
`build_structured_attention_mask()` 会自动用新的 `n_mask_tokens`，不用改。

### model.py 的 forward

```python
mask_hidden = x[:, video_end:mask_end]            # [B, T'·H'·W', d]
coarse = self.mask_head(mask_hidden)             # [B, T'·H'·W', 1]
coarse = coarse.reshape(b, self.n_mask_slots, 1, self.latent_h, self.latent_w)

# 每个 slot 独立做空间上采样（把 slot 看成 batch）
slot_logits = F.interpolate(
    coarse.flatten(0, 1), size=(height, width),
    mode="bilinear", align_corners=False,
).view(b, self.n_mask_slots, 1, height, width)   # [B, T', 1, H, W]

# 如果要求输出和原始帧一一对应：时间维上采样到 T 帧
frame_logits = F.interpolate(
    slot_logits, size=(frames, height, width),
    mode="trilinear", align_corners=False,
)                                                # [B, T, 1, H, W]
```

- 第二阶段可以先用 `slot_logits` 跟“按 slot 聚合的 mask 目标”算 loss；
- `frame_logits` 只是时间上采样，4 帧一组仍近似相同；要表达淡变/逐字逐帧出现，需要下面的 refinement head；
- 也可以把 `T'` 个 slot 换成“共享空间 query + 每个 slot 一个可学习 time embedding”的 factorized 参数，减少 query 数。两种都可行；先做最简单的。

## 3. 监督目标怎么从逐帧 mask 变成 slot mask

你的字幕 mask 是 `[B,T,1,H,W]`；VAE 的 latent 是 `T'` 个槽。
聚合协议必须显式写进 data pipeline，不能按“同下标”想当然：

- **toy TinyCausalVAE**：`T=8 → T'=2`，`temporal_factor=4`。
  可按块聚合：`slot0 ← mask[0:4]`，`slot1 ← mask[4:8]`，或直接取每块最后一帧 / 块内 OR；
- **Wan2.1 VAE**：`T' = 1 + (T−1)//4`，约定是第 0 帧单独，之后每 4 帧一组；
  例如 33 帧 → slot0=帧0、slot1=帧1..4、…、slot8=帧29..32。

推荐规则（按任务选择并写进 dataset card）：

- 目标区域在 4 帧内基本不变：取块内**最后一帧**；
- 可能出现/消失的细笔画：取块内 **OR / max**（保守，不漏），再用 refinement 头逐帧修正；
- 有 presence 的：空帧 mask 全 0，同时加 presence 监督。

> 注意：因果 VAE 的一个 latent 槽在感受野上会携带更早的历史（本仓库 02 课有推导），
> 这里的“块聚合”是**监督目标的时间协议**，不是说 latent 只看这 4 帧。

## 4. loss / metrics 改动

`losses.py` 的 `_as_binary_mask_tensor` 现在只接受 `[B,1,H,W]`。
最简单的兼容改法是接受 5D 并把 `B,T` 合并：

```python
if logits.ndim == 5:          # [B, T, 1, H, W]
    b, t = logits.shape[:2]
    logits = logits.flatten(0, 1)
    target = target.flatten(0, 1)
# 之后沿用现有 BCE + soft Dice 的 4D 代码
```

同时：

- `metrics.py` 的 `hard_mask_scores`、`evaluate_vla` 同样 flatten `B,T`；
- `infer.py` / `visualize.py` 输出每帧 mask 或汇总成 gif；
- `test_model.py` 里的 `mask_logits.shape` 测试要从 `[b,1,H,W]` 改成新形状；
- 如果加 presence：用 `target.any(dim=(...))` 生成 per-frame 0/1 标签，单独一个 head 做 BCE；
- 稀疏前景用 `20×focal + dice + IoU + presence`（你在 SAM2 里的配方）比裸 BCE 更适合逐帧 mask。

## 5. 要逐帧精度：加一个 frame refinement head

这是解决“VAE 4× 时间压缩 → 淡入淡出帧看起来一样”的关键：

```text
video ─► 3D VAE ─► Transformer ─► slot mask logits [B,T',1,H,W]
                                          │ time upsample → T
                                          ▼
original frame RGB[t] ─► small Conv2d refiner ─► residual_logits [B,T,1,H,W]
neighbor frames[t-2..t+2] / frame diff ─┘
                                          │
                         frame_logits = slot_prior + residual
                                          ▼
                                  逐帧 BCE + Dice
```

- refiner 可参考你之前看过的 gate/refinement 设计：**最后一层零初始化**，初始时 `frame_logits == slot_prior`，训练后才逐帧增加/撤回 mask；
- 输入可以是每一帧的原始 RGB（高分辨率、逐帧信息都在这里），VAE 只提供粗粒度语义；
- 槽级底座冻结时只训练 refiner，风险最小；之后可一起微调；
- 如果用 Wan VAE 且解码器存在，不要指望“解码 VAE 得到 RGB 再算 mask”——直接使用原视频帧即可，更省。

## 6. 如果还要连续动作分支

逐帧 mask 改造和 action expert 是两条独立分支：

```text
                 ┌─ mask head (T'→T slots) ─► 逐帧 mask
video tokens ────┤
                 ├─ text head ─► instruction
                 └─ action expert ─► H 个 action queries ─► flow matching
```

- action queries 与 video mask 的 T' 无关，H 由预测时域决定；
- action expert 需要 state tokens、连续 action 维度、flow-matching 损失；
- 逐帧 mask 是 dense auxiliary supervision，不是动作标签，不能替代 action expert。

## 7. 推荐实施顺序

1. 在 toy 合成数据上先做 **slot-level mask head**（T' 槽），把 loss/metrics 5D 化；
2. 用你现有的字幕逐帧 mask 做一个**辅助/预训练任务**，验证 VAE latent 是否能学到时间有序的空间支撑；
3. 加 **frame refiner**，检查逐帧淡变/空帧和 presence；
4. 最后再加 action expert；不要在没验证 step 1–3 前就把三个分支一起训。

**关键点**：先对齐“时间协议”（slot 聚合与逐帧 GT），再改 head；不要假设 `mask[t]` 可以直接监督 `latent[t]`。逐帧精度来自原始帧的 refiner，VAE 提供的是粗时间语义。
