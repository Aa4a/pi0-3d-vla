# 第 4 课：训练目标、指标与“不要骗自己”

## 1. 一个 batch 长什么样

`SyntheticVideoDataset` 的一条样本（8 个词的指令）：

```text
视频:      video  [3, 8, 64, 64]  ∈ [-1,1]
目标 mask: mask   [1, 64, 64]     ∈ {0,1}   （正像素 256 个）
instruction: "put the red block on the blue pad"

tokens = [BOS, put, the, red, block, on, the, blue, pad, EOS]   长度 10
input_ids = tokens[:-1] = [BOS, put, the, red, block, on, the, blue, pad]   长度 9
labels    = tokens[1:]  = [put, the, red, block, on, the, blue, pad, EOS]   长度 9
```

训练时模型 `forward(video, input_ids)` 输出 `instruction_logits [B,9,V]`。位置 `j` 的 logits 用来预测 `labels[j]`。这就是标准的 next-token prediction。**不要把 labels 也作为输入喂进去**，否则模型直接复制输入，学不到自回归生成。

对变长 batch，`collate_samples()` 用 `<pad>`（id 0）补齐 `input_ids`，用 `-100` 补齐 `labels`；`F.cross_entropy(..., ignore_index=-100)` 不会对 padding 位置计算 loss。`generate()` 明确屏蔽 `<pad>/<bos>/<unk>`，因此推理时不会输出 trainer-only 的特殊 token。

## 2. Mask loss：BCE + soft Dice

`losses.mask_loss_terms(logits, target)`：

```text
p = sigmoid(logits)                                      # [B,1,H,W]
BCE = -mean[ y·log(p) + (1-y)·log(1-p) ]                 # y ∈ {0,1}

对每个样本 b：
  intersection_b = Σ p_b · y_b
  dice_b = (2·intersection_b + 1) / (Σ p_b + Σ y_b + 1)
DiceLoss = mean_b (1 - dice_b)

mask_loss = BCE + 0.5 · DiceLoss
```

细节：

- Dice 是 **soft**（在概率 `p` 上可微）且 **per-sample** 计算后再平均；
- 加 `1` 是平滑项，避免空 mask 时 0/0；真实数据有空 mask 时需要额外的 presence 预测（本版未实现）；
- 我们的目标区域只占 6.25% 像素，单靠 BCE 的梯度会被负类像素主导。Dice 直接优化区域重叠，能缓解“全输出 0”的局部最优；
- 如果某条样本的目标 mask 是空的，当前损失在数学上仍能算，但 Dice 对“预测全 0”的梯度很弱，语义上也不完整。v0.1 的合成数据保证非空。

### 为什么不是 focal / IoU 头 / objectness

你在去字幕的 SAM2 训练里用了 `20×focal + dice + IoU 回归 + presence BCE`。这对稀疏字形像素和空帧很重要，尤其是字幕会消失。对于本玩具任务，我们先用最简单稳定的 `BCE + Dice` 跑通管线。真实机器人数据上 mask 也可能稀疏、可能为空，建议按你的经验加：

- focal 项（处理前景/背景不平衡）；
- IoU prediction head（confidence calibration，推理时过滤低质量 mask）；
- presence/objectness head（允许空 mask，并作为独立验证指标）；
- 多尺度 mask 监督（如果加高分辨率 decoder）。

这些在 [第 7 课](07_research_roadmap.md) 是明确的 ablation 清单。先把 baseline 做到“哪里错了能定位”，再堆损失。

## 3. Language loss

```text
instruction_logits: [B, L, V]
labels:             [B, L]   （padding 为 -100）

language_loss = F.cross_entropy(
    instruction_logits.reshape(-1, V),
    labels.reshape(-1),
    ignore_index=-100,
)
```

从大模型视角看，这是 decoder-only 语言模型的 next-token cross entropy，只不过前缀是视频 + mask queries。没有 label smoothing、没有词权重；toy 词表 17 个 token。

`generate()` 的 greedy 解码：

```text
ids = [BOS]
for step in 1..max_new_tokens:
    logits = lm_head(trunk(...))[ :, -1, : ]
    mask logits are predicted on the same forward pass
    logits[pad/bos/unk] = -inf
    next = argmax(logits)
    append next; stop when all finished with EOS
```

推理时只依赖自己生成的 token（没有 teacher forcing）。因为 mask queries 不能看 instruction tokens，**每一轮前向的 mask logits 都相同**；`generate()` 返回最后一次前向的 mask logits 是等价的。

## 4. 总损失

```text
loss = 1.0 · mask_loss + 1.0 · language_loss
```

`vla_loss()` 也返回 detached 的标量用于日志：

```text
loss, mask_loss, mask_bce, mask_dice_loss, language_loss
```

这样你能立刻判断是哪个分支在学：

- `mask_loss` 不降 → VAE 特征没信息 / mask queries 没连上 / 输出 reshape 错 / lr 不合适；
- `language_loss` 不降 → labels 错位 / attention mask 隔离错 / 词表映射错 / 文本任务太难；
- 两者都降但 `mask_iou` 不降 → loss 在下降但阈值/数值不稳，或验证集分布不同；
- 训练 loss 降、自由生成 exact 不升 → 曝光偏差 / 指令模板组合没有泛化 / 语言分支过拟合。

默认两个权重相等（1.0, 1.0），没有精心调参；这是教学 baseline，不是最优配比。真实实验建议把 loss 分成 mask 与 language 两个日志，不看总 loss 做决策。

## 5. 模型怎么更新

`train.py` 的每一步（伪代码）：

```python
video, mask, input_ids, labels = next_batch()
out = model(video, input_ids)
loss, parts = vla_loss(out, mask, labels)
optimizer.zero_grad(set_to_none=True)
loss.backward()
grad_norm = clip_grad_norm_(model.parameters(), 1.0)
set_learning_rate(current_lr)
optimizer.step()
```

默认：

| 超参 | 值 | 说明 |
|---|---|---|
| optimizer | AdamW | `weight_decay=0.01` |
| lr | `3e-4` | 线性 warmup 后 cosine 衰减到 10% |
| warmup | `min(20, max(1, steps//5))` | 步数少时自动缩短 |
| grad clip | 1.0 | 防止早期梯度尖峰 |
| batch size | 16 | toy，64×64，T=8，d=128，4 层 |
| train / val samples | 2048 / 64 | on-the-fly 生成，val-seed 不同 |

`--freeze-vae` 时，VAE 参数 `requires_grad=False`，`_encode_video()` 在 `torch.no_grad()` 下编码，省显存也避免更新 tokenizer；其余 Transformer、mask head、LM head 正常训练。

## 6. 验证指标：每个数字代表什么

`metrics.evaluate_vla()`（teacher-forced，greedy argmax 但输入是 ground-truth prefix）返回：

| 指标 | 计算 | 什么时候有用 |
|---|---|---|
| `loss`, `mask_loss`, `language_loss` | 与训练相同 | 看总体优化 |
| `mask_iou` | 阈值 0.5 后，逐样本 `inter / union` 平均 | 目标区域定位的主指标 |
| `mask_dice` | 逐样本 `2·inter / (pred_sum + gt_sum)` 平均 | 对小目标更敏感；与 IoU 互补 |
| `token_acc` | 所有非 -100 标签位置的 token 预测准确率 | 语言分支粗诊断 |
| `teacher_forced_exact` | 在 ground-truth prefix 下，每个位置 argmax 都对的样本比例 | 训练集拟合程度的诊断 |

`metrics.evaluate_generation()`（free-running）才是真正的**推理式**语言指标：

- 输入只有 `[BOS]`，后续 token 用模型自己上一步的输出；
- 比较解码出的完整字符串与 ground-truth instruction 是否**完全相同**（大小写/空格归一化）；
- 同时计算这次生成前向对应的 mask IoU/Dice。

### `teacher_forced_exact` 不是生成准确率

举例：ground truth 是 `put the red block on the blue pad`。如果模型先生成错了一个词（例如 `move`），teacher-forced 评估仍会把 ground-truth 的 `the` 作为下一步输入，所以可能每个位置（单独条件下）都 argmax 正确；但自由生成会沿着错词继续，整句可能是错的。反过来，在早期训练模型可能 teacher-forced 准确率不高但 greedy 恰好整句正确。**报告语言质量时，两者都要报，并明确哪一个是主指标。** 本仓库默认把 `generation.json` 的 `exact_match` 当作更接近推理的指标。

### 不要做的事

- 不报告合成集的成功率却暗示真实机器人能力；
- 不用测试集调超参/选 checkpoint（本仓库是教学玩具，val 与 test 未严格分离；真实项目必须分开）；
- 不因总 loss 更低就判定模型更好（可能只是 mask 面积大或文本模板容易）；
- 不在没有任何真实基线（例如固定输出先验 / 只输出输入位置的最近目标）时解读 IoU。真实项目至少要有“常量预测”“随机位置”“只从最后一帧预测”的 baseline。

## 7. 预期会看到什么（不给假数字）

仓库作者没有在本机运行训练（见 README 的验证状态）。在你的机器上跑 toy：

1. 初始 `mask_iou` 很低（随机初始化，输出接近全 0 或全 1）；
2. 随着 `mask_loss` 下降，`mask_iou` 会明显上升；但若只有 300 步，模型未必完全学会所有颜色/位置组合；
3. `language_loss` 初期在 `log(17) ≈ 2.83` 附近，学会模板后会下降；自由生成的 `exact_match` 通常明显低于 teacher-forced exact；
4. 如果 loss 卡在 `log(17)` 附近且 `token_acc` 约 1/17，检查 `labels` 是否被全部 `-100`、词表是否对、mask 是否把文本 token 全部遮掉。

把这些数字记录在 `runs/tiny/metrics.json` 里，用事实而不是猜测判断模型。

## 8. 常见调试顺序

1. **一个 batch 过拟合**：只拿 2–4 条样本、不做数据增强，训练 100+ 步。若训练 loss 都不降，先别加数据；
2. **核对 shapes**：`mask_logits` 是否 `[B,1,H,W]`；`language_logits` 是否 `[B,L,V]`；`labels` 是否以 EOS 结尾、padding 是否 -100；
3. **核对 attention**：跑 `tests/test_transformer.py`，确认 mask 分支不看文本、文本 attention 因果；
4. **核对数据**：打印/保存一条样本的最后一帧、GT mask、instruction，确认 mask 确实是目标区域而不是当前物体；
5. **再看超参**：lr、batch size、warmup；最后才考虑网络宽度/深度。

## 9. 小练习

1. 写出 `tokens = [BOS, "put", "the", "red", "block", EOS]` 的 `input_ids` 和 `labels`，并标明每个位置预测哪个词。
2. 若某 batch 两个样本的标签分别是 `[w0,w1,EOS]` 和 `[w0,w1,w2,EOS]`，collate 后 labels 矩阵是什么？（用 -100 标出 padding 位置）
3. 推导：当 `p→y` 完美时，`BCE→0`、`Dice→1`、`mask_loss→0`；当预测全 0、目标 256 个正像素时，soft Dice 是多少？（提示：`(0+1)/(0+256+1)`）
4. 在 `SyntheticVideoDataset` 上实现一个数据消融：把 `goal_color` 从指令里去掉，只保留物体颜色，指令分支还能从视频里读出目标颜色吗？这会怎样影响 exact match？
