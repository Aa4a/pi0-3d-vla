# 05f：新任务——视频 + 自然语言 prompt → 带时间的每步动作指令 + 逐帧 mask

这次把任务从 v0.1 的

```text
video → instruction + 单帧目标 mask
```

改成 prompt-conditioned 的

```text
训练：video + natural-language prompt → timed plan + per-frame mask
推理：video + natural-language prompt → timed plan + per-frame mask
```

例如 prompt 是「把瓶子拿起来」（toy 中用 `pick up the red block`），输出不是一句复述，
而是按时间分段的步骤 + 每帧 mask。训练时 prompt 是**输入条件**，不计算语言 loss；
被监督的是 plan tokens 和 mask。

## 1. 数据 schema

一条训练样本：

```text
video:  [T, 3, H, W]
prompt: 一句自然语言任务（输入）
plan:   [ {start_frame, end_frame, text}, ... ]   # 带时间的每步动作指令
mask:   [T, 1, H, W]                              # 逐帧像素 mask
```

`plan` 的 toy 编码方式是统一 token 序列（时间用离散帧号 token，结束帧为 exclusive）：

```text
[BOS]
  <step> <t_start> <t_end> reach the red block
  <step> <t2>      <t4>    close the gripper
  <step> <t4>      <t6>    lift the red block
  <step> <t6>      <t8>    put the red block on the blue pad
[EOS]
```

prompt 则编码为：

```text
[BOS, pick, up, the, red, block]
```

toy 词表 `toy_plan_vocab(max_frames)` 在原来的词上增加 `<step>`、
`<t0>...<t{max_frames}>` 以及 `pick/up/reach/close/gripper/lift`。
真实任务换成真正的 tokenizer 即可；结构不变。

## 2. 模型结构：增加 prompt 前缀

token 顺序变成：

```text
[ prompt_tokens | video_tokens | mask_queries | plan_tokens ]
```

`prompt_tokens` 用同一个 `token_embedding`，再加一个新的 `prompt_pos_embed`。
`plan_tokens` 沿用原来的 `instruction_pos_embed` 与 `lm_head`（输出 logits 的 key
仍叫 `instruction_logits`，在 plan 模式下它表示 timed plan 的词表分布）。

新的可见性表（`build_structured_attention_mask(..., n_prompt=P)`）：

| Query ＼ Key | prompt | video | mask | instruction/plan |
|---|---|---|---|---|
| prompt | ✅ 双向 | ✅ | ❌ | ❌ |
| video | ❌ | ✅ 双向 | ❌ | ❌ |
| mask | ✅ | ✅ | ✅ 双向 | ❌ |
| instruction/plan | ✅ | ✅ | ✅ | ✅ 因果 |

设计理由：

- **prompt 是输入**：它可以看到 video，帮助 mask 和 plan 理解“拿哪个物体”；
- **mask 能看到 prompt + video**：这符合新任务（prompt 决定目标），但 mask 仍看不到 plan；
- **plan 可以看 prompt + video + mask + 自己历史的词**：与 v0.1 的 instruction 分支相同；
- **video 仍只读 video**：不会让输出分支通过 video 间接泄漏。

## 3. 训练目标

```text
总 loss = (逐帧 mask 的 BCE + 0.5·soft Dice)
        + (plan tokens 的 next-token cross-entropy)
```

prompt 部分只作为条件输入，**不计算 loss**；plan 的 `labels` 是目标序列右移一位，
时间 token `<t_s> <t_e>` 也是普通词表 token，参与 CE。
mask 用 `temporal_mask=True` 的 `[B,T,1,H,W]` 输出逐帧监督；
可选 `temporal_refiner=True` 加逐帧残差头。

## 4. 推理

```python
generated = model.generate(video, prompt_ids=prompt_ids, max_new_tokens=...)
# generated["instruction_ids"]: 生成的 timed plan token 序列
# generated["mask_logits"]:     [B,T,1,H,W] 逐帧 mask
```

训练时 `forward(video, plan_input_ids, prompt_ids=prompt_ids)`。
推理时从 `[BOS]` 开始 greedy 解码，prompt 始终作为前缀参与注意力；
解码出的 plan tokens 中包含 `<t_s> <t_e>` 时间标记。

## 5. toy 数据里怎么生成

`PlanSyntheticDataset`（`synthetic.py`）复用原来的合成抓放视频，增加：

- prompt：`pick up the {object_color} block`；
- 四步 plan：按帧分四段 `reach → close gripper → lift → put on pad`；
- 逐帧 mask：**运动中的物体像素区域** `[T,1,H,W]`（每个物体 10×10 像素）。

这是为了验证张量/loss 的玩具约定。真实机器人上需要按数据 schema 标注
prompt、每步起止帧/文本和每帧的 mask 语义（物体、affordance、目标区域等）；
本仓库不提供真实数据，也不把合成指标当真实效果。

## 6. 这不是什么

- 还是**离散 token 的步骤指令**（带时间戳），**不是连续关节 action chunk**；
- 仍未实现 action expert / flow matching / state 输入；
- 仍未把视频 token 的注意力改为在线因果 mask；`VAE causal` 只约束 encoder；
- mask 与 video 之间没有额外的显式对齐损失，仍是由任务 loss 隐式学习。

## 7. 运行方式（本轮不执行）

```powershell
# 训练 prompt-conditioned timed-plan + 逐帧 mask（自动开启 temporal_mask）
python -m pi0_3d_vla.train --task plan --steps 300 --batch-size 16 --out runs/tiny_plan

# 可选逐帧 refiner
python -m pi0_3d_vla.train --task plan --temporal-refiner --steps 300 --out runs/tiny_plan_refiner

# 推理（自动从 checkpoint 读取 prompt_conditioned/temporal_mask 配置）
python -m pi0_3d_vla.infer --checkpoint runs/tiny_plan/checkpoint.pt --out artifacts/plan.png
```

`--task caption` 仍保留原 v0.1 行为，是默认值。
