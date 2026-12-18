# 05e：现在 pi0-3d-vla 到底在学什么？——一页总览

> 更新：新增的 prompt-conditioned timed-plan 任务（`--task plan`，video + prompt → timed plan + per-frame mask）见 [05f](05f_prompt_conditioned_plan.md)。本页其余部分描述默认的 v0.1 caption 任务与逐帧 mask 选项，仍然有效。

先把三个容易混的东西分开：

1. **自然语言 instruction**（例如 `put the red block on the blue pad`）：离散词序列；
2. **逐帧 mask**（可选 `temporal_mask=True`）：有时间顺序的 dense 像素监督；
3. **连续动作 action chunk**：机器人每个控制时刻的关节/夹爪向量——**本仓库目前没有**，只在研究路线里。

## 1. 当前仓库实现情况

| 输出 | 是否实现 | 形状 | 训练目标 |
|---|---|---|---|
| 自然语言指令 | ✅ 默认 | `instruction_logits [B,L,V]` | next-token cross-entropy（labels 右移一位，padding=-100） |
| 单帧目标空间 mask | ✅ 默认（v0.1） | `mask_logits [B,1,H,W]`（最后一帧视角） | BCE + 0.5·soft Dice |
| 逐槽/逐帧 mask | ✅ 可选 `temporal_mask=True` | `slot_mask_logits [B,T',1,H,W]`；`mask_logits [B,T,1,H,W]` | 对逐帧 logits 做 BCE + soft Dice；可加 `temporal_refiner` |
| 连续动作 action chunk | ❌ 未实现 | — | 计划中是 action expert + flow matching（第 7 课） |

## 2. 当前模型一次前向

```text
video [B,3,T,H,W]
  │ 3D 视频 VAE（CausalConv3d；时间 4× 压缩；T'=T/4 或 1+(T−1)/4）
  ▼
z [B,Cz,T',H',W']
  │ flatten(time→height→width) + video_proj + video_pos_embed
  ▼
video_tokens [B,Nv,d]   Nv = T'·H'·W'
        │
        ├── mask_queries [1,Nm,d]        Nm = T'·H'·W' (temporal_mask=True)
        │                                          H'·W'   (默认单帧)
        └── instruction_tokens [B,L,d]   embedding + pos
                    │
                    ▼
      x = [ video_tokens | mask_queries | instruction_tokens ]
        同一个 TransformerBlock × N（联合 self-attention + 结构 mask）
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
  mask_hidden             instruction_hidden
  mask_head → mask_logits  lm_head → instruction_logits
```

联合 self-attention 的可见性（实现里只有一张 bool mask，没有独立
cross-attention 模块）：

| Query ＼ Key | video | mask | instruction |
|---|---|---|---|
| video | ✅ 双向 | ❌ | ❌ |
| mask | ✅ | ✅ 双向 | ❌ |
| instruction | ✅ | ✅ | ✅ 因果（当前及过去） |

## 3. “有时间顺序”体现在哪

### 视频 latent 的时间顺序

- `z` 是 5D `[B,Cz,T',H',W']`，**有 `T'` 个按时间排列的槽**；
- 因果卷积（`CausalConv3d`，左侧 pad `k−s`）只保证“输出槽 t' 不看未来帧”，**不是**顺序本身；
- `video_pos_embed` 给每个 `(t',h,w)` 位置一个可学习位置编码（时间→高→宽展平）；
- 当前 Transformer 的视频 tokens 是**双向**的（offline 看完整段），文本 tokens 才是因果的。

### 自然语言 instruction 的顺序

- 词的位置由 `instruction_pos_embed` 表示；
- 自回归：`labels = tokens[1:]`，每个位置预测下一个词，用 cross-entropy；
- 文本 attention 下三角，生成第 j 个词只能看 `<bos>` 和之前的词；
- **没有逐词—逐帧的显式对齐标签**：文本 query 通过联合 attention 对所有 video tokens 和 mask queries 做加权，由语言 loss 隐式学出对齐。

### 逐帧 mask 模式的顺序

`temporal_mask=True` 时：

- `n_mask_slots = T'`；mask queries 变成 `T'·H'·W'` 个（每个时间槽一组空间 query）；
- 先出 `slot_mask_logits [B,T',1,H,W]`，再沿时间 trilinear 上采样到 `mask_logits [B,T,1,H,W]`；
- `temporal_refiner=True` 时加一个零初始化的小卷积 refiner：输入原视频帧 RGB、前向帧差、槽级 prior，输出逐帧 residual logits；
- loss 用 `[B,T,1,H,W]` 逐帧 BCE + soft Dice（`losses.py` 会 flatten `B,T` 后逐帧计算）。

**注意**：当前实现是把逐帧 logits 直接和逐帧 target 算 loss；`slot_mask_logits` 也已返回，但“先把帧级 GT 按 4 帧聚合到槽再算槽级 loss”的协议还没有接进默认训练循环（见 05d 第 3 节的聚合规则）。

## 4. 现在一次训练 step 的 loss

```text
默认（temporal_mask=False）:
    loss = BCE + 0.5·softDice( mask_logits[B,1,H,W], target_mask[B,1,H,W] )
         + CrossEntropy( instruction_logits[B,L,V], labels[B,L] )

temporal_mask=True:
    loss = BCE + 0.5·softDice( mask_logits[B,T,1,H,W], target_mask[B,T,1,H,W] )
         + CrossEntropy( instruction_logits[B,L,V], labels[B,L] )
```

整个 backbone 共享同一份 Transformer 权重；mask 分支看不到文本，video tokens
看不到 mask/text，文本分支可以看 video、mask 和因果历史的文本。

## 5. 现在还没有的东西

- ❌ 连续动作输出：没有 `state` 输入、没有 `H` 个 action query、没有 `action_out_proj`、没有 flow-matching 损失；
- ❌ 视频 token 的因果时间 mask（当前是双向，不能在线逐步推理）；
- ❌ 文本 ↔ 视频的显式 word-frame 对齐监督（CLIP/对比学习/定位标签都没有）；
- ❌ 用槽级聚合目标训练的默认循环（05d 的 slot 聚合还只是设计/可选输出）。

如果以后要像 π0 一样学连续动作，需要另加一条分支：

```text
state tokens + H 个 action queries → action expert → flow matching（连续向量）
```

其中 action query 的顺序来自它们自己的排列/位置编码和 flow-matching 监督，与
VAE latent 的 `T'` **没有一一对应关系**。这条分支目前只在 [第 7 课](07_research_roadmap.md) 的路线图中。

## 6. 一句话记住

> 现在 pi0-3d-vla 学的是：**视频 → 自然语言 instruction + （默认单帧 / 可选逐帧）目标空间 mask**。
> “时间顺序”来自 VAE 的 `T'` 时间槽位置编码、文本的因果 next-token 顺序、以及逐帧 mask head 的槽顺序/refiner；
> **它还没有学连续的、按时间排列的 action chunk。**
