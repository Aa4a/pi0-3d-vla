# pi0-3d-vla

> **给机器人看一段“手抓着物体移动”的视频，让它说出两件事：目标在哪里（target-space mask），以及要执行的指令（natural-language instruction）。**

这是一个 **从零实现的教学型参考仓库**：把 π0 的“视觉语言主干 + 专用输出查询”思想，与 3D 视频 VAE 的 latent token 结合起来。仓库里有一份能读懂的 PyTorch 实现、合成抓放数据集、训练/推理脚本、单元测试和一套中文课程。

> 说明：本仓库是 **π0-style** 的独立实现，不是 Physical Intelligence 官方 π0 的修改版，也没有复制官方权重或代码。v0.1 输出的“指令”是自然语言（language instruction），不是关节动作；低层 action expert / flow matching 在路线图中。

> **新任务模式（`--task plan`）**：输入 `3D 视频 + 自然语言 prompt`（例如 `pick up the red block` / 把瓶子拿起来），输出**带时间的每步动作指令（timed plan）**和**逐帧 mask** `[B,T,1,H,W]`。见 [05f：prompt-conditioned timed plan](docs/05f_prompt_conditioned_plan.md)。

## 架构总览

纯文本架构图：

```text
                    ┌──────── 3D VAE Encoder（只作 tokenizer）─────────┐
video [B,3,T,H,W] ─►│ TinyCausalVAE: 4×时间 / 8×空间 / Cz=4            │
（机器人手抓物体移动）│ WanVAEAdapter: 4×时间 / 8×空间 / Cz=16         │
                    └──────────────────────┬───────────────────────────┘
                                           │ z [B,Cz,T',H',W']
                                           ▼ flatten(T',H',W') + Linear(Cz→d)
                                  video_tokens [B,Nv,d] + video_pos_embed
                                           │
                     ┌─────────────────────┼─────────────────────┐
                     │                     │                     │
              mask_queries [1,Nm,d]  instruction_tokens [B,L,d]  │
              （可学习，H'×W' 个）    （token_embedding + pos）  │
                     └─────────────────────┼─────────────────────┘
                                           ▼
                x = [ video_tokens | mask_queries | instruction_tokens ]
                                           │
                                           ▼
        ┌──────────────────────────────────────────────────────────────┐
        │ TransformerBlock × N（共享权重，pre-norm）                   │
        │                                                              │
        │   x ─► RMSNorm ─► SelfAttention ─► + x                       │
        │         一个 qkv Linear；Q/K/V 都来自同一个 x；              │
        │         SDPA + structured bool mask                          │
        │   x ─► RMSNorm ─► SwiGLU ─► + x                              │
        │         Linear(d→2h) → SiLU(gate)×up → Linear(h→d)           │
        └──────────────────────────────────────────────────────────────┘
         联合 self-attention：一个 softmax；无独立 cross-attention 模块
                                           │
                             RMSNorm ── split mask / text
                                  ┌────────┴────────┐
                                  ▼                 ▼
                       mask_hidden [B,Nm,d]   instruction_hidden [B,L,d]
                                  │ mask_head d→1    │ lm_head d→V
                                  ▼                 ▼
                [B,1,H',W'] → bilinear → [B,1,H,W]   [B,L,V] → next-token CE
                           mask_logits            instruction_logits

       可见性（True=allowed）：video→video；
                            mask→video+mask；text→video+mask+causal text
       VAE decoder：不在本前向（只用于单独 VAE 预训练 / 调试）
```

三个要点：

- **VAE 怎么加**：在最前面只做 encoder，`video → self.vae.encode → z → flatten → video_proj`；可换成 Wan VAE 的 16 通道 latent。是否冻结由训练参数 `--freeze-vae` 控制（用预训练 VAE 时建议冻结）。
- **Transformer 怎么改**：三类 token 拼进同一个序列共用一套权重；用一张结构化的布尔 attention mask 控制可见性（video 只看 video；mask 可看 video 和 mask；instruction 看 video、mask 和因果的 instruction）。
- **不需要 VAE decoder**：mask 由 `mask_head` 在 latent 网格上输出后 bilinear 插值到像素分辨率；decoder 只用于单独预训练 VAE 或可视化调试。

完整问答与形状推导见 [架构图详解](docs/05a_architecture_diagram.md) 和 [第 5 课](docs/05_forward_walkthrough.md)。

VAE latent 和指令文本如何对齐、为什么用联合注意力：见 [05b：latent 与文本的对齐 FAQ](docs/05b_latent_text_alignment.md)。

去字幕 mask 是逐帧、有时间顺序的——它和 VAE latent、连续动作如何对齐：见 [05c：时间有序的 mask](docs/05c_time_ordered_mask.md)。

怎样把本仓库从单帧 mask 改造成逐帧 mask（含 slot 聚合、loss、refiner 的改造蓝图）：见 [05d：逐帧 mask 改造](docs/05d_temporal_mask_refactor.md)。

现在模型到底在学什么（自然语言 instruction / 逐帧 mask / 连续 action 的区别与当前实现）：见 [05e：当前训练设置总览](docs/05e_current_training_setup.md)。

新任务：video + prompt → timed plan + per-frame mask：见 [05f：prompt-conditioned timed plan](docs/05f_prompt_conditioned_plan.md)。

方向确认（先做 3D 时空动作表示，再接连续控制，以及三类对齐的路线）：见 [05g：目标与 3D 表示](docs/05g_goal_and_3d_representation.md)。

参考 SCAIL-2 的简化架构（单 Wan DiT + in-context 条件 + mask 通道 + RoPE + flow matching）：见 [05h：SCAIL-2 式 DiT 对齐](docs/05h_scail2_style_wan_dit.md)。

RGB-D 输入：只多一路 Depth，以及怎么用同一 Wan VAE 编码成 in-context 条件：见 [05i：RGB-D Depth 输入](docs/05i_rgbd_depth_input.md)。

π0 专题（官方 openpi 实现：PaliGemma + action expert + block mask + flow matching）：见 [π0 第一讲](docs/pi0_01_overview.md)。

## 问题定义

**输入**

```text
video: float32 [B, 3, T, H, W]   # 机器人手抓物体移动的示范片段，RGB ∈ [-1, 1]
默认形状：B=8 时，T=8, H=W=64   # 玩具模型；真实管线可换 Wan VAE + 更大的 Transformer
```

**输出**

```text
mask_logits:        [B, 1, H, W]  # sigmoid 后是目标空间 mask 的概率
instruction_logits: [B, L, V]     # 自回归语言指令的 next-token logits；推理时 greedy decode
```

- `mask` 定义：**示范动作结束时应被占据/操作的目标区域**（例如目标垫子的像素区域），坐标系是输入视频最后一帧的相机视角。不是“此刻物体在哪”的分割 mask，也不是每一帧都输出一张 mask。
- `instruction` 定义：描述这段示范动作的自然语言命令，例如 `put the red block on the blue pad`。
- 可选 `temporal_mask=True`：输出逐槽/逐帧 mask，主输出 `mask_logits [B,T,1,H,W]`，另带 `slot_mask_logits [B,T',1,H,W]`（见下方“逐帧 mask 模式”）。

## 模型结构（读完这一段就能看懂全仓库）

1. **3D 视频 VAE**：把 `[B,3,T,H,W]` 编码成 `[B,Cz,T',H',W']`，再展平成 `Nv = T'·H'·W'` 个视频 token。默认压缩 `4×` 时间、`8×` 空间；在玩具数据上 `8×64×64 → 2×8×8`，`Cz=4`，所以 `Nv=128`。真实实验可以换成 Wan2.1 VAE 的 16 通道 latent（见 `wan_adapter.py`）。
2. **Mask queries**：默认 `Nm = H'·W'` 个**可学习的 query**（不是一个框 prompt），只输出最后一帧目标区域；`temporal_mask=True` 时变成 `T'·H'·W'` 个，输出有时间顺序的 mask（见“逐帧 mask 模式”）。它们通过同一个联合 self-attention（joint self-attention）去读视频 latent token——信息流上相当于 query 对 video memory 的 cross-attention，但实现上没有独立的 cross-attention 子层（见下方“TransformerBlock 内部”）。然后每个 query 输出一个 mask logit，再双线性插值回原图分辨率。这和“视觉 token 作 memory、mask 侧用 query 去看它”的思路一致。
3. **Instruction tokens**：`[BOS, w0, ..., w_{L-1}]` 嵌入后与视频 token、mask queries 拼进**同一个 Transformer**，用因果语言模型头逐词预测。
4. **结构化 attention mask**：三种 token 放在同一序列里，但能看见谁有严格规则：

   | Query ＼ Key | video tokens | mask queries | instruction tokens |
   |---|---|---|---|
   | video tokens | ✅ 双向 | ❌ | ❌ |
   | mask queries | ✅ | ✅ 双向 | ❌ |
   | instruction tokens | ✅ | ✅ | ✅ 但 causal（只看过去/当前） |

   这样 mask 分支不会偷看文本答案，语言分支不能偷看未来的词；两个分支又共享同一份视频记忆。核心代码只有 `build_structured_attention_mask()` 一个函数。

5. **两个 loss**：

   ```text
   loss = (BCE + 0.5 × soft-Dice)(mask_logits, target_mask)
        + CrossEntropy(instruction_logits, next_tokens, ignore_index=-100)
   ```

### TransformerBlock 内部：联合 self-attention，不是独立 cross-attention

`TransformerBlock` 对**三类 token 一视同仁**，每个 block 只有一次 self-attention 加一次 MLP（pre-norm + residual）：

```text
x ──► RMSNorm ──► SelfAttention(q,k,v from 同一 x, structured bool mask) ──► + x
  ──► RMSNorm ──► SwiGLU: Linear(d→2h) → SiLU(gate) × up → Linear(h→d) ──► + x
```

```python
# SelfAttention：一个 qkv Linear 给整条序列的所有 token 生成 Q/K/V
qkv = self.qkv(x).view(b, n, 3, n_heads, head_dim)
q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
# attn_mask: [1,1,N,N] bool；True = 该 query 可以看该 key
y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
y = self.out(y.transpose(1, 2).reshape(b, n, d))
```

要点：

- **一条序列，一个 QKV，一个 softmax**：`x = [video_tokens | mask_queries | instruction_tokens]`，Q/K/V 都来自同一个 `x`。所以它是 **joint self-attention（联合自注意力）**，不是 "self-attn 之后再来一个 cross-attn" 的 encoder-decoder 结构。
- **可见性只靠布尔 mask**：`build_structured_attention_mask()` 给出 `[1,1,N,N]`，True 表示允许 attend。mask query 的 Q 可以看 video 的 K/V 和其他 mask query 的 K/V，但看不到 instruction 的 K/V；video 只看 video；instruction 看 video、mask，以及因果的 instruction。
- **“等价于 cross-attention”是就信息流说的**：mask queries 当 query、video tokens 当 key/value，这一段注意力确实是 cross 的读法；但它是在同一张联合 attention 矩阵里被 mask 出来的子块，不是第二个 attention module，也没有另一套 QKV 参数。
- **没有跨模态专用参数**：三类 token 共用同一个 block 的全部权重；位置编码只在输入层加一次，不在 block 内。
- 一个 block 的顺序是 `RMSNorm → SelfAttention → residual → RMSNorm → SwiGLU → residual`；attention 的 `1/√d_k` 缩放、softmax、dropout 都在 `F.scaled_dot_product_attention` 内部完成。

### 逐帧 mask 模式（可选）

默认 v0.1 仍是单帧 mask。要打开逐帧模式：

```python
cfg = ModelConfig(vocab_size=len(vocab), temporal_mask=True)
# 可选：在槽级 mask 后加逐帧 residual refiner
cfg = ModelConfig(vocab_size=len(vocab), temporal_mask=True, temporal_refiner=True)
```

- `n_mask_slots = T'`（tiny toy：8 帧 → 2 slots），`mask_queries` 变成 `T'·H'·W'` 个；
- forward 额外返回 `slot_mask_logits [B,T',1,H,W]`，主输出 `mask_logits [B,T,1,H,W]`（slot 经 trilinear 时间上采样到 T 帧）；
- `temporal_refiner=True` 时启用 [refiner.py](src/pi0_3d_vla/refiner.py)：输入原视频 RGB、前向帧差与槽级 prior，3 层小 Conv，最后一层零初始化 → 初始时等价于槽级结果；
- `losses.mask_loss_terms` / `metrics.hard_mask_scores` 都接受 5D `[B,T,1,H,W]` 输入；`SyntheticVideoDataset(temporal_mask=True)` 会返回 `[T,1,H,W]` 的目标（toy 目标垫在时间上不变，只是把目标扩展到每一帧；真实逐帧数据请提供逐帧标签）；
- 训练 CLI 加 `--temporal-mask`，并可选 `--temporal-refiner`。`infer` 会自动读取 checkpoint 的 `temporal_mask` 配置。

### Prompt-conditioned timed plan 模式（`--task plan`）

输入增加自然语言 prompt，输出改为**带时间的每步动作指令** + **逐帧 mask**：

```text
token 序列: [ prompt_tokens | video_tokens | mask_queries | plan_tokens ]

plan 格式: [BOS]
  <step> <t0> <t2> reach the red block
  <step> <t2> <t4> close the gripper
  <step> <t4> <t6> lift the red block
  <step> <t6> <t8> put the red block on the blue pad
[EOS]
```

可见性（比 v0.1 多一列 prompt）：

| Query ＼ Key | prompt | video | mask | plan |
|---|---|---|---|---|
| prompt | ✅ 双向 | ✅ | ❌ | ❌ |
| video | ❌ | ✅ 双向 | ❌ | ❌ |
| mask | ✅ | ✅ | ✅ 双向 | ❌ |
| plan | ✅ | ✅ | ✅ | ✅ 因果 |

- `ModelConfig(prompt_conditioned=True)` 增加 `prompt_pos_embed`；`forward(video, plan_input_ids, prompt_ids=prompt_ids)`，`generate(video, prompt_ids=...)`。
- prompt 是输入，不计语言 loss；plan tokens（含 `<t_s> <t_e>` 时间 token）用 next-token CE；mask 用逐帧 BCE + soft Dice。
- `--task plan` 自动启用 `temporal_mask=True`、`prompt_conditioned=True`，使用 `PlanSyntheticDataset` 和 `toy_plan_vocab(max_frames)`；`--temporal-refiner` 可选。
- toy 的 prompt 为 `pick up the {color} block`，四步 plan 固定为 reach → close gripper → lift → put；逐帧 mask 是**运动物体**的像素区域。真实数据按 [05f](docs/05f_prompt_conditioned_plan.md) 的 schema 标注。
- 这仍然是**离散的带时间步骤指令**，不是连续关节 action chunk。

## 快速开始

> 本仓库写作用于教学，**不要求你当前这台机器有 5090**。玩具模型只有约几 M 参数，纯 CPU 可以跑通；真实 Wan / π0 权重才需要大显存。下面的命令在任意装有 PyTorch 的 Linux / Windows / Colab / GitHub Actions 上执行。

```powershell
# 1) 安装（Windows PowerShell；Linux/macOS 把激活命令换成 source .venv/bin/activate）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2) 单元测试（CPU，不需要 GPU，不下载任何模型权重）
pytest

# 3) 在合成抓放数据上训练一个小玩具模型（约 300 步，CPU 可能较慢，GPU 更快）
python -m pi0_3d_vla.train --steps 300 --batch-size 16 --out runs/tiny

# 4) 用刚训练好的 checkpoint 预测一个验证集样本，并保存可视化图
python -m pi0_3d_vla.infer --checkpoint runs/tiny/checkpoint.pt --data-seed 9000 --index 0 --out artifacts/demo_prediction.png

# 5) 新任务：video + prompt -> 带时间的每步动作指令 + 逐帧 mask
python -m pi0_3d_vla.train --task plan --steps 300 --batch-size 16 --out runs/tiny_plan
python -m pi0_3d_vla.infer --checkpoint runs/tiny_plan/checkpoint.pt --out artifacts/plan_demo.png
```

可选：先预训练 tiny VAE，再冻结它训练 VLA：

```powershell
python -m pi0_3d_vla.train_vae --steps 200 --out runs/vae_tiny
python -m pi0_3d_vla.train --vae-checkpoint runs/vae_tiny/checkpoint.pt --freeze-vae --out runs/tiny
```

> **验证状态（本仓库创建时）**：已运行 Python 语法编译与 pyflakes 静态检查（通过）。按要求**没有**在本机运行 pytest、训练、推理或下载 Wan / π0 权重；`tests/` 和 GitHub Actions CI 已准备好，供有 PyTorch 的环境执行。仓库中不包含伪造的实验图或训练指标。

## 课程目录（建议按顺序读）

| 课 | 文档 | 你会学到 / 做什么 |
|---|---|---|
| 0 | [课程地图与学习路线](docs/00_course_map.md) | 8 课路线、每课产出、怎么读这个仓库 |
| 1 | [问题定义与数据](docs/01_problem_and_data.md) | mask 到底指什么、输入输出张量、真实数据怎么标 |
| 2 | [3D 视频 VAE](docs/02_3d_video_vae.md) | `[B,C,T,H,W]`、因果卷积、4×8×8 压缩、KL、Wan2.1 适配器、手推感受野 |
| 3 | [从 π0 到视频 VLA](docs/03_pi0_to_video_vla.md) | π0/π0.5 是什么、我们的 Transformer 改了哪里、attention mask 与 token 布局、和 SAM2 去字幕的关系 |
| 4 | [训练目标与指标](docs/04_training_and_losses.md) | BCE+Dice、语言交叉熵、teacher forcing、greedy 生成、指标怎么读 |
| 5 | [一次完整前向：从视频到 mask + 指令](docs/05_forward_walkthrough.md) | 这一轮原理与架构教学的主课：逐张量走完整条前向，解释 VAE、mask queries、结构化 attention、两个输出头 |
| 6 | [从玩具到真实机器人](docs/06_real_robot_and_scale.md) | 真实数据 schema、Wan VAE 替换、VLM 词表替换、显存/并行、领域差异 |
| 7 | [研究路线图](docs/07_research_roadmap.md) | 下一步：flow matching action expert、高分辨率 mask decoder、进一步消融 |
| 8 | [对照你的去字幕实现](docs/08_from_your_subtitle_mask.md) | SAM2 mask decoder / memory attention 如何得到 2D mask；我们保留了什么、去掉了什么 |

> **本轮教学范围**：只做原理与架构讲解，不执行代码、不跑训练或测试。需要自己动手验证时，命令写在 `src/pi0_3d_vla/train.py` 和 `infer.py` 的模块说明里。

## 仓库地图

```text
src/pi0_3d_vla/
  config.py        模型 & VAE 配置（含 latent grid 的计算）
  vocab.py         合成任务词表
  vae.py           CausalConv3d、CausalResBlock、TinyCausalVAE（含 KL）
  wan_adapter.py   可选的 Wan2.1 VAE 适配器（不自动下载权重）
  transformer.py   RMSNorm、SwiGLU、SelfAttention、结构化 attention mask
  model.py         Pi0VideoVLA：video VAE → tokens → 统一 Transformer → mask + 指令头
  synthetic.py     合成抓放视频、mask、指令数据集
  losses.py        mask BCE/Dice、语言 CE、VAE loss
  metrics.py       teacher-forced 评估、free-running greedy 生成评估
  train.py         VLA 训练入口
  train_vae.py     tiny VAE 预训练入口
  infer.py         单样本推理入口
  visualize.py     纯 Pillow 预测图
  checkpoint.py    checkpoint 存取
tests/             9 个测试文件：形状、因果性、attention 隔离、loss、数据、适配器、训练 smoke
docs/              中文课程 00–08、架构 SVG
```

## 与你的去字幕工作的关系（最重要的一节）

我读了你仓库里的 `sam2_training/`：它是用首帧框 prompt 训练 **SAM2.1 Hiera Large** 的 `mask decoder`、`memory attention`、`memory encoder`、`object pointer projection`（约 11.7M 可训练参数），冻结 image encoder / prompt encoder；输入 2D 字幕视频，输出逐帧 2D mask。它的 mask 本质上是：**prompt token 作 query，对图像特征做 cross-attention**，再由 mask decoder 上采样并融合高分辨率图像特征。

这个仓库借用了这个核心思想，但做了针对 3D 机器人视频的简化：

- **保留**：强视觉 tokenizer 冻结；一侧是视觉 memory tokens，另一侧是 query；query 做 cross-attention；mask 用 direct supervision 学。
- **去掉**：首帧 box / prompt encoder、object pointer、memory bank / memory encoder，以及“必须逐帧出 mask”的输出形式。
- **替换**：2D image encoder 特征 → **3D VAE 的时空 latent tokens**；SAM2 的 prompt tokens → **可学习 mask queries**；整个视频的所有 latent token 就是 memory，mask queries 在统一 Transformer 里对全部帧可见。
- **保留但简化**：SAM2 的辅助输出（IoU、objectness、presence）v0.1 暂不做；高分辨率融合用 bilinear 上采样替代，这会在真实数据上损失边缘精度，路线图里会补。

详细对照和课程讲解见 [第 8 课](docs/08_from_your_subtitle_mask.md)。

## 这不是什么

- 不是官方 π0 的 fork，不代表在真实机器人上达到了任何成功率；没有训练好的真实策略。
- 合成数据只用于检查张量形状、loss 连接、注意力隔离和训练管线；**不能用合成集指标证明真实操作能力**。
- v0.1 不输出动作 chunk，也不包含 flow matching action expert；π0 的“连续动作生成”是 [研究路线图](docs/07_research_roadmap.md) 的第一项扩展。
- 不是“把 π0 权重塞进视频 VAE”。我们保留 π0 的架构直觉（视觉语言 token 作为共享上下文、专用 query 头读取它），但把它改造成 video-native 的 mask + instruction 双头模型。

## 参考

- π0 论文：[arXiv:2410.24164](https://arxiv.org/abs/2410.24164)；官方开源实现：[Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)（Apache-2.0）。
- π0.5（先输出高层子任务文本，再生成低层动作）：[arXiv:2504.16054](https://arxiv.org/abs/2504.16054)。
- Wan2.1 VAE 的 diffusers 实现：[`AutoencoderKLWan`](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/autoencoders/autoencoder_kl_wan.py)：16 通道 latent，4× 时间 / 8× 空间压缩，输入 `T = 4n+1` 帧，latent 有 `latents_mean/latents_std` 归一化。
- 你的去字幕仓库：[`huanjing/python-ai`](https://git.qtcut.com/huanjing/python-ai)（私有），重点见 `sam2_training/README.md` 与 `sam2_training/train.py`。

## License

[MIT](LICENSE)
