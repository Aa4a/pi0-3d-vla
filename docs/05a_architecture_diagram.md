# 架构图：VAE 怎么加、Transformer 怎么改、要不要 VAE Decoder

先记住一句话：**VAE 是前端的 tokenizer；Transformer 是它后面的 π0-style 主干；输出 mask 和指令不需要 VAE decoder。**

## 1. 总架构图

```text
                           ┌───────────────── 3D VAE tokenizer（可冻结）─────────────────┐
                           │                                                        │
video [B,3,T,H,W] ────────►│  3D VAE Encoder                                         │
（手抓物体移动的整段视频）  │  TinyCausalVAE: 4×时间 / 8×空间 / Cz=4                   │
                           │  WanVAEAdapter: 4×时间 / 8×空间 / Cz=16                  │
                           └────────────────────────┬───────────────────────────────┘
                                                    │ z [B, Cz, T', H', W']
                                                    │ flatten(T',H',W')
                                                    ▼
                                      video_proj: Linear(Cz → d)
                                      + video_pos_embed [1, Nv, d]
                                                    │
                                                    │        ┌─────────────────────────┐
                                                    │        │ mask_queries [1, Nm, d] │
                                                    │        │ （可学习，8×8 网格）      │
                                                    │        └────────────┬────────────┘
                                                    │                     │
input_ids [B,L] ──► token_embedding + pos ──┐       │                     │
（BOS + 指令前缀）                           ▼       ▼                     ▼
                                    x = [ video_tokens | mask_queries | instruction_tokens ]
                                              [B, Nv=128     | Nm=64       | L=9          , d]
                                                    │
                                                    ▼
                                   N × TransformerBlock（同一套权重）
                                   SelfAttention + structured bool attention mask
                                                    │
                                       RMSNorm ─────┤
                                      ┌─────────────┴──────────────┐
                                      ▼                            ▼
                           mask_hidden [B,64,d]          instruction_hidden [B,L,d]
                                      │                            │
                              mask_head: d→1                   lm_head: d→V(17)
                                      │                            │
                           reshape [B,1,8,8]                [B,L,17] logits
                           bilinear ↑ [B,1,64,64]                  │
                                      │                      cross-entropy
                           mask_logits → BCE + soft Dice             │
                                      │                            ▼
                                      ▼                     instruction
                             目标空间 mask（最后一帧）

   注：没有 VAE Decoder；没有 flow-matching action expert。
   VAE Decoder 只属于“单独预训练 VAE / 解码重建看看画面”，不属于这条 VLA 前向。
```

GitHub 可渲染的 Mermaid 版本：

```mermaid
flowchart LR
    V["video<br/>[B,3,T,H,W]"] --> E["3D VAE Encoder<br/>TinyCausalVAE / WanVAEAdapter<br/>tokenizer (freeze when pretrained)"]
    E --> Z["z [B,Cz,T',H',W']"]
    Z --> P["flatten + Linear(Cz→d)<br/>+ video_pos_embed"]
    P --> X["x = [video | mask_queries | instruction]<br/>[B, Nv+Nm+L, d]"]
    MQ["mask_queries [1,Nm,d]"] --> X
    T["input_ids [B,L] → embedding + pos"] --> X
    X --> B["N × TransformerBlock<br/>structured attention mask"]
    B --> H1["mask_hidden [B,Nm,d]"]
    B --> H2["instruction_hidden [B,L,d]"]
    H1 --> MH["mask_head d→1<br/>reshape 8×8 → bilinear 64×64"]
    MH --> M["mask_logits [B,1,H,W]"]
    H2 --> LH["lm_head d→V"]
    LH --> L["instruction_logits [B,L,V]"]
```

逐张量的形状推导见 [第 5 课](05_forward_walkthrough.md)。

## 2. VAE 怎么“加”进去

它在模型里的位置是最前面，且**只走 encoder**：

```text
video [B, 3, T, H, W]
  → self.vae.encode(video)
  → z [B, Cz, T', H', W']
  → flatten → self.video_proj(z) → video tokens
```

对应 [model.py:53–68](<C:/Users/HJ01/Documents/deepseek-harness/default-workspace/pi0-3d-vla/src/pi0_3d_vla/model.py#L53-L68>) 和 [model.py:125–137](<C:/Users/HJ01/Documents/deepseek-harness/default-workspace/pi0-3d-vla/src/pi0_3d_vla/model.py#L125-L137>)：

- `Pi0VideoVLA.__init__(config, vocab, vae=...)` 接受任意满足 `encode(video)`、`latent_shape(T,H,W)`、`latent_channels` 的模块；
- 不传就是 `TinyCausalVAE`（默认 toy：`[B,4,2,8,8]`，`Nv=128`）；
- 真实模型传 `WanVAEAdapter(AutoencoderKLWan...)`：`Cz=16`，`T'=1+(T−1)//4`，`H'=H//8`，`W'=W//8`；
- 根据 `latent_shape` 自动算出 `latent_t/h/w`、`Nv = T'·H'·W'`、`Nm = H'·W'`；
- `video_proj = nn.Linear(Cz, d_model)` 把每个 latent token 投到 transformer 宽度；
- `video_pos_embed` 是 `[1, Nv, d]` 的可学习位置编码。

**训练时怎么处理 VAE：**

- 是否冻结由 `train.py --freeze-vae` 控制：开了以后 `self.vae.encode` 在 `torch.no_grad()` 下跑，只训练 transformer/heads；
- `model.set_vae_trainable(False)` 也可冻结；用预训练 VAE（如 Wan）时建议冻结，不建议一开始端到端微调；toy VAE 默认随 VLA 训练（除非传 `--freeze-vae`）；
- VAE 冻结后，latent 可以提前算好缓存，训练时不再重复 encode。

**为什么不是把 π0 放进 VAE：** VAE 只做“视频 → 连续 latent 的压缩表示”，它既不懂指令，也不输出 mask。π0-style 的部分全在 VAE 之后的 transformer 和两个输出头。

## 3. Transformer 具体改了什么

并没有另写一套注意力。改造集中在五处：

1. **输入从 token 表变成 latent**：`video_proj: Cz→d`（加上 `video_pos_embed`），不再是图像 patch 的 linear embedding。
2. **加 `mask_queries`**：`[1, H'·W', d]` 的可学习参数，作为 64 个“解码位置”和视频 tokens 一起进同一个序列。
3. **同一个 self-attention 上套结构化的布尔 mask**（不是增加独立 cross-attention 模块）：

   ```text
   x = [ video_tokens | mask_queries | instruction_tokens ]
   ```

   | Query ＼ Key | video | mask | instruction |
   |---|---|---|---|
   | video | ✅ 双向 | ❌ | ❌ |
   | mask | ✅ | ✅ 双向 | ❌ |
   | instruction | ✅ | ✅ | ✅ 因果 |

   作用：mask 分支不能从 instruction 标签抄答案；video 不能通过读文字再间接泄漏；文本只允许因果看过去及当前。
4. **两个专用输出头**：
   - `mask_head: Linear(d, 1)` 作用在 `h[:, Nv:Nv+Nm]`，`reshape [B,1,H',W']` 后 bilinear 上采样到 `[B,1,H,W]`；
   - `lm_head: Linear(d, V)` 作用在 `h[:, Nv+Nm:]`，配合 next-token cross entropy。
5. **可选规模改造**：`d_model`、层数、头数、MLP ratio 都在 `ModelConfig`，但块内部仍是 pre-norm `SelfAttention → SwiGLU`。v0.1 没有状态输入、没有 action tokens、没有 flow matching。

### 3.1 TransformerBlock 内部：联合 self-attention

每个 block 只有一次 self-attention 和一次 MLP，三类 token 一视同仁：

```text
x ─► RMSNorm ─► SelfAttention(q,k,v 都来自同一 x；结构化 bool mask) ─► + x
  ─► RMSNorm ─► SwiGLU(Linear d→2h, SiLU(gate)×up, Linear h→d) ─► + x
```

关键代码事实（[transformer.py:44–56](<C:/Users/HJ01/Documents/deepseek-harness/default-workspace/pi0-3d-vla/src/pi0_3d_vla/transformer.py#L44-L56>)）：

- 一个 `qkv = Linear(d, 3d)` 给整条 `[video | mask | instruction]` 序列生成 Q/K/V；
- 只有一张 `[1,1,N,N]` 的布尔 `attn_mask` 传给 `F.scaled_dot_product_attention`，`True` 表示允许该 query 看该 key；
- 没有独立的 `cross_attention` 模块。mask query 的 Q 读 video 的 K/V，在信息流上可以说“query 对 memory 的 cross-attention”，但它就是同一张联合 self-attention 矩阵里被 mask 出来的子块，所有 token 共用同一个 block 权重。

因此正确叫法是 **联合 self-attention / joint self-attention**（带结构化的可见性 mask），不是“self-attention + cross-attention 两个子层”。

## 4. 要不要 VAE Decoder？

**计算 mask 和 instruction 的前向不需要 decode。**

理由：

- mask 是“目标区域”的标签，直接在**输入视频像素分辨率** `[B,1,H,W]` 上监督；`mask_head` 的 bilinear 上采样是从 latent 网格 `8×8` 到 `64×64`，这是普通插值，不是 VAE decoder；
- 指令的 CE loss 也只由 `instruction_logits` 算；
- 若只做推理/部署：输入视频 → encoder → transformer → mask/text 就结束了；
- `model.py` 开头也写明：VAE 在这里只当 encoder 用，decoder 是单独预训练 VAE 时才用，VLA 目标不看它。

VAE decoder 只在下面三种情况出现：

| 场景 | 是否用 decoder |
|---|---|
| 单独预训练 VAE（`train_vae.py`，重建 + KL） | 是 |
| 想肉眼检查 latent 重建出来的视频是什么样 | 是（调试/可视化） |
| 本模型的 VLA 前向 / loss / mask + instruction 推理 | **不需要** |

看 mask 效果时，直接把预测 mask 叠在**原始视频最后一帧**上就行，不需要解码 VAE。
如果你的未来路线是“输出/生成视频”，才需要 VAE decoder——所以不要在 v0.1 的 mask/指令任务里加它。

## 5. 三条容易混的边界

- **VAE 的 causal** 是时间卷积只读过去帧；**transformer 的 video tokens** 在 v0.1 是双向的（离线设定，看完整段再回答）。
- `mask_queries` 的数量是 `H'·W'`（空间 latent 网格），**不乘 T'**；它不是在给每一帧出 mask。
- “加 3D VAE”不等于“解码 VAE”；encoder 是必经的 tokenizer，decoder 是可选的调试/生成模块。
