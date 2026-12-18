# 第 2 课：3D 视频 VAE —— 把一段视频压成时空 tokens

## 1. 为什么不能直接把像素给 Transformer

玩具输入是 `8×64×64` 的 RGB 视频，共 `8×64×64×3 = 98,304` 个数。如果按 8×8 patch 展平，也有 `8×8×8 = 512` 个 patch tokens；分辨率到 480×480、帧数到 33 帧时，token 数会涨到数万，attention 的 `O(N²)` 直接爆炸。

视频 VAE 做两件事：

1. **压缩**：时间上合并相邻帧，空间上合并相邻 patch；
2. **学习紧凑的连续表示**：不是手写 patchify，而是用重建目标学出“哪些时空结构重要”的 latent。

在 VLA 里，VAE 只负责 **tokenizer**：把视频变成一组 token，后面的 Transformer 在这些 token 上做预测。和图像 VLM 用 ViT patch embedding 的角色类似，只是这里的 token 自带时间维。

## 2. 张量约定与压缩率

代码中 5D 张量的维度顺序固定为：

```text
视频:   [B, C=3, T, H, W]        RGB ∈ [-1,1]
latent: [B, Cz, T', H', W']      不限制 Cz
```

`VAEConfig` 默认：

```python
base_channels = 24
latent_channels = 4
temporal_downsample = (False, True, True)
spatial_downsample  = (True, True, True)
```

所以：

```text
时间压缩 = 2^(0+1+1) = 4
空间压缩 = 2^(1+1+1) = 8
```

例：输入 `[B,3,8,64,64]`

```text
stem + stage0:  T=8,  H=64, W=64, C=24      (只做空间下采样)
stage1:         T=4,  H=32, W=32, C=48      (时间×1/2，空间×1/2)
stage2:         T=2,  H=16, W=16, C=48      (时间×1/2，空间×1/2)
to_latent:      T'=2, H'=8, W'=8,  Cz=4     (mean 和 logvar 各 4 通道)
```

因此 `Nv = T'·H'·W' = 2×8×8 = 128` 个视频 tokens。Mask query 数量 `Nm = H'·W' = 64`。这两个数在 `Pi0VideoVLA.__init__` 中被计算出来，之后所有位置编码长度都依赖它们。

> 注意：**Wan2.1 的压缩率也是 4× 时间和 8× 空间，但帧数规则不同**：它要求 `T = 4n+1`（如 9、17、33），编码结果是 `1 + (T-1)/4` 个 latent 帧。我们的 tiny VAE 要求 `T` 是 4 的倍数（8、16…）。如果你把 `max_frames` 从 8 改成 9 用于 tiny VAE，`TinyCausalVAE.latent_shape()` 会直接抛 `ValueError`，提醒你改数据。

## 3. 因果卷积：为什么 pad 是 `k - s`，不是 `k - 1`

这是这一课最容易写错的地方。看 `vae.py` 的 `CausalConv3d`：

```python
self._temporal_pad = kt - st
...
x = F.pad(x, (..., self._temporal_pad, 0))  # 只在时间轴左侧补
```

### stride = 1

`k=3, s=1` → 左 pad `2`。输出第 `t` 帧读取输入 `t-2, t-1, t`，只看当前和过去。这就是普通因果卷积。

### stride = 2（时间下采样）

如果照搬 `k-1=2`，输出第 `o` 个会读取输入 `2o-2, 2o-1, 2o`。对于 `T=8`：

```text
输出帧 0 读 [-2,-1, 0]     → 输入 0
输出帧 1 读 [ 0, 1, 2]     → 输入 0,1,2
输出帧 2 读 [ 2, 3, 4]
输出帧 3 读 [ 4, 5, 6]     → 输入帧 7 被丢掉了！
```

而我们的输出是要表示“块”的。正确的做法是让输出第 `o` 帧负责输入块 `[o·s, (o+1)·s - 1]`，即最远读到 `(o+1)s - 1`。对 `k=3, s=2`：

```text
左 pad = k - s = 1
输出 o 读输入 2o-1, 2o, 2o+1
o=0: [-1, 0, 1]       → 覆盖 0,1（-1 是零填充）
o=1: [ 1, 2, 3]
o=2: [ 3, 4, 5]
o=3: [ 5, 6, 7]       → 覆盖到最后
```

这样既**没有未来泄漏**（输出块截止到 `2o+1`），也**没有丢掉末尾帧**（最后一块包含帧 7）。`tests/test_vae.py` 里的 `test_last_input_frames_are_not_silently_dropped` 就是防这个 bug 的回归测试。

### 两层下采样后的感受野

默认采样模式在 stage1 和 stage2 做时间下采样。可以算：

- 第一层下采样后，stage1 的输出 `j` 最远看到 video 帧 `2j+1`；
- 第二层下采样后，最终 latent 帧 `t'` 最远看到 video 帧 `2(2t'+1)+1 = 4t'+3`。

所以：

- latent 帧 0 ← 输入帧 0…3；
- latent 帧 1 ← 输入帧 0…7；
- 改动 video 帧 4…7，**不能**改变 latent 帧 0；但应该改变 latent 帧 1。

这正是 `test_temporal_causality_of_encoder` 检查的内容。注意这里的 “causal” 是对**块结束时间**而言：latent 帧 0 可以看输入帧 0..3，因为它代表的是第一个块；它不是“只由第 0 帧决定”。训练时整段视频一起送入，卷积仍按时间因果地计算，因此你可以后续做流式/分块推理；但全段编码的输出对每一块只依赖已结束的块，不会偷看后面的块。

### 为什么不用 GroupNorm

常见的图像 VAE 用 `GroupNorm(C,T,H,W)` 或 BatchNorm 对整段做归一化。只要归一化统计量跨时间求，前面的帧就会依赖未来帧的数值，因果性就被破坏了。因此 `vae.py` 用 `RMSNorm5d`：**只对通道维在每个 `(b,t,h,w)` 位置独立归一化**，不在 `T/H/W` 上聚合。Decoder 的 upsampling 用 `repeat_interleave` + causal conv，同样没有引入未来。

## 4. `TinyCausalVAE` 结构走读

打开 `src/pi0_3d_vla/vae.py`，按调用顺序看：

```text
video [B,3,T,H,W]
  └─ stem: CausalConv3d(3 → c, k=3)
      └─ encoder_stages[0]: ResBlock(c→c) + RMSNorm + Down(空间/2, 时间不变)
      └─ encoder_stages[1]: ResBlock(c→2c) + Down(时间/2, 空间/2)
      └─ encoder_stages[2]: ResBlock(2c→2c) + Down(时间/2, 空间/2)
          └─ RMSNorm → SiLU → to_latent: CausalConv3d(2c → 2·Cz)
              ├─ mean  [B,Cz,T',H',W']
              └─ logvar [B,Cz,T',H',W']  (clamp 到 [-10,10])

latent z
  └─ from_latent: CausalConv3d(Cz → 2c)
      └─ decoder_stages: CausalUpsample(重复/上采样 + causal conv) + ResBlock
          └─ RMSNorm → SiLU → to_rgb: CausalConv3d(c → 3)
              → recon [B,3,T,H,W]
```

关键类：

- `CausalConv3d`：时间因果 padding + 空间对称 padding，继承自 `nn.Conv3d`；
- `RMSNorm5d`：每个时空位置独立归一化通道；
- `CausalResBlock`：pre-norm 残差块，两个 causal 3D conv；
- `CausalDownsample`：kernel=3、stride=(2,2,2) 或只空间下采样的 conv；
- `CausalUpsample`：先在时间/空间 `repeat_interleave(2)`，再 causal conv；
- `TinyCausalVAE.encode()` 返回 **posterior mean**（默认 `sample=False`）；`forward()` 默认 `sample=True` 用于 VAE 训练。

为什么 `to_latent` 输出 `2·Cz` 通道？因为对角高斯后验同时预测均值 `μ` 和 log 方差 `log σ²`。下游 VLA 分支使用 `encode()` 的确定性均值作为 tokenizer（不需要采样噪声）；VAE 预训练用 `forward()` 重参数化采样和 KL。

## 5. 训练 VAE：重建 + KL

`vae.py` 的 `forward` 计算：

```text
L_recon = |recon - video|_1
L_KL    = 0.5 · Σ (μ² + σ² - 1 - log σ²)   （对通道和时空求和，再对 batch 平均）
L_VAE   = L_recon + β · L_KL
```

实现里 `kl_weight` 默认 `1e-4`（`losses.vae_loss_terms`），用较小 β 是因为玩具训练步数少，KL 权重太大会把 latent 压成噪声、重建还没学好。真实 VAE 预训练有专门配方和大量视频数据，本仓库不指望用玩具 VAE 学到高质量视频生成。

运行 `python -m pi0_3d_vla.train_vae --steps 200 --out runs/vae_tiny` 后：

- 保存 `runs/vae_tiny/checkpoint.pt`（`save_vae_checkpoint` / `load_vae_checkpoint`）；
- 将 `--vae-checkpoint runs/vae_tiny/checkpoint.pt --freeze-vae` 传给 `train.py` 可以把该编码器加载进 VLA 并冻结。

**注意**：joint 训练 VLA 时，`Pi0VideoVLA` 只调用 `self.vae.encode()`，不会调用 VAE decoder，所以 decoder 参数在 VLA loss 中没有梯度。如果你不加 `--freeze-vae`，`optimizer` 虽然包含 decoder 参数，但它们没有 grad，会被 AdamW 跳过；encoder 仍可被 VLA 目标微调。真实实验建议 `--freeze-vae`。

## 6. 换上真实的 Wan2.1 VAE

`src/pi0_3d_vla/wan_adapter.py` 提供了薄适配器 `WanVAEAdapter`，接口与 `TinyCausalVAE` 对 VLA 暴露的部分一致：

```python
adapter.latent_channels                 # 16
adapter.latent_shape(T, H, W)           # (1+(T-1)//4, H//8, W//8)
adapter.encode(video) -> z              # (z - mean) / std，默认取 posterior.mode()
adapter.decode(z) -> video              # z * std + mean 后调用 Wan decode
```

来源依据（diffusers v0.35.1 的 `AutoencoderKLWan`）：

- `z_dim=16`；encoder 时间下采样 `[False, True, True]` → 4×，空间 8×；
- `latents_mean` / `latents_std` 是每个 latent 通道的均值/标准差，用于归一化；
- `encode()` 返回 `AutoencoderKLOutput.latent_dist`，有 `.mode()` 和 `.sample()`；
- `decode()` 返回 `DecoderOutput.sample`，输出被 clamp 到 `[-1,1]`；
- 帧数：第一帧 + 之后每 4 帧一组，即 `T=4n+1`，得到 `1+(T-1)/4` 个 latent 帧。

组合示例（**未在本机执行；会从 Hugging Face 下载权重，需要 diffusers**）：

```python
from pi0_3d_vla.wan_adapter import load_wan21_vae
from pi0_3d_vla.config import ModelConfig, VAEConfig
from pi0_3d_vla.model import Pi0VideoVLA
from pi0_3d_vla.vocab import toy_vocab

vae = load_wan21_vae()  # Wan-AI/Wan2.1-T2V-1.3B-Diffusers 的 vae 子目录；不会自动下载，除非你调用
cfg = ModelConfig(
    d_model=768,
    n_layers=12,
    n_heads=12,
    max_frames=9,          # Wan 的 4n+1 规则
    image_size=224,        # 必须是 8 的倍数；latent 为 3×28×28
    max_instruction_tokens=64,
    vae=VAEConfig(latent_channels=16),
)
model = Pi0VideoVLA(cfg, toy_vocab(), vae=vae)
```

这段只说明 **tokenizer 接口**已经打通。要用于真实任务，还需要：

1. 真实数据（视频帧数、分辨率符合 Wan 的约束）；
2. 真实语言词表/解码器（见第 6 课）——上面的 `toy_vocab()` 只认识 17 个词；
3. 合适的 Transformer 规模、显存和训练预算；
4. 如果上游 Wan VAE 版本不同（如 Wan2.2 residual VAE），先核对它的 config 和 encode/decode 返回类型，再写同样薄的适配器并加 fake-backbone 单元测试。

## 7. 常见错误清单

| 症状 | 可能原因 | 检查 |
|---|---|---|
| 改变靠后的帧，前面的 latent 也变了 | 时间卷积用了对称 padding；用了跨时间的 Norm；decoder 里条件泄漏 | 只允许 causal pad；用 `RMSNorm5d`；跑 `test_temporal_causality_of_encoder` |
| 改变最后一帧，latent 完全不变 | stride=2 时照搬 `k-1` padding，丢了尾部帧 | 用 `k-s` padding；跑 `test_last_input_frames_are_not_silently_dropped` |
| `T=9` 在 tiny VAE 上炸 | tiny VAE 要求 T 被 4 整除；9 是 Wan 的规则 | 用 T=8 或 12 给 tiny；Wan 用 9/17/33 |
| token 数和位置编码长度不匹配 | 改了 `image_size`/`max_frames`/下采样配置但没同步配置 | `ModelConfig` 的 latent grid 与 `vae.latent_shape()` 应一致 |
| 训练 VAE 后 VLA 没有改善 | VLA 只用了 encoder mean；decoder 参数没收到梯度是正常的 | 看 `trainable` 与 requires_grad；真实实验直接冻结预训练 Wan VAE |

## 8. 练习

1. 不运行代码，手算 `VAEConfig(base_channels=24, latent_channels=4)` 对 `[2,3,12,64,64]` 的 latent shape（答案：`[2,4,3,8,8]`）。
2. 如果把 `temporal_downsample` 改成 `(True, True, True)`，对 T=8 会发生什么？（提示：`T=8` 经三次减半后为 1；latent 只剩 1 帧；感受野覆盖全片；`latent_shape` 仍合法，但 temporal_factor=8，最大帧数要能整除 8。）
3. 看 `tests/test_vae.py`，用一句话解释每个测试防的是什么 bug。
4. 挑战：给 `WanVAEAdapter` 写一个 fake-VAE 测试（仓库已有 `tests/test_wan_adapter.py` 可参考），验证 `latents_mean/std` 的归一化与反归一化是互逆的。
