# 05h：参考 SCAIL-2，砍到最小——一个 Wan DiT 的条件对齐

> 参考：[SCAIL-2 论文 (arXiv:2606.10804)](https://arxiv.org/html/2606.10804v1)、[zai-org/SCAIL-2](https://github.com/zai-org/SCAIL-2)。
> 这一页替代 05g 里“双视觉编码器 + 多组对齐 loss + 独立 cross-attention”的复杂路线。第一阶段不拆那么多模块：**一个 Wan DiT + 一个 flow-matching loss，条件全部按 SCAIL-2 的 in-context 接口塞进 DiT**。

## 1. SCAIL-2 真正改了什么

SCAIL-2 的骨干不是新 Transformer，而是 **Wan 2.1 I2V 14B DiT**：

- **3D Causal VAE**：编码视频/参考图/驱动视频；
- **UMT5-XXL**：文本编码；
- **CLIP 视觉特征 + 参考图 Latent**：I2V 原生的视觉条件；
- **DiT 本体不变**：仍然做 flow matching 的多步去噪；
- 改动集中在**条件注入接口**：
  1. **In-context 序列**：条件 latent 直接拼进 DiT token 序列，`[z_ref ; z_t ; z_driv]`；
  2. **In-Context Mask Conditioning**：1 个 environment switch 通道 + K 个 character binding 通道；
  3. **Mode-Specific Shifted RoPE**：给 ref / noisy target / driving 分配不同的时间或空间坐标偏移。

它的原则是：**不新增语义编码器，不新增跨模态对齐 loss；用 token 拼接 + mask 通道 + RoPE 坐标，让 DiT 自己在原有 attention 里分清“谁是谁、看哪里、听谁的”。**

## 2. 映射到我们的机器人任务

先按“第三种目标”：**视频 + 文本 → 3D 时空动作表示（未来视频 latent / 逐帧响应）**，再接连续动作。

```text
z_ref   ← 当前参考画面/场景（要保留的物体、背景、机器人外观）
z_driv  ← 输入的 3D 视频（手抓物体移动的驱动视频，同一个 VAE 编码）
z_t     ← 带噪的目标 latent（未来执行视频 / 目标时空表示，待去噪）
prompt  ← UMT5-XXL 文本条件（如“把瓶子拿起来”）
mask    ← 由输入算出来的角色/绑定通道（不是 GT）
```

DiT 的 token 序列：

```text
[ z_ref tokens | z_t tokens | z_driv tokens ]
       │               │             │
   clean latent     noisy          clean
   t=0 参考         待去噪          驱动/条件
```

### Mask 通道（按 SCAIL-2 的语义）

SCAIL-2 的 mask 不是普通前景 mask，而是告诉 DiT 三件事：

- **黑**：这个位置的环境/背景“不可见”；
- **白**：这个位置的环境/背景“可见”；
- **颜色**：把某一区域的运动和某一个参考对象绑定（character binding）；

其中：

- `Ch0`：environment switch（动画模式从 reference 取环境；替换模式从 driving 取环境）；
- `Ch1..ChK`：K 个 character binding slots，同色区域才共享运动；
- mask 由**输入**的参考图/驱动视频经分割得到，绝不能用去噪目标 GT；
- 在 latent 网格上做空间下采样，并把 4 个时间帧沿 channel 维叠起来，得到 `4(K+1)` 个通道；
- `z_t` 的 mask 通道全 0，mask 只附在 context/condition 一侧。

映射到机器人场景：把“character binding”换成**物体实例绑定**（比如瓶子=1号通道，夹爪=2号通道，目标盒=3号通道），env switch 可以区分“背景/场景从参考帧取”还是“从驱动视频取”。这正是 SCAIL-2 给我们的启发：**用结构化的 mask 通道表达绑定关系，而不是再训练一个 grounding 模型。**

### RoPE 偏移（SCAIL-2 的 Table 1 风格）

SCAIL-2 用不同 `(t,h,w)` RoPE 坐标区分三类 token：

- Animation 模式：`z_ref` 的 `t=0`，`z_t` 的 `t=1..Tv`，`z_driv` 在 `t` 上与 `z_t` 对齐但 `w` 加偏移 `ΔW`；
- Replacement 模式：`z_ref` 在 `h` 上加偏移 `ΔH_ref`，`z_t` 与 `z_driv` 时间范围不同。

在机器人任务里也照抄这个思想：**给 ref、noisy target、driving 分配不同的时间/空间 RoPE 区间**，DiT 不需要额外模块就知道哪个是参考、哪个是带噪目标、哪个是驱动条件。SCAIL-2 正是用这个“RoPE 分化 + mask 通道”把多个任务/数据统一进一个 DiT 训练，不发生训练冲突。

## 3. 训练目标：只留 flow matching

```text
只在 z_t 上算 flow-matching loss：
  x_t = (1 − t)·noise + t·z_target
  u_t = noise − z_target
  L = E[ || v_θ(x_t, t, z_ref, z_driv, prompt, mask) − u_t ||² ]
```

只要一个 loss。**不加** contrastive loss、**不加** grounding loss、**不加** temporal alignment loss、**不加** 3D 位置 loss、**不加**独立 cross-attention / semantic encoder。VAE、UMT5、CLIP 冻结；只训练 DiT（或 LoRA）。

`z_ref / z_driv / mask / prompt` 都是条件，条件如何影响 denoising 由 DiT 的 attention + RoPE + mask 通道自己学。

## 4. 关于“带时间的每步动作指令 + 逐帧 mask”

SCAIL-2 的原生输出是**视频 latent**，不原生输出文本 token。按这个简化路线，最干净的做法是：

- **主输出**是去噪后的 `z_t`，经 VAE 解码成未来视频（或保留 latent 作为 3D 时空动作表示）；
- 逐帧 mask 可以从 `z_t` 的 latent 特征接一个**轻量 mask readout**，不必再接一套语义编码器；
- 带时间的文本计划（如果还要）只用一个**小型 decoder/LM head** 从 DiT hidden state 读出；它属于轻量读出，不再承担“对齐主干”的角色。

也就是说：**先把绑定、身份、角色、条件都交给 SCAIL-2 式 in-context 接口；先不要为了文本计划再设计一整套新模块。**

## 5. 和 05g 相比，砍掉了什么

| 05g 复杂路线 | 05h 简化路线 |
|---|---|
| 额外预训练 VLM 视觉语义分支 | ❌ 先不加；用 Wan + CLIP/UMT5 原生条件 |
| 独立 cross-attention | ❌ 不单独加；用 in-context token + RoPE |
| 对比/grounding/temporal/3D 多组 loss | ❌ 先只留 flow matching |
| 多阶段训练 | ✅ 单个 DiT 端到端（可从 I2V 权重继续训练/LoRA） |
| 物体绑定需要新模块 | ✅ 用 mask 通道表达绑定 |
| 先训练完整 action expert | 仍然放在之后（阶段 2） |

保留的只有：**用 SCAIL-2 的 in-context 条件接口做统一训练，先得到可信的未来视频/时空表示，再讨论连续动作控制。**

## 6. 必须知道的两个边界

1. SCAIL-2 的 mask 通道来自输入分割（参考图 mask + 驱动视频 mask），不是 GT；机器人任务里我们需要先用现成分割/跟踪得到 input-only 的 mask 和 binding 通道，否则会退化成“没有 mask 的 replacement-mode”。
2. SCAIL-2 是人物动画/视频生成的 DiT；它的成功不能直接等价于机器人的“语义对齐已解决”。它解决的是**条件接口统一**，物理可执行动作和闭环成功率仍然要阶段 2 另做验证。
