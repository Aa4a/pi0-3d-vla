# 05i：RGB-D 只是多一路 Depth——但要带三样元数据

## 1. 数据形状

对 30 FPS、1920×1080、10 秒的 clip（300 帧）：

```text
RGB:   [300, 1080, 1920, 3]      # uint8, 1.87 GB
Depth: [300, 1080, 1920, 1]      # uint16 毫米约 1.24 GB；float32 约 2.49 GB
对齐后：[300, 1080, 1920, 4]     # 这只是数据接口，不是可直接喂给 Wan 的形状
```

除了这两个数组，还必须保存：

```text
intrinsics K          fx, fy, cx, cy（以及畸变参数）
camera→robot          R, t（相机外参；不同相机位姿要单独存）
depth scale/unit      例如 1 LSB = 1 mm；无效值 0/NaN 的 mask
```

没有 `K` 和外参，深度只能算相机系下的 3D 点，不能直接变成机器人基座坐标。

## 2. 先看 Wan 的输入约束

- Wan VAE 的时间规则是 `T = 4n+1`（如 33、81），不是任意 300 帧；训练需要按 clip 切片/滑窗；
- 空间 H、W 需要能被 8 整除（SCAIL-2 建议能被 32 整除）；1920×1080 需要 resize/crop/pad；
- Wan VAE 的输入约定是 **3 通道 RGB**，`in_dim=16` latent；不能只把 tensor 改成 4 通道就丢给原 VAE；
- 所有模态最好用同一 VAE latent 空间，只有这样才能直接 in-context 拼到同一个 DiT 序列里。

## 3. 按 SCAIL-2 的最小改法：把 Depth 当一路条件 latent

不改 DiT 主体、不加新的对齐 loss：**depth 只作为单独的一组条件 token**：

```text
[ z_ref_rgb | z_ref_depth | z_t | z_driv_rgb | z_driv_depth ]
                       （干净的 context）      （带噪目标）     （驱动/输入条件）
```

- **Depth 预处理**：截断到传感器有效范围（比如 0.1–5m），无效像素填 0，并用一个 mask 通道保留 valid/invalid；归一化到 Wan 的 `[-1,1]` 区间；
- **经过同一 Wan VAE**：把单通道 depth 复制成 3 通道灰度视频送入 VAE（不改 VAE 权重），得到 `z_depth [B,16,T',H',W']`；如果怕 RGB VAE 对深度统计不合适，可以给 depth 训练一个轻量 VAE/adapter，但仍然与 RGB 共用 DiT 空间；
- **拼接**：把 depth latent 当作另一组 clean context tokens，用 RoPE 的不同 w/h/time 偏移区分它和 RGB/目标；
- **mask 通道**：depth valid/invalid 用已有 mask channel 表达；目标 `z_t` 的 mask 全 0，mask 只来自输入；
- **训练**：仍然只有 flow matching loss，depth token 作为 condition 被 attention 读取。

如果以后要**生成未来 depth**（不是仅把当前 depth 当条件），再加一个目标深度 latent 组
`z_t_depth`，和 RGB 的 `z_t` 共享同一个 flow-matching 目标即可。

不要做的：直接把 Depth 作为第 4 通道塞到 Wan 的 patch_embedding（预训练权重不匹配，必须改第一层并重训/适配）；更不要没有有效 mask 就用 0 当真实深度。

## 4. 从 RGB-D 到机器人坐标

```text
Z = depth[v,u]
X = (u − cx) / fx * Z
Y = (v − cy) / fy * Z
p_base = R_cam→base · [X,Y,Z]^T + t_cam→base
```

这只对**对齐后**的 RGB-D 有效。深度相机的孔洞、透明/反光物体（玻璃瓶、水面）、边缘噪声必须用 valid mask / confidence 标出，否则“看起来有 3D”其实坐标是错的。

## 5. 结论

**数据接口上，RGB-D 相比普通视频确实只是多一路 Depth（4 vs 3 channels）；在 SCAIL-2 式单 DiT 方案里，最省事的是用 Wan VAE 把 depth 也编码成 latent，作为 in-context 条件 tokens，用 RoPE 和 mask 通道区分，不需要新增 encoder 或对齐 loss。** 但必须带 `K / 外参 / depth scale / valid mask` 才能用于机器人 3D 坐标。
