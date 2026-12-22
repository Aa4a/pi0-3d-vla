# 05g：方向确认——先做“3D 时空动作表示”，再接连续控制

> 注：本页的 3D 表示/时间/3D 评测目标仍有效，但“双视觉编码器 + 多组对齐 loss + 独立 cross-attention”的复杂路线已被 [05h](05h_scail2_style_wan_dit.md) 的 SCAIL-2 式单 DiT 条件注入方案取代。第一阶段只做 in-context 条件 + mask 通道 + RoPE + flow matching。

## 1. 目标决议

主路线选 **第三种 → 第二种**：

```text
阶段 3：视频 + 文本 → 3D 时空动作表示
        （物体实例、动作阶段/时间区间、3D 空间位置/轨迹、空间关系）
                    ↓
阶段 2：在上述表示上接 action expert → 连续机械臂动作（XYZ/旋转/夹爪）
```

第一种“视频 + 文本 → 3D 位置 + 动作指令”是阶段 3 的**感知子问题**，不是独立的最终目标。
当前仓库更接近第一种的教学原型：2D 逐帧 mask + 带时间的文字步骤，还没有真正的 3D 表示。

## 2. 为什么先 3 后 2

- **目标不存在歧义**：第三种的输出可以按物体、帧、坐标评估；第二种的成功率很难判断究竟是语义、时序还是控制层出错；
- **监督来源不同**：语义/实例可以从检测或 VLM 蒸馏得到；时间阶段可以从标注或动作分割得到；3D 需要相机标定、深度/多视角或仿真真值。混在一个 loss 里很难 debug；
- **下游控制器需要结构化输入**：连续动作生成器需要“抓哪个物体的哪个 3D 点、何时抓、放到哪里”，而不是只有一句文本和一张 2D mask。

## 3. “3D 时空动作表示”具体包含什么

一条 clip 的目标结构（真实数据 schema 的可选扩展）：

```text
prompt:              自然语言任务（如“把桌面左侧的红色瓶子拿起来，放到右侧蓝色盒子里”）
video:               RGB [T,3,H,W]
camera:              intrinsics K, extrinsics T_base_cam（或标定 ID）
instances:           object_id / class / 每帧 2D mask / 3D 中心与姿态（可选）
phases:              [{start_frame, end_frame, phase_label}]  # reach/grasp/lift/move/place
contacts:            抓取/释放事件的时间戳与夹爪开合
robot_state:         可选：末端位姿、关节角、夹爪状态
trajectory:          可选：物体或末端在相机系/机器人基座系的 3D 轨迹
```

其中：

- **2D mask 不是 3D 位置**：像素 mask 只说明“画面哪块”；要执行必须经过深度/多视角/标定映射到相机系，再到机器人基座系；
- **时间区间是独立的监督**：不仅生成“reach/grasp/lift”这些词，还要输出每步的起止时间，并接受逐帧阶段标签/边界监督；
- **物体实例 ID 必须稳定**：同类两个瓶子要靠检测/跟踪和语言指代消歧，而不是只靠全局文本相似度。

## 4. 架构上的分阶段改造

现有 `pixel VAE → video tokens → joint Transformer → mask/plan` 可以保留为**阶段 3 的骨架**，但需要：

1. **增加预训练视觉语义分支**（如 SigLIP/DINOv2 或 VLM 视觉塔）：提供物体类别、实例和语言 grounding；Wan VAE 继续保留运动/外观/时序信息。两个分支融合前先各自做投影/对齐。
2. **显式跨模态交互与监督**：可以保留联合 self-attention，但增加独立 cross-attention 或 adapter 作为对照；更关键的是增加 grounding / temporal / 3D loss，否则换注意力模块也不等于对齐。
3. **物体实例 grounding**：文本指代 → 实例 mask / 3D box；必须单独评测 mIoU / 实例准确率。
4. **时间阶段 head / 对齐 loss**：预测每个阶段的起止帧或逐帧阶段类别（例如 GRASP/LIFT 的边界 F1、时间误差），不再只靠 `<t_s> <t_e>` 文本 token 的 CE。
5. **3D 几何分支**：深度/点云 + 相机内参 + 相机→机器人外参 → 3D 中心/姿态预测；加 `L_3D = ||p_hat − p||_1`（以及朝向/姿态损失）。
6. **最后**才加 action expert + flow matching：它读取上述结构化表示和状态，输出连续动作 chunk；不要把“加 flow matching”当作对齐的替代品。

建议的 loss 组合（按标签可得性逐项启用）：

```text
L = L_mask/grounding + λ_phase · L_temporal_boundary
  + λ_pose · L_3D_position/rotation + λ_traj · L_trajectory_consistency
  + (可选) λ_cl · L_video_text_contrastive
  + L_plan/语言 CE（可选）
  + L_action（只有阶段 2/有动作标签时）
```

对比损失只保证“视频与句子的全局匹配”，**不能替代实例 grounding、时序边界或 3D 坐标监督**。

## 5. 当前仓库的诚实定位

- 当前 mask 输出仍是 2D 像素 `[B,T,1,H,W]`，不是 3D 坐标/位姿；
- `temporal_mask=True` 的逐帧目标在 caption toy 里只是把目标垫复制到每帧；`PlanSyntheticDataset` 的 toy 逐帧 mask 是运动物体框，但仍然是合成 2D 数据，没有真实运动/遮挡/3D 标注；
- 共享 QKV 的联合 attention 不是错误，它只保证“能交换信息”，并不保证语义对齐；
- 独立 cross-attention 是一个值得做消融的**结构选项**，不是优先于数据和监督的万能修复；
- 目前没有真实机器人状态/动作、没有真实成功率，任何“alignment 成功”的说法都必须有对应评测。

## 6. 下一步验收（在动 action expert 之前）

1. 在一个小规模**带 3D 标注的仿真任务**（有相机内参、物体姿态、阶段标签）上，先让阶段 3 的表示跑通；
2. 报告：实例 mask mIoU / 语言指代准确率、阶段边界 F1 / 时间误差、3D 位置误差（cm）、轨迹 ADE；
3. 在这些指标稳定后，再把结构化表示接到 action expert + flow matching，并做闭环/仿真成功率评估。
