# 白桌放盒 ACT 版本索引

截至 2026-12-16，原系列有 **20 份**正式完整权重，多阶段任务学习 V1 和 V2 各使用 **3 份**。原系列包含 V9 的微调对照组。V4 另存阶段分类头，V7 只做离线推理实验。多阶段系列的统计仅列入两个验证入口选用的权重，未计入边界调整前的试训和单独保留的推盒对照组。

- **最早训练的 ACT** 是绝对关节角版，验证入口 `--policy act` 默认加载它。
- **后续实验的原版 ACT** 是相对 TCP 版，验证入口单独使用 `--policy act-relative` 默认加载它。做新增模块的对照实验时，用这份权重作基线。
- **12 月 14 日最后四次完整真机测试**用的是 V9-A。它从相对 TCP 原版独立微调，没有继承 V1 到 V8 的阶段判断和动作修正。

## 多阶段任务学习 V1：FSM+ACT

本系列独立编号，与原系列 V1 分阶段修正分开记录。三个 ACT 用各自的示范片段独立训练，沿用相对 TCP 动作、绿框和 50 步动作块。状态机管理松爪、切换和撤手。[两轮真机验证](placement_validation.md#多阶段任务学习-v1)均在搬运阶段停止，后两段尚未在真机上执行。

| [训练与评估报告](../output/placement_policies/20261215_multistage_v1/README.md) | 最佳权重 |
|---|---|
| P5 到松爪位置 | [carry，第 3500 步](../output/placement_policies/20261215_multistage_v1/carry/act/best.pt) |
| 退爪、调姿与接触 | [reposition，第 3500 步](../output/placement_policies/20261215_multistage_v1/reposition/act/best.pt) |
| 推盒 | [push，第 1000 步](../output/placement_policies/20261215_multistage_v1/push/act/best.pt) |

## 多阶段任务学习 V2：FSM+ACT

ACT-1 一直运行到张爪退出，ACT-2 接手后的第一个动作是收爪，ACT-3 负责推送和撤手。原始图像推盒对照组保存在同目录的 `push/`，验证入口使用 `push_progress/`。首轮真机在第 243 拍因搬运目标偏出示教路径范围中止，尚未松爪。[训练与评估](../output/placement_policies/20261215_multistage_v2_retreat/README.md) · [验证记录](placement_validation.md#多阶段任务学习-v2)

| 分工 | 验证入口选用的权重 |
|---|---|
| P5 搬运、下降、松爪、张爪退出 | [carry，第 2500 步](../output/placement_policies/20261215_multistage_v2_retreat/carry/act/best.pt) |
| 收爪、调姿、调整开度、接近盒面 | [reposition，第 3500 步](../output/placement_policies/20261215_multistage_v2_retreat/reposition/act/best.pt) |
| 推盒、停止前推、撤手 | [push_progress，第 2500 步](../output/placement_policies/20261215_multistage_v2_retreat/push_progress/act/best.pt) |

## 四个基础模型

这四组使用相同的 50 条示范，45 条训练、5 条验证。输入包括画有绿框的 D455 全局图、腕部图、实测六轴关节角和夹爪开度。目标位置只通过绿框传入。每次预测 50 步，每步最后一维都是绝对夹爪开度。相对动作的 50 步共用查询时的实测姿态作为参照。

| 版本 | 每步前六维预测什么 | 完整权重 |
|---|---|---|
| 绝对关节角 | 六个关节各自要到达的角度 | [最早的 ACT，第 2500 步](../output/placement_policies/20261211_1412/act/best.pt) |
| 相对关节角 | 相对当前六个关节角的变化量 | [relative_joints](../output/placement_policies/action_matrix/relative_joints/act/best.pt) |
| 绝对 TCP | 末端在基座系中的位置，以及相对固定参考方向的旋转 | [absolute_tcp](../output/placement_policies/action_matrix/absolute_tcp/act/best.pt) |
| 相对 TCP | 末端相对当前位置的位移，以及相对当前朝向的旋转 | [后续基线，第 4000 步](../output/placement_policies/20261211_194823_act_relative_tcp/act/best.pt) |

[动作表示对照报告](../output/placement_policies/action_matrix/README.md)中的绝对关节角 ACT 和相对 TCP ACT 均链接到上表原文件。四组用同一套 ACT 架构，做了 Piper 单臂 7 维等任务适配。详见[训练说明](../training/README.md)。

## 后续实验从哪里分支

下图按实验设计分组。分阶段 V1 和模板 V2 各自使用冻结的相对 TCP 原版。V2 沿用 V1 的设计思路和数据缓存。

```text
相对 TCP 原版
├─ 联合监督（全模型微调）
├─ V1 分阶段修正
├─ V2 模板化修正
│  ├─ V3-A 撤手 Y 偏置
│  └─ V3-B 撤手 Y 偏置 + 推距条件
│     ├─ V4 历史阶段分类
│     └─ V5-A / B / C 单帧视觉阶段分类
│        └─ 其中 V5-B
│           ├─ V6 推盒与撤手分别修正 Y → V7 调整历史预测权重
│           └─ V8-A / B 推盒与撤手共用 Y 修正
│              └─ V8-C 从 A 微调，改用目标 TCP Y 减实测 TCP Y
├─ V9 对照 / A / B（直接微调原版，比较目标框坐标的输入方式）
└─ V10-A（与 V9-A 相同架构和初始化，增加关键位置监督）
```

## 各版新增内容与权重

这里的 X 指松爪时的横向位置，D 指整段推盒行程，Y 是推盒和撤手所在的运动轴。动作修正指在 ACT 原本的预测上加一个学出来的调整量。

| 实验报告 | 主要变化 | 权重 |
|---|---|---|
| [联合监督](../output/placement_policies/20261213_joint_goal_act/README.md) | 从绿框预测松爪 XYZ 和推距 D，增加 X、Y 动作修正和换目标训练。整个 ACT 一起微调。 | [joint_goal_act](../output/placement_policies/20261213_joint_goal_act/act/best.pt) |
| [V1 分阶段](../output/placement_policies/20261214_phase_goal_act/README.md) | 冻结原版，增加八阶段分类。结合置信度、高度和接触距离等条件，搬运时只修正 X，推盒时只修正 Y。 | [phase_goal_act](../output/placement_policies/20261214_phase_goal_act/act/best.pt) |
| [V2 模板化](../output/placement_policies/20261214_template_act_v2/README.md) | 用配置指定每个阶段可用的目标和动作轴，去掉 V1 的固定接触点、高度和剩余距离条件。 | [V2](../output/placement_policies/20261214_template_act_v2/act/best.pt) |
| [V3 撤手](../output/placement_policies/20261214_template_act_v3/README.md) | 冻结 V2，单独学习推完后的撤手。A 学习 Y 偏置，B 再根据 D 调整偏置。 | [A](../output/placement_policies/20261214_template_act_v3/V3-A/act/final.pt) · [B](../output/placement_policies/20261214_template_act_v3/V3-B/act/final.pt) |
| [V4 历史阶段分类](../output/placement_policies/20261214_transition_v4/README.md) | 在 V3-B 上用 GRU 判断阶段，对比 1、8、16、31 帧窗口。 | [阶段头](../output/placement_policies/20261214_transition_v4/)需配合 V3-B |
| [V5 视觉阶段分类](../output/placement_policies/20261214_visual_phase_v5/README.md) | 从 V3-B 出发，用当前帧判断阶段。A 用关节状态和全局视觉特征，B 再加 ACT 预测动作，C 再加腕部视觉特征。 | [A](../output/placement_policies/20261214_visual_phase_v5/V5-A/final.pt) · [B](../output/placement_policies/20261214_visual_phase_v5/V5-B/final.pt) · [C](../output/placement_policies/20261214_visual_phase_v5/V5-C/final.pt) |
| [V6 视觉动作修正](../output/placement_policies/20261214_visual_action_v6/README.md) | 冻结 V5-B，让 D455 视觉特征直接参与动作修正。推盒、撤手分别用一个网络修正 Y。 | [V6](../output/placement_policies/20261214_visual_action_v6/final.pt) |
| [V7 时间集成](../output/placement_policies/20261214_ensemble_reset_v7/README.md) | 复用 V6 的输出，对比转入撤手时保留、清空或逐渐降低旧预测的权重。 | 无新权重 |
| [V8 连续 Y 修正](../output/placement_policies/20261214_continuous_y_v8/README.md) | 从 V5-B 出发，推盒和撤手共用一个网络来修正原始 Y。A 将新分支的视觉输入置零，B 输入 D455 特征。两版主模型都看图。 | [A](../output/placement_policies/20261214_continuous_y_v8/A/final.pt) · [B](../output/placement_policies/20261214_continuous_y_v8/B/final.pt) |
| [V8-C TCP Y 误差纠偏](../output/placement_policies/20261216_continuous_y_v8c/README.md) | 继承 V8-A 的连续纠偏，按手选框拟合推送终点 TCP Y，每拍减去实测 Y，仅微调共享 Y 纠偏分支。已做离线验证。 | [C](../output/placement_policies/20261216_continuous_y_v8c/C/final.pt) |
| [V9 目标坐标](../output/placement_policies/20261214_goal_attention_v9/README.md) | 从原始相对 TCP ACT 冻结视觉主干并微调部分网络。三组都保留绿框。对照组只微调，A 把框中心坐标编码为一个额外输入送进编码器，B 把同一目标向量加到解码器的 50 个动作查询上。 | [对照](../output/placement_policies/20261214_goal_attention_v9/control/final.pt) · [A](../output/placement_policies/20261214_goal_attention_v9/A/final.pt) · [B](../output/placement_policies/20261214_goal_attention_v9/B/final.pt) |
| [V10-A 关键位置监督](../output/placement_policies/20261215_endpoint_v10/README.md) | 保留 V9-A 的编码器位置 token，从相对 TCP 原版微调。增加松爪首拍 X、推送末拍 Y 的 Smooth L1 损失。已完成离线评估，尚未实机验证。 | [A](../output/placement_policies/20261215_endpoint_v10/A/final.pt) |

## 如何解读最近的实验

V9-A 的数值坐标响应比 V9-B 稳定，但换框回放尚未显示可靠的推距调整。[四次完整真机记录](../output/placement_policies/20261214_goal_attention_v9/bias_audit/README.md)中，盒心均在画面中偏上，最终偏差为 6.3 至 17.0 像素。每个位置只测了一次，无法据此给版本排出真机成功率高低。

[验证入口](../docs/placement_validation.md)里的双模型切换、Y 轴增量集成及 V9-A 推盒撤手后自动结束，都是推理或控制选项。开启这些选项不会产生新 ACT 权重。
