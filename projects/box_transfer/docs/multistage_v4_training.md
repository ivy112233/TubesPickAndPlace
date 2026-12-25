# 多阶段任务学习 V4 · 视觉子目标、切换网络与三个 ACT

[整盒搬运首页](../README.md) · 本页命令默认从 `projects/box_transfer/` 执行。实验权重、数据和报告的路径相对于该目录，需在保存了对应批次的工作站上查看。

本实验使用 V2 的三个独立 ACT（`output/placement_policies/20261215_multistage_v2_retreat/README.md`） 初始化动作模型，沿用 [V3 的有序切换设计](multistage_subgoal_transition.md)，新增双相机以外的显式视觉误差。所有结果来自固定示教或历史回放。没有接入机械臂、覆盖旧权重或改变当前真机控制器。

## 数据和输入

- 原始数据为 50 条示教。沿用 V2 的完整轨迹划分，训练 45 条，验证 1、18、27、35、45。验证集已用于选择模型和迭代设计，未另设独立测试集。
- 子目标样本（`output/placement_validation/diagnostics/20261215_visual_subgoals/README.md`）来自 4 个时刻和 2 个相机。按训练集的最终目标框中心拟合松爪前、退出后和推送前的盒心。推送终点直接用输入目标。最终目标由示教结束画面标注，部署时需由外部指定。推理不读取当前试验的未来图像。
- 逐拍对齐两路 RGB、六轴关节、夹爪开度和下一拍动作标签。在未绘制目标框的 D455 帧中分割盒盖，提取面积质心和方盒模 90 度方向。使用对应观测时间之前最近的有效帧。相机目标标记只出现在 ACT 的 RGB 输入中。历史真机日志已叠加绿框，回放检测时屏蔽精确绿色，无法恢复被遮挡像素。
- [15 维输入](../training/visual_subgoals.py)包括可见性、期望与实际盒心差、盒盖方向、最近 3 拍位移、最终框心、末端 X 误差、估计的相对 XY 和相对示教推姿的旋转向量。相对 XY 用目标映射在接触位置附近做线性近似，未测量指尖接触力。角度和位移由顶视图提取。腕部画面由原 ACT 图像编码器处理。盒盖不可见时给出缺测标记并清零相关量。
- 可见性审计（`output/placement_policies/20261215_multistage_v4_visual/audit.json`）统计到搬运 19,689 / 33,699 拍，调姿 18,913 / 18,913 拍，推盒 14,399 / 14,399 拍。200 个示教关键时刻均有检测。检测率不能衡量分割准确率，尤其在搬运初段和遮挡时。

## 训练和切换

[动作训练](../training/train_visual_subgoals.py)在两个状态投影层分别加入零初始化视觉分支，三个 ACT 各微调 1,500 步，批量 16，种子 42。基础学习率 0.000003，新增输入分支 0.0006，余弦衰减。保留 50 步相对 TCP 表示、动作掩码、推盒进度和 V2 的事件采样及辅助损失。每 250 步验证，沿用 V2 的选模分数。[松爪对照](../training/refine_visual_release.py)从相同 V2 权重出发，再训练 1,000 步，学习率减半，增加首步夹爪二元交叉熵。两种配置有多处差异，不能将表现差异完全归因于一个损失项。

[切换网络](../training/visual_transition_v4.py)使用两层因果 Transformer。子目标编号与 14 个历史观测组成序列，过去观测最远追溯 42 拍。每个观测有 8 维本体状态及差分，另加 15 维视觉和几何输入。独立训练 2,000 步，批量 152，种子 42。包含变速、停顿、提前接管、错位、未松爪、未收爪和缺测样本。合成负样本只监督切换，未给 ACT 编造纠偏动作。

运行回放只读当前阶段的完成分数，达到 0.5 可向前切一段。ACT-1 负责搬运、松爪及张开退出，ACT-2 收爪、调姿、调整开度及接近，ACT-3 推送及撤手。先在各段内切训练标签，再生成动作块。回放按实际路由分段，时间集成按段重启。末段结束沿用 V2 实测回撤和停稳判定。真机放置成功需要另外判断实际盒心。

## 复现

在项目目录使用本机训练环境。完整重训需要独立的新输出目录。下列训练命令描述首次运行的顺序，已有实验可直接运行最后两条复核命令。切换网络的训练与 ACT 微调相互独立，均使用同一实验配置。

```bash
export PYTHONPATH="$PWD/src:$PWD/..:$PWD/../../pyAgxArm:$PWD/scripts:$PWD/training:$HOME/.cache/box_transfer/act:$HOME/.cache/box_transfer/act/detr"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
P="$HOME/miniforge3/envs/umi_blackwell/bin/python"
"$P" training/visual_subgoals.py
"$P" training/train_visual_subgoals.py
"$P" training/refine_visual_release.py
"$P" training/visual_transition_v4.py
"$P" training/check_visual_subgoals.py
"$P" training/evaluate_visual_subgoals.py
```

实验输出目录（`output/placement_policies/20261215_multistage_v4_visual`）中 protocol.json 记录划分、参考映射和父权重校验值，carry_event_protocol.json 记录独立对照，handoffs.json 记录按轨迹的切换和扰动结果。使用 [load_v4](../training/evaluate_visual_subgoals.py) 加载三份 ACT 时，应采用 results.json 的 carry_variant。切换权重通过 [load_head](../training/visual_transition_v4.py) 加载。
