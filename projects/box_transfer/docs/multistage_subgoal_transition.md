# 多阶段任务学习 V3 实验 · 用子目标完成信号切换三个 ACT

[整盒搬运首页](../README.md) · 本页命令默认从 `projects/box_transfer/` 执行。实验权重、数据和报告的路径相对于该目录，需在保存了对应批次的工作站上查看。

2026-12-15。离线实验，未改变 V2 真机入口。学习交接能让接管时的末端位置更接近训练起点。现有数据没有显示动作精度改善，也不能证明盒子到达目标。

## 方法

[Jain 等，CoRL 2025](https://proceedings.mlr.press/v305/jain25b.html) 的 [论文第 4.1 节](https://openreview.net/pdf?id=fBRqCMqVyS#page=4) 让 ST-GPT 根据当前子目标和因果历史共同预测动作与二元转移信号，使用动作损失与二元交叉熵。[第 4.2 节](https://openreview.net/pdf?id=fBRqCMqVyS#page=5) 的 SGPT 让当前状态通过交叉注意力读取有序子目标，再产生动作。它没有直接混合三个 ACT 的命令。

本实验借用 ST-GPT 的显式完成信号。为单独比较切换，冻结 V2 的 carry、reposition、push_progress 三份权重，沿用已知顺序和示教边界，独立训练 19,009 参数的两层因果 Transformer。没有联合训练动作或自动发现子目标。

- ACT-1 搬运、松爪、张开退出。当前子目标是完成张爪退出，正样本边界取 ACT-2 首条收爪指令对应观测。松爪依旧由 V2 的 ACT-1 请求与原有几何检查决定。
- ACT-2 收爪、调整位姿和推盒开度、接近。当前子目标是准备推盒，正样本边界取示教 push 起点。
- ACT-3 推送并撤手。结束沿用 V2 的实测回撤和停稳条件，未增加第三个学习信号。撤手完成和放置成功应分别计分。

[切换模块](../training/subgoal_transition.py)读取当前子目标编号、末端 XYZ、夹爪开度以及三拍差分。X 以训练集拟合的参考松爪位置为原点。历史取当前至过去 39 拍每隔 3 拍的 14 次观测，头部重复首帧，差分最远读取过去 42 拍。无绝对拍号、未来观测、示教事件或剩余时间输入。未直接输入盒子图像和实测盒心。每拍只使用当前阶段的分数，达到 0.5 时前进一段。重采样训练下的分数没有概率校准。观测历史保留，旧 ACT 动作块在新 ACT 查询前清空。

## 结果

沿用 V2 的 45 条训练、5 条验证，种子 42，每组 1,500 步，批量 128。A 只标注下一段第一拍。B 在看到 A 的变速失败后追加训练对照，使用 6 种速度、暂停、提前接管负样本和交接前 8 拍至交接当拍的正样本区间。B 同时改变了多项因素，无法单独归因。两组均用相同验证集，未做独立盲测。

| 离线指标 | V2 规则 | A 单拍 | B 增强 |
|---|---:|---:|---:|
| 原速交接平均提前拍数，ACT-2 / ACT-3 | 22.4 / 31.0 | 2.0 / 1.6 | 15.4 / 18.8 |
| 交接位置距训练起点的平均距离，mm | 1.440 / 0.961 | 0.000 / 0.060 | 0.494 / 0.445 |
| 原速走完状态序列 | 5/5 | 5/5 | 5/5 |
| 0.8 倍速 / 1.2 倍速 / 两处暂停各 60 拍 | 5/5，5/5，5/5 | 0/5，0/5，0/5 | 5/5，5/5，5/5 |
| 原速路由后 XYZ 目标单轴 MAE，mm | 0.816 | 0.833 | 0.818 |
| 推盒前 16 拍含平滑 XYZ 单轴 MAE，mm | 0.362 | 0.402 | 0.376 |

变速和停顿只改变反馈序列，未重演动力学。20 个条件来自同 5 条示教。动作比较只在原速进行，复用 V2 的 score_trial，按段重建时间集成，XYZ 总体指标在交接平滑前统计，未计执行器误差。所有后续反馈都来自示教，实际模型执行后可能进入其他状态。

两轮中止真机记录均未误切到 ACT-2。另对 5 条示教分别替换一个观测量进行敏感性检查。B 在模拟一直持盒、调姿时始终张爪两组各 5 条中均未触发对应交接。A 在始终张爪时 5 条均误切到推盒。给全段 X 反馈加 35 mm，A 和 B 均在 5 条中全部交接。这种输入修改未模拟真实物体运动。切换模块没有验证盒子横向对齐，也无法纠正 ACT-1 的搬运误差。下一组实验应把真实盒心相对目标的偏差单独用于评估，采集错放、未退出和未接触样本，同时单独检验 ACT-1 的定位能力。

A 切换记录（`output/placement_policies/20261215_multistage_v3_transition/handoffs.json`） · B 切换记录（`output/placement_policies/20261215_multistage_v3_transition_aug/handoffs.json`） · B 输入扰动（`output/placement_policies/20261215_multistage_v3_transition_aug/counterfactual.json`） · B 动作回放（`output/placement_policies/20261215_multistage_v3_transition_aug/act_replay.json`） · B 权重（`output/placement_policies/20261215_multistage_v3_transition_aug/transition.pt`）

## 复现

在项目根目录使用训练环境。训练脚本仅创建新输出目录。已有结果可直接用评估脚本复查。

```bash
export PYTHONPATH="$PWD/src:$PWD/..:$PWD/../../pyAgxArm:$PWD/scripts:$PWD/training:$HOME/.cache/box_transfer/act:$HOME/.cache/box_transfer/act/detr"
TRAIN="$HOME/miniforge3/envs/umi_blackwell/bin/python"
run=$(mktemp -d)
"$TRAIN" training/train_subgoal_transition.py --out "$run/A"
"$TRAIN" training/train_subgoal_transition.py --augment --out "$run/B"
for variant in "$run/A" "$run/B"; do
    "$TRAIN" training/evaluate_subgoal_transition.py --actions --out "$variant"
    "$TRAIN" training/check_subgoal_transition.py --out "$variant"
done
"$TRAIN" -m pytest -q test/test_subgoal_transition.py test/test_multistage.py
../../.venv/bin/python -m pytest -q test/test_multistage_live.py
../../.venv/bin/python output/placement_policies/20261215_multistage_v3_transition_aug/replay.py
```

最后一条使用已保存的 B 权重和第 1 条示教的双相机、关节反馈，逐拍运行切换头、V2 控制程序、CUDA 动作推理、逆解和限位检查。未连接 CAN。离线推理使用宽松的计算截止时间，未测采集和总线时延。

逐拍控制回放（`output/placement_policies/20261215_multistage_v3_transition_aug/replay.json`）共 1,337 拍。第 658、1,033 拍切换后，动作块队列分别只保留来源 658、1,033，第 1,336 拍结束时为空。未预热切换模块的一次回放单拍最高 76.35 ms，超过 30 Hz 周期。用起始观测预热两种子目标后重复回放，单拍中位数 10.54 ms、P95 为 12.43 ms、最高 17.42 ms。这两次测量不构成实时保证。
