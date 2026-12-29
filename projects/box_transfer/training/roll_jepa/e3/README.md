# E3 · 运动历史与动作转折

[实验总表](../README.md) · [训练前设计](design.json) · [本机结果](../../../experiments/roll_jepa/e3_history_20261228/README.md) · [D455 演示](../../../experiments/roll_jepa/e3_history_20261228/goal_box/viewer.html)

我们检验一个假设。连续推送时，过去的运动方向能帮助预测下一步，但在需要停止、退回或重新伸爪时，模型可能过度依赖这段历史。能否在不增加推理成本的情况下改善这些转折？

## 实验设计

各组均从相同随机种子初始化，沿用 [E2](../e2/README.md) 的阶段事件权重、图像、目标框及动作表示。以 E2 已归档的同种子模型为比较对象。所有策略均以 30 Hz 生成 16 步动作块，训练时成对抽取 t 和 t+16。每批 112 个常规锚点和 16 个夹爪附近锚点。AdamW 峰值学习率 0.0007，权重衰减 0.01，固定 4000 次更新，只评最后一步。相同策略预算之外，C 和错位对照共用额外的训练期转折估计器。

| 组别 | 对运动历史的处理 | 推理时 |
|---|---|---|
| E2 | 保留 4 和 16 拍差分 | 原接口 |
| E3-A | 只保留 4 拍差分，标准化后的 16 拍差分和对应输入权重列归零 | 接口仍接收完整历史，长差分对输出无贡献 |
| E3-B | 每个查询以 0.30 概率把标准化后的两段差分一起置零，单独使用随机数流 | 不遮蔽 |
| E3-C | 前 2000 步按运动转折分数缩放历史列的梯度贡献 | 无额外网络 |
| C-random | 同 C，每条分数序列独立循环平移轨迹长度的 25%–75%，平移量随种子变化 | 仅做 45 条对照 |

### E3-C 改写了 GAP 的哪些部分

参考 [GAP 原文第 4 节、式 4 和式 5](https://arxiv.org/html/2602.12032v1#S4) 及[项目页](https://gewu-lab.github.io/GAP/)。这是面向现有轻量策略的适配，效果只对应本实现。

1. [phase.py](phase.py) 使用实测关节正解的平移增量、空间旋转向量和夹爪开度增量。高斯平滑 σ=2 拍，按 5 拍求和，旋转增量近似相加。动态规划最小化运动方向与夹爪代价，α=1、β=0.002，每段至少 30 拍。放盒取 11 段，取盒取 13 段。
2. 每个任务、每套训练划分各自按整条轨迹做 3 折交叉拟合。单层双向 LSTM 每向 32 维，Adam 学习率 0.003，批量 8，训练 16 轮。加权 BCE 忽略填充，降低相邻两格负例的权重至 0.25，再平衡正负总权重。每条轨迹的分数由未训练过该条的网络生成。将 sigmoid 分数线性插值至 30 Hz，记为 ρ。ρ 未经概率校准。训练期允许读取示范后续运动生成监督，策略推理只看当时可用的观测。
3. [train.py](train.py) 不改变前向激活。前 2000 步在反向传播时把每条样本对状态首层历史列 `W[:,12:32]` 的梯度乘 `0.3 × (1−ρ)`，之后恢复普通训练。当前关节与开度、TCP、目标 UV、偏置及后续共享层没有直接缩放。梯度裁剪和 AdamW 仍生效，实际更新幅度与梯度缩放不成固定比例。错位对照保留每条轨迹的分数分布，采样后分布可有差别。

## 核验口径

- 按原划分每任务训练 45 条，留出放盒 01、18、27、35、45，取盒 06、11、27、30、36。种子 42、43、44。每条先求三种子均值，再对五条配对差做全部 5⁵ 次有放回重采样。区间仅描述当前样本，未作多重检验校正。重复使用的验证集不能充当独立盲测集。
- [evaluate.py](evaluate.py) 校验 E2 原始预测字节和各组协议。放盒主指标为专家推送末拍前后 [−15,+15) 的集成指令 Y MAE。取盒为伸爪起始绝对时差，同时报告漏检。定义见[逐项报告](../../../experiments/roll_jepa/e3_history_20261228/eval/README.md)。
- [live.py](live.py) 只读两条历史实录，使用各组 50 条重训的种子 42 模型，无设备访问。固定原始反馈，无法模拟新动作造成的下一帧变化。失败片段没有可信的新专家目标，单独用相对当前 TCP 的指令诊断，不混入主指标。
- [probes.py](probes.py) 做输入扰动。[goal_box.py](goal_box.py) 和 [box_view.py](box_view.py) 独立估计并展示取盒期望框。两项均不参与选模。

## 从项目根目录复现

需要本机 ACT 导出、原始示范和实录、E0 缓存与视觉权重、E2 归档以及训练环境。训练和 CUDA 核验需 GPU。源码快照不包含数据和这些外部依赖。每次使用新目录，已封存结果仅做只读校验。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/training:$PWD/src:$PWD/..:$PWD/../../pyAgxArm"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
PY=/home/danny/miniforge3/envs/umi_blackwell/bin/python
RUN=$(mktemp -d experiments/roll_jepa/e3_repeat.XXXXXX)
mkdir "$RUN/logs"
cp training/roll_jepa/e3/design.json "$RUN/"
"$PY" -m roll_jepa.e3.phase "$RUN" > "$RUN/logs/phase.log" 2>&1
for label in E3-A E3-B E3-C C-random
do
    "$PY" -m roll_jepa.e3.train "$RUN" "$label" > "$RUN/logs/train_$label.log" 2>&1
done
for step in evaluate live probes goal_box box_view figure
do
    "$PY" -m "roll_jepa.e3.$step" "$RUN" > "$RUN/logs/$step.log" 2>&1
done
for label in E3-A E3-B E3-C
do
    for device in cpu cuda
    do
        "$PY" -m roll_jepa.verify "$RUN/models/$label" --device "$device" \
            --cache-root output/roll_jepa/20261227_white_table/cache
    done
done
"$PY" -m pytest -q -p no:cacheprovider test/test_roll_jepa{,_metrics,_keyframes,_e1_eval,_e1_live,_e2_*,_e3_*}.py
../../.venv/bin/python -m pytest -rs -p no:cacheprovider test -q
"$PY" -m roll_jepa.e3.archive "$RUN"
(cd "$RUN" && sha256sum --check --quiet SHA256SUMS && unzip -tq source.zip)
```

[archive.py](archive.py) 复核 E2 文件、数据划分、转折分数、训练预算、E3-A 的零列、C 组首轮前向、模型和推理核验。`models/<组别>/<任务>/roll_<种子>/` 保存留出实验，`full50_42/` 保存独立的全量重训。`policy.pt` 与对应的 `protocol.json`、`train.jsonl`、`complete.json` 成套保留。`source.zip` 保存本地方法和测试源码，`provenance.json` 记录核验信息。
