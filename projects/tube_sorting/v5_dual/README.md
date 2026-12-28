# V5 竖直夹爪双策略

## 现场跑一单

在师妹电脑的本机交互终端运行。示例孔位为 A 架 F5 到 B 架 E4，先核实源孔有管、目标孔为空，并确认上一单已结束、机械臂处于原工位允许的空爪起始位置。关闭占用相机或试管臂的原程序，保留原有现场联锁。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
../../scripts/python.sh V4 -B -m v5_dual run AF5 BE4
```

核对终端显示的孔位、手腕转角、机械臂和工位条件后输入 `RUN V5 AF5 BE4`。程序随后会打开设备，调整空爪并回观察位 3，重新识别两架。换孔时同步替换命令和确认文字。只接受 A 到 B，行 B、C、D、E、F、G、H、J，列 2–9。转腕按 `grid.csv` 分别选取。

- 抓取模型根据腕部和侧面 RGB 输出相对 XYZ。P1 完成末端复核后闭爪，提离 36.6 mm，检查夹持反馈和 D415 图像，再带管回观察位 3。
- D415 无法自动确认时沿用原工位人工复核。仅在现场确实看到持管时，按提示在 30 秒内输入 `HELD AF5`。其他输入或超时中止。正常识别不需要这一步。
- 回到观察位后将控制交给放置模型一次。放置模型使用自己的双 RGB 和 GRU 做 XYZ 纠偏。对准后由原工位执行浅插，在法兰 Z 243 mm 松爪，从实测松爪位上撤 17 mm，闭爪竖直按至法兰 Z 236 mm，再上撤并空爪复位。
- 最后空爪回观察位重新拍照，报告源孔、目标孔和其他库存变化。请现场确认是否落座，库存无法证明按压接触、槽底支撑或插入深度。

启动前可以取消确认。运行中 Ctrl+C 或原工位 `ppo/STOP` 触发软件中止。动作中出现错误时沿用原程序请求保持，可能仍然持管，不会自动续跑、松爪或回位。按现场规程接管，检查记录和实际姿态后再决定是否开新单。

## 离线复查

以下入口只读已有模型和数据，不开启相机或机械臂。无参数的 `python -m v5_dual` 等同于 `check`。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
../../scripts/python.sh V4 -B -m v5_dual check
../../scripts/python.sh V4 -B -m v5_dual check AF5 BE4 \
    --survey output/ppo/20261225_222654_791625_inventory \
    --record output/ppo/20261225_222720_917379_AG4_BD4_single
../../scripts/python.sh V4 -B -m pytest -q -p no:cacheprovider v5_dual/tests
```

`--survey` 从存档照片重算库存、目标几何及无纠偏时的标称路径。它仅检查运动学和程序中已有的工作空间等条件。真实闭环轨迹会随模型输出和设备反馈改变。`--record` 复算旧程序保存的实拍近景，按旧单实际孔位单独标记。示例中的实拍近景来自 AG4 到 BD4，与本次标称路径分开记录。

## 版本和适配

- 默认 `--seed 419`。另有独立成对的 213、731。每单只用同一个 seed 的 `models/a2/<seed>_0.npz` 抓取和 `<seed>_1.npz` 放置。没有启用 PPO、旧 Grid02 动作网络或多模型投票。原工位版本核对仍会读取旧权重的文件哈希。
- 仿真冻结版本为 A2 / P1 / R2 / T0。运行时复用原视觉前端、NumPy 网络、动作范围和确认逻辑。工位 NumPy 与训练机对同分模板的默认排序不同，`template_order.py` 复现训练时顺序。六个权重、标定、样本及对应哈希见 `reference.json`。
- 相机输入沿用腕部 RGB 640×480 的原裁剪和侧面 RGB 160×120。模型不读关节、孔位或接触真值，关节和夹持反馈用于状态机、工位定位和底层闭环。决策时保存三轴原始输出，实际下发的目标单独记录。
- 抓取高度把仿真原有的 ±0.32 mm 确认区间下沿对齐到工位标定的 220 mm。抓取三个名义取景高度为 244.32、231.32、220.32 mm。放置以工位转运、对准高度为基准。该坐标换算不改变模型输出。末段采用现场行程，实际松爪深度取决于夹持高度、管长和槽位。仿真 20 mm 浅插和触底力真值没有直接移植。
- R2 保留 60 个松爪宽度点和原曲线，采用现场实测持管宽度、12 mm 松爪终点和工位反馈。反馈耗时可能拉长松爪时间。按压使用工位已有竖直行程。
- 已知差异来自取景高度、腕部角度与库存分布。仿真 B 架 99/100 有管，两个旧单观测均为 17/100。旧程序 AG4 到 BD4 的 9 组放置近景里，原视觉前端的三个腕部模板质量分均为 0。此结果仅作诊断，没有为模型另设阈值，也不能换算为实机成功率。

## 结果文件

- 离线结果写入 `experiments/tests/*_v5_dual_*_check/`。关注 `complete.json`、`rgb.json`、`nominal.json`。
- 现场记录写入 `output/ppo/v5_dual/<本单目录>/`。先看 `result.json` 和 `console.log`，再看 `live.jsonl`、各次双 RGB 的 PNG、`shaft.json` 和 `io.json`。夹持和动作证据在 `pick_evidence/` 与 `placement/`，回观察位复查结果在 `after/inventory.json`。
- `inventory_match` 仅表示选定源孔已空且目标孔有管。其他孔变化另列，`seating_verified` 始终保留为 false。出现中止时先查 `failure_hold.json`、`placement/motion_failure.json` 和对应阶段的最后反馈。
