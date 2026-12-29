# A 臂单管证据

以下路径相对 `projects/tube_sorting/`。先核对本次入口、版本与 `AGENTS.md`，再读取对应分支。

## Grid02

- `output/ppo/<时间>_…/` 按观测、库存、抓取和抓放分单。历史目录在 `ppo/runs/`。查 `config_snapshot.json`、`operator.json` 的模式、孔对、授权和 `inventory_run`，再查 `complete.json`、`result.json`、`failure.txt`、`io.json`、`failure_hold.json`。仅模型检查、轨迹检查或模拟记录不能证明发生了实机动作。看 `mock.json`、`hardware_opened` 与实际设备证据。
- 对已确认的 Grid02 流式记录，用 `python3 -B ppo/review.py "$RUN"` 只读汇总，使用绝对路径。查看 `truncated_at_line`，回到 `live.jsonl` 的实际行号。缺少完整报告时，工具返回的默认布尔值不能替代原始证据。
- 根据这版 `ppo/review.py`、`ppo/deploy.py`、`ppo/live.py` 核对 `policy`、`command`、`event`、`source_check`、`dest_check`。先核实相机帧、孔号、时间和参考标定，再比较期望与实测。模型推理正常不能排除视觉输入错误。检查历史依赖时区分当前在线路径和仅用于历史回放的输入。

## V5、V10 与独立候选包

- 从 `output/ppo/<部署包>/` 找到对应 `v5_dual`、`v10_dual` 或 `v10_dual_pN`。GUI 会话根目录的 `result.json`、`failure.txt`、`console.log`、`versions.json` 和带时间的动作子单可能各存一部分。按 `operator.json` 找到对应 `obs_*`。子单名即使以 `_pick` 结尾，也要检查后续是否已进入转运或放置。不要套用其他版本的状态机。
- 对照本包的 `README.md`、`gui/sequence.py`、`alignment.py` 和写入该事件的代码。按 `live.jsonl` 的文件顺序定位 `kind`、`name`、`k`、`t`。指令行的 `pose`、`measured_pose`、`q`、`measured_q` 和反馈时戳需核对采样时点。不同段可重复使用拍号。
- **示例**　看到 `close_not_confirmed`，先查 `pick_still_result.reason`、复拍图、`io.json` 中的 `jaw_requests` 和 `grip_attempted`。若复核拒绝且无闭爪请求，结论止于“闭爪前的视觉确认未通过”。还需原图与匹配结果才能解释拒绝原因，不能从报错名断定夹爪损坏。
- 高位对准后低位失败时，逐项对照该版本实际产生的 `place_reference`、`place_descent`、`place_recheck`、`stationary_stop` 与腕部、侧面图。分清目标、下降后停稳实测值和复核结果。授权、`press_requested`、`press_executed`、`release_verified` 和 `seating_verified` 各自单列。保持请求 `requested` 无法证明已稳定保持。

## 视觉伺服、中央码与 RGB

- `output/visual_servo/<单次运行>/` 或旧 `output/runs/episodes/`。先看 `episode.json`、`attempts.jsonl`，再进目标 `attempts/attempt_NNN/`。区分每次尝试的 `run_report.json`、`evidence_index.json`、`tracking.jsonl`、`servo_report.json`、`destination/` 与 `vision/`。不能拿后一次的成功图补前一次的失败。连续纠偏还要拆开 `round_*/`。详见 `docs/gui_episodes.md`。
- 中央码完整流程按 `hover/`、`upright/`、`insert/` 检查 `precheck.json`、`run_report.json`、`pick_evidence/feedback.jsonl`。先确认是否到达插管阶段，区分计划、实际执行、松爪反馈和按压。旧的阶段记录可能位于不同目录，按显式引用串联。
- RGB 工位可能使用 `output/visual_servo/rgb_servo/<时间>_<动作>/`。从 `request.json` 对照 `action`、孔对和关联观测，读取 `result.json` 的 `event/phase/error` 与各阶段报告。此格式可能没有 `status`。对比转运前后持管图时标出相机视角和是否停稳，图像不一致不能单独证明滑管。
- 传统完整循环的 `summary.json`、`events.jsonl`、`telemetry.csv` 和 `assets/` 使用独立格式。用 `execution_status`、`primary_failure`、`physical_outcome` 分别判断。
