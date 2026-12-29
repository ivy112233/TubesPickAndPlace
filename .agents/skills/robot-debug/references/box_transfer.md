# B 臂整盒证据

以下路径相对 `projects/box_transfer/`。先读对应的 `docs/placement_validation.md` 或 `docs/pick_validation.md`。以任务入口和运行快照为准。

| 入口 | 记录 | 重点 |
| --- | --- | --- |
| 放盒到白桌 | `output/place_on_table/`，旧 `output/placement_validation/` | 基座取盒、P5 交接、目标框、策略、推送与撤离。批次先查 `batch.json`，按策略和轮次进入子目录 |
| 从白桌取盒 | `output/pick_from_table/`，旧 `output/pick_validation/` | 起点、锁框、授权、伸爪、夹持、提离、P5 与保持 |
| 示范与训练 | `datasets/`、`experiments/roll_jepa/`、历史 `output/*_policies/` | 示范、离线模型评估和真机验证分别取证。采集轮次不能当成完整流程验收 |

## 读一轮

1. 对照 `config_snapshot.json`、`result.json` 和 `events.jsonl` 的任务、策略、权重摘要、阶段和停止原因。用 `goal_d455.png` 核查锁定目标及其来源。若启动失败，查看 `console.log` 和当时的绑定错误，勿重新连接 CAN 或相机。
2. 看 `outcome`、`error` 和 `hold.sent/confirmed/error`。例如 `operator_stop` 与 `hold.confirmed=true` 可同时成立，说明操作中止后保持已确认。放盒 `withdrawal_complete`、取盒 `p5_reached` 只描述各自流程终点。另查图像、反馈或人工记录来判断盒子位置。
3. 取盒从 `events` 的 `opened/grasp/held/lifted` 等拍号入手，放盒检查 `post_push_finish.events` 的 `release/close/push/advance/withdraw/finish`。各策略字段可能不同。对照 `scripts/validate_pick.py`、`scripts/validate_placement.py` 和 `src/tube_box_transfer/policy/` 下的 `live.py`、`pick.py`、`placement_finish.py`。
4. 在仓库根目录运行 `python3 -B .agents/skills/robot-debug/scripts/inspect_run.py "$RUN" --tick 1820` 查看指定拍附近的原始列。把示例拍号换为本单的值。按 `tick` 关联 `actions.csv` 与 `timing.csv`，不要按行号硬对齐。终止拍可能只有计时记录；缺一行不能直接推断是否已下发。
5. 分开比较 `actual_*`、`pred_*`、`sent_*`，注意实际反馈通常在当前拍下发前采样。核对 `latest_query_tick`、`plan_step`、时间集成、IK 与限幅。关节为 rad、动作表夹爪列为 m，报告可能为 mm。超时时从 `start_late_ms`、`budget_ms`、`inference_wait_ms`、`margin_ms` 等列找最早超预算环节。
6. 若需逐帧追查，核对 `act_trace.sqlite3` 的版本、表结构、拍号及保存帧，与 `cameras.mp4` 交叉验证。只分析已结束的记录。存在 WAL 时保留同批数据库和边车文件，在临时一致副本上只读查询，不能丢掉 WAL 或对运行中的原库执行恢复、写入或检查点操作。

`scripts/replay_roll_jepa.py` 使用示范索引的 trial 和缓存，不直接读取某一次真机验证目录。显式区分 ACT、DP、Roll-JEPA 的具体版本和放盒、取盒权重。没有同源输入时，示范回放至多验证路径或提供对照，不能声称复现本单。
