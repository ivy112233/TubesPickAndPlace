# V10.2 P11 微调后的原位复核

独立模块 `v10_dual_p11/`，与 P10 并存。12 月 28 日 00:00:41 的 AF4 → BF3 单据记录了三次低位判断。第二次通过后按原流程微调，第三次复检未通过，P10 未发出抓取闭爪指令。P11 用原图回放仅能判定应在最终位置重新取景。旧单缺两组新图，无法判断能否通过复核或夹住试管。

## 现场操作人员复测

先关闭旧窗口。若上次停在架内、夹持状态不清或尚未回到工位允许的空爪起点，先按现场规程接管和恢复，禁止从低位直接重启。核实双架开盖、工位净空和急停可用。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
../../scripts/python.sh V4 -B -m v10_dual_p11.gui --station
```

1. 核对标题含 P11。点「前往观察位 3」。对照实物检查库存、邻管和孔位。仅在 AF4 仍有管、BF3 为空时选 AF4 → BF3 并点「检查路径」。如果实物变化，先重新取景。
2. 点「抓取并持管回程」才启动抓取。原来能直接确认的路径保留。若触发原位复拍，只有两组新图、左右指都匹配同一历史持管样本且其余判定通过，才进入原工位闭爪流程。复拍未通过就停。视觉复核通过不能证明已经夹住。
3. 出现提离复核时，看清目标管确实提起才确认。核实回到观察位后仍持管。有意外接触、邻管被带动、库存不符或异常停机时按现场规程接管，勿在低位或带管时重启。
4. 确认持管、目标空孔和路径后才点「确认持管，前往放置对准」。看清管尖已对准且停在对准完成页后，才点「确认浅插、松爪和原位按压」。检查只有指定孔位占用改变且试管稳定落座。

## 变更范围

- 保留原本直接通过的路径和末段微调命令。仅当抓取 K2 微调后复检失败，且按实际高度投影的水平差、原法兰高度和原模型 Z 同时符合原确认条件，才在此处复拍。日志 `v10_rgb.correction_review` 记录固定参考和高度校正值。`pick_still_start.after_correction=true` 和 `parent` 对应最后一次复检。
- 复拍时不移动，使用同一个停稳参考和复检前的 GRU 状态。保留两路图片去重、两帧四侧同一个历史持管样本要求，以及 P10 的双指边缘定位。不使用微调前的通过结果代替复拍。任何一项未通过即停止，不再追加动作或换样本重试。
- 保留原六个模型、GRU、首停选择、运动指令、控制开度、工位闭爪与提离流程、放置及原位按压。原位复拍双侧图像差折算均须 ≤ 0.154 mm，模型 Z 绝对值 ≤ 0.30 mm，法兰 220.320 ± 0.320 mm。保留停稳、工位位置、力、夹持、提离、净空和目标轴线等原检查。10 mm 与约 5 mm 是控制开度，不能推算真实指距。
- 复拍结果显示六位小数用于排查边界，显示精度不代表机械测量精度。复算存档侧图哈希时先使用与现场相同的侧图尺寸。模型输入未变。
- 真机单据在 `output/ppo/v10_dual_p11/<会话>/<订单>_pick/`。查看 `live.jsonl` 的 pick_still_start、pick_still_frame、pick_still_result。双指数据位于 pick_capture.stationary_edges_px、stationary_offsets_px 与 registered_mm。再核对 `io.json` 的 jaw_requests、grip_attempted、lift_confirmed、loaded_obs3、release_attempted 和 `result.json`。

## 离线复核

以下命令只处理文件。原单结果与新程序的存档判断分别显示。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
../../scripts/python.sh V4 -B -m v10_dual_p11 check
../../scripts/python.sh V4 -B -m v10_dual_p11 replay --record output/ppo/v10_dual_p10/20261227_235812_455536_v10_gui/20261228_000041_476045_AF4_BF3_pick
(cd v10_dual_p11 && sha256sum --quiet -c SHA256SUMS && cd gui && sha256sum --quiet -c SHA256SUMS)
```
