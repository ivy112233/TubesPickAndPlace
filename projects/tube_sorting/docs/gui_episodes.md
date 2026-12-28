# 视觉伺服双观察位界面、Episode、库存与重试

[操作指南](../START_HERE.md) · 本页命令从 `projects/tube_sorting/` 执行。标定数据、实验报告和部分诊断工具仅在本机保存，路径相对于该目录。

本页只介绍视觉伺服。先用 `./scripts/run_visual_servo.sh` 打开模拟界面。下方带 `--physical` 的示例选择实机后端，开始任务前请核对设备和工位。Grid02 的运行条件见[两套方法操作指南](../START_HERE.md)。

```bash
./scripts/run_visual_servo.sh --physical
```

默认跟踪方法为 `lk`：21窗口、maxLevel=3、每帧运动预测、相似变换、每5帧尝试异步管口检测。
检测忙时跳过本次请求；合格检测在源帧重建角点，再追赶原始帧到当前帧后交接。
运行设置可选择 `lk` / `tapir`，任务期间锁定；启动参数为 `--tracking-method lk|tapir`。
LK不加载TAPIR；选择TAPIR才触发原有GPU预热，并保留原回退重建。
例如使用原有320输入TAPIR：

```bash
./scripts/run_visual_servo.sh --physical --tracking-method tapir --tapir-input-size 320
```

LK从观察位2新图初始化，原始帧连续记录到粗位置交接，随后停止跟踪，改用新采集的静止实测管口进行30/13mm两阶段XY伺服。
LK有效点少于4、帧号跳变、结果超过250ms或记录失败时停止保持，不自动切换算法。
完整GUI在伺服成功后会继续下降抓取、扫码、放置及按压；仅验证对准使用独立测试脚本。

扫码速度独立配置在 `config/observation2_cycle.yaml` 的 `barcode_scan`：前往扫码位30%，
J6旋转30%；现有限位内连续往返两次，扫码成功即请求保持并等待停稳，端点保留到位验证。
范围已在18:41负向故障后收窄到±2.7rad，跨度约309.4°，不保证360°覆盖。调整GUI运输速度不会覆盖这两个值。
编号栏旁的“扫码入库记录”显示当前后端最近200条编号、UTC扫码时间、源槽、目标槽与状态；
双击一行打开运行证据目录，内含 `barcode_scan/barcode.json`、`scan_plan.json` 和本次 `run_report.json`。
正式数据库为 `data/gui/physical_barcodes.sqlite3`；模拟记录单独存储。
测试阶段已关闭跨运行的重复编号检查，可反复使用同一试管；每次运行各留一条记录。
配置为 `barcode_scan.reject_duplicate_barcodes: false`，以后设为true可恢复检查。

GUI采用V1.6的深蓝标题、浅灰背景、白色面板、蓝色主操作和红色停止按钮；左右选择盒1与盒2，
下方为速度设置、运行阶段、原始图与检测图、日志。悬停槽位可查看状态。Esc停止；鼠标点击开始，Enter用于扫码提交。
同一行的“抓放 / 抬升 / 按压 MoveL %”默认10%，可输入或通过箭头调整1～100的整数百分比。
它统一设置抓取下降和抬升、放置插入和抬升、松爪后抬升、按压和退出的MoveL速度；
其余三个速度项仍独立控制运输、抓取XY伺服及放置XY伺服。开始后速度控件锁定，下一次任务使用新设置。
该值随速度偏好保存并在重开GUI时恢复；Episode的 `speeds` 顺序为运输、抓取伺服、放置伺服、MoveL。
盒子占用区已加高，槽位按面板宽高铺满，两盒等宽排列；圆形占用标记保持圆形，点击范围随布局更新。
相机左右等宽铺满，画面按宽度等比缩放；向上拖小预览区时可能裁去画面上下边缘，原始图和检测坐标不变。
窗口默认高度1390px（按屏幕可用高度缩小），上部默认680px、相机区约440px，可拖动分隔条调整。
日志右侧“一键复制”复制当前显示的全部日志（包含滚动区域中的文本）；“清除显示”只清空GUI文本，
不会删除Episode中的 `console.log`、图片或报告，运行中的新日志仍会继续显示。
“历史与失败经验”可查看最近200条尝试，双击打开Episode目录。
界面截图由 `scripts/diagnostics/render_cycle_gui.py --output <图片绝对路径>` 离线生成，不连接GPU/相机/CAN。

## 独立Episode

每次点击开始产生一个Episode，重试属于同一个Episode，不覆盖前一次尝试：

```text
output/visual_servo/<时间>_A<源槽>_B<目标槽>/
  episode.json                 # 整轮状态及各次尝试
  config_snapshot.json         # 配置快照
  events.jsonl                 # 开始、各次尝试和结束
  result.json                  # 结果摘要
  attempts.jsonl               # 追加的尝试记录
  console.log                  # 本轮控制台日志
  run_report.json              # 最终结果
  attempts/
    attempt_001/
      run_report.json
      destination/             # 放置定位、伺服图片和已对准位置
      vision/                  # 所选算法、管口检测、失败原图和叠加图
      lk_capture/              # LK连续原图、逐帧索引与检测/纠偏/失败事件
      lk_protocol.json         # LK算法参数、代码哈希和相机配置
      lk_summary.json          # LK事件计数及记录完整性
      tracking_reseed/          # TAPIR每次回退及重新检测
      placement_press/         # 原放置XY/姿态的固定按压计划、反馈和结果
      placement_recording/     # preparation与insertion：六轴反馈、目标误差、下降量、腕部原图
      evidence_index.json      # 本次所有证据文件索引
    attempt_002/               # 如发生重试
```

观察位占用刷新也会生成 `output/visual_servo/episodes_observation/<时间>/`，保持同样的Episode与attempt结构。
模拟分别写入 `experiments/tests/episode_demo/`、`experiments/tests/episodes_observation/`，不能表示真实物理成功。
旧 `output/runs/observation2_cycle/` 记录不移动、不覆盖。显式指定的输出路径仍优先。
放置记录字段、时间对齐和后续训练建议见 放置训练数据说明（`docs/placement_training.md`）。

## 重试和经验

GUI勾选“识别失败后自动重试”，设置额外0～3次，默认不启用自动重试。
只允许抓取前的识别失败；必须成功保持当前位置，并通过额外的实际反馈时效、静止、关节限位、
关节正运动学与末端反馈一致性检查。每次重新从观察位1开始定位，不沿用失败时的槽位像素。
已开始夹取、已松爪、运动/硬件故障、设备清理失败或操作员停止均禁止自动整轮重试。
停止请求也会取消重试间隔，不自动松爪或放回物体。

经验索引：`data/gui/physical_experience.json` 和 `simulation_experience.json`。
保存episode、错误分类、失败阶段、图片索引和重试条件；只用于回看，不会自动改变门限、PD或示教数据。

## 库存与偏好

`data/gui/physical_state.json` / `simulation_state.json` 分开保存。
包含两盒槽位占用（true有管、false空槽、null未知）、更新时间、证据目录和上次槽位/速度选择。
重开后恢复缓存，并明确提示重新观察可核对实物。未观察过的槽位保持未知，不假设盒1满或盒2空。
开始抓取后结果不确定时，涉及的源/目标槽位标为未知；最终观察结果覆盖已复核槽位。
该库存是视觉占用，不是扫码枪识别出的试管ID，也不证明完全落座。

点击“开始抓放”左侧的蓝色“更新占用”，先闭合空夹爪，再到观察位1按新图更新两盒占用并原子保存；不依赖TAPIR就绪。
有损坏的缓存文件时不在加载阶段覆盖原件，显示错误，避免把损坏内容当作空槽。

## 放置后按压

默认勾选“放置后按压一次（默认）”。松爪后先抬升30mm，再闭爪，沿用实际放置的XY和姿态，
下降到法兰Z=0.190m按压一次，随后抬升并回观察位1复核占用。取消勾选可跳过按压。
不使用D415判高，不要求侧面标定文件；仅对准模式不执行按压。
参数及记录见 [按压流程说明](side_press_setup.md)。占用复核不能证明完全落座。
