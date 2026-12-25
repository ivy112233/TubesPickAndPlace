# 抓取/放置共用GUI的对准视差示教

统一入口仍为 `scripts/calibration/teach_placement_parallax.py`，增加 `--mode placement|grasp`；不传参数默认placement，原放置动作顺序保持。所有高度是基座系法兰Z，SDK TCP偏移为零；物理TCP补偿仍为113mm。

## 抓取示教

以下命令会实际使能并移动 Piper X/v189（can0）。关闭其他控制/相机程序，确认腕部D435序列号801212071416、工作区和急停。

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V4
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/calibration/teach_placement_parallax.py K10 \
  --mode grasp --step-mm 0.5
```

K10必须是盒1实际有管的槽。抓取模式顺序：

1. 读取 `data/grasp_observation_2.json`，直接MoveJ到保存的六关节角，回抓取观察位2；不先竖直抬升。
2. 重新采静止图像，检测左ID4四角PnP，使用本次实际法兰、手眼与盒1槽位几何计算目标管顶粗坐标。
3. 预检抓取高位223mm及到193mm的下降；开爪到13mm，再按预检路径运动。到粗位置保持竖直向下RPY `[π,0,-π/2]`、法兰Z=0.193m、夹爪开度0.013m。用户输入的0.13m按前文13mm解释；不是130mm。
4. 打开与放置共用的GUI，用D/A调整基座±X，W/S调整基座±Y；Z/RPY和开度固定。GUI可输入0.1～5mm并点击“应用步长”，默认0.5mm；也可用 `--step-mm 2` 启动。点动3%速度，单步不等到位，下一步从实际反馈生成；长按不连发、忙碌不排队、限制在粗位周围30mm。
5. 人工确认真实夹持轴与试管实际对准、停稳后按空格。采集新的静止图像/实际反馈并冻结；点击目标管口中心附近，勾选确认，Enter保存。点击只选择目标，保存的参考使用同一套浅色口沿RANSAC椭圆中心，要求拟合中心与点击相差≤5px。拟合不合格时不保存。
6. Q/Esc/关闭退出，健康反馈下保持当前位置。抓取模式没有O开爪、Z下降步骤，不自动下降抓取、闭爪或放置。

R重新取景；冻结时不允许点动，需R后继续。冻结后保存检查实际位置未改变。失败、取消及Ctrl+C清理遵循原设备互斥和保持流程。图像点选和保存依赖操作者对真实物理对准的确认。

## 放置示教

```bash
env -u PYTHONPATH ../.venv-tapir/bin/python scripts/calibration/teach_placement_parallax.py H2 \
  --mode placement --step-mm 0.5
```

与不传 `--mode` 等效。保持原观察位1/双码检查 → 人工装配 → 210mm、7mm开度XY示教 → O开30mm → Z降至193mm → 点击槽下边界中点并确认保存。详细按键和阶段条件见 `scripts/calibration/README.md`。放置工作流实现、配置和原标定数据未改写。

## 中心、参考与数据目录

夹爪中心共用同一份 `gripper_center_latest.json` 指向的放置中心。当前为 `(340,334)`，原记录条件193mm/12mm、盒2平面；按用户指示复用到抓取193mm/13mm。不会篡改中心原条件，新的抓取记录明确保存原条件、当前抓取条件和 `center_context_transfer_unverified: true`。黄色叉显示复用的中心，绿色十字为选定特征。

抓取保存量：

```text
复用夹爪中心 = 原放置中心 gripper_center_uv
抓取期望像素 = 人工确认物理对准后，冻结图像上RANSAC实测的管口中心
抓取对准偏移 = 抓取期望像素 - 复用夹爪中心
后续XY伺服误差 = 新图像实测管口中心 - 抓取期望像素
```

该偏移包含高度/目标特征几何等因素，不称为纯光学视差。保存了抓取专用示教后，`run_observation2_cycle.py`自动读取抓取latest；未保存时暂用复用中心作为目标像素，并明确报告 `placement_center_reused_grasp_parallax_not_taught`。保存成功后状态为 `operator_taught_grasp_mouth`。相机、引用中心版本、固定193mm/13mm条件或证据哈希不匹配时拒绝加载。

目录规范：代码在 `scripts/`、`visual_servo/` 和 `common/`，配置在 `config/`，可复用标定输入在 `data/calibration/image_servo/`，每次运行证据在 `output/runs/calibration/`，离线验证在 `output/tests/`。历史文件不移动、不覆盖。

```text
scripts/calibration/teach_placement_parallax.py     # 同一个CLI，--mode选择
visual_servo/interface/placement_teaching.py  # 共用GUI、步长、键盘
visual_servo/workflow/
    placement_teaching.py                         # 原放置运动/阶段（不改）
    grasp_teaching.py                             # 新抓取运动/阶段
common/workflow/grasp_reference.py                # 抓取参考保存/校验/加载
config/
    placement_teaching.yaml                       # 原放置配置（不改）
    grasp_teaching.yaml                           # 抓取配置

data/calibration/image_servo/
    gripper_center/<时间>_gripper_center.json       # 共用中心
    gripper_center_latest.json                    # 中心版本指针
    placement_parallax/<时间>_box2_<槽>_placement_parallax.json
    placement_parallax_latest.json                # 原放置指针（抓取保存不更新）
    grasp_parallax/<时间>_box1_<槽>_grasp_parallax.json
    grasp_parallax_latest.json                    # 首次实际保存抓取示教后才生成

output/runs/calibration/
    <时间>_box1_<槽>_grasp_teaching/                # 观察图、PnP、粗位、路径、XY记录
        aligned_frames/<时间纳秒>/                # 冻结原图、实际反馈、唯一口沿测量
    <时间>_box1_<槽>_grasp_parallax/                # 标定原图/标注/内参/calibration.json
    <时间>_box2_<槽>_placement_teaching/            # 既有放置运行
    <时间>_box2_<槽>_placement_parallax/            # 既有放置标定证据
```

尚未实际执行本次抓取示教，不能提前生成真实抓取标定或latest指针。现有中心版本为 `20261017_133452_733008_gripper_center.json`；现有放置latest指向 `20261019_171528_630994_box2_H2_placement_parallax.json`。

验证：完整离线975项通过（3条既有Torch/ONNX警告，无跳过），最终相关专项149项通过；包括真实Tk控件测试和模拟设备。新竖直K10粗接近离线预检通过，保存图像口沿检测回放通过。报告：`output/tests/grasp_teaching/20261021_105645_461944_K10_vertical_offline_validation/validation.json`。未操作实机，未生成真实抓取示教数据。
