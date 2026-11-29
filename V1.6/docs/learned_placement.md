# V1.6 少量标注的学习放置感知

推荐使用 SAM 2.1 辅助生成可见管体/夹指掩膜，人工用少量正负点审核；每路相机训练
一个小 U-Net，在线输出掩膜后继续使用局部图像梯度、直线拟合与原有几何检查。
格板线使用官方预训练 DeepLSD 提供候选，由现有整架模型确认槽位编号及遮挡条件。
可以先只启用 DeepLSD，这一步不需要标注或训练试管模型。

当前初始推荐是 `unet` 管体与 `traditional` 格板。已完成的 68 张测试图回放中，
传统观察接受 59 张，DeepLSD 候选通过完整几何检查 11 张；腕部候选编号支持不足，
侧视还有参考身份窗口/架边支持不足的拒绝。这是检测准入统计，尚未有人工像素真值，
不能据此宣称准确率提升。DeepLSD 当前用于 shadow 试验；实际升级先验证 U-Net 管体，
保留既有槽位几何。回放报告为 `results/learned_placement_check_20261008/grid_shadow_final/report.json`。

代码只修改 V1.6。GUI 和抓放 CLI 默认仍为 `traditional`，原启动命令可继续使用。
本文的 prepare、annotate、propagate、train、export、replay 命令都是离线工具，
不创建相机管线或 CAN/机械臂对象。

按顺序操作及完整 GUI 命令见 [从准备到运行](learned_placement_steps.md)。
2026-10-08 的 G3 → D6 运行已经定位出高位复核数组越界和腕部轮廓拒绝两个问题，
见 [shadow 故障分析及少量补标命令](shadow_failure_20261008.md)。当前已有两路 U-Net，
但腕部模型仍未通过本次画面，不能仅靠切换 learned 完成放置。

## 安装与已经准备的内容

在当前机器上，可选依赖和两个官方预训练权重已安装/下载。重复安装入口为：

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6
bash scripts/setup_placement_learning.sh
```

脚本复用现有 PyTorch/torchvision，锁定 NumPy 1.24.4 以兼容系统 OpenCV/SciPy。
需要 `git`、`cmake`、C++ 编译器；权重保存在 `learning_models/pretrained/`，来源和
SHA256 记录在同目录 `sources.json`。不会更改上一级 `models` 链接中的模型。

- [SAM 2 官方仓库](https://github.com/facebookresearch/sam2)：固定提交
  `2b90b9f5ceec907a1c18123530e92e794ad901a4`，使用 `sam2.1_hiera_tiny.pt`。
- [DeepLSD 官方仓库](https://github.com/cvg/DeepLSD)：固定提交
  `f7d9d6258c0cd25d4f6eea882853565403d289be`，使用 `deeplsd_md.tar`。
- `scripts/deeplsd_lazy_refinement.patch` 仅把可选 `line_refinement` 的导入移到
  `optimize=True` 分支。当前检测使用 `optimize=False`，无需 Ceres/Progressive-X；
  网络、LSD 候选提取、过滤算法和权重均保持官方实现。
- DeepLSD 旧权重中的 OmegaConf 元数据使用限定类型的 `safe_globals` 加载，
  保留 `weights_only=True`。

本次整理的数据清单为 `learning_data/placement/manifest.json`，共 443 张原始 PNG：
腕部 145 张、侧视 298 张；每路选 20 张训练关键帧、10 张验证关键帧、10 张测试关键帧。
新建清单的标签初始为 `unlabeled`；当前每路已审核 20 张 train、5 张 val 掩膜和
10 张 test 几何真值，已训练并导出两路试管 ONNX。两个预训练权重不能替代本任务模型。

## 先用零标注的格板线候选

下面直接回放用户提供的腕部图，目标为该次运行实际的 D6。

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --image results/2026-10-07/44/attempts/1/wrist_column_align_3_raw.png \
  --camera wrist --box 2 --slot D6 \
  --place-perception shadow --place-tube-backend traditional \
  --place-grid-backend deeplsd --place-grid-device cuda \
  --output results/placement_grid_wrist_replay
```

侧视图使用同一命令，把输入改为 `side_servo_verify_1_raw.png`、相机改为 `side`，
并选择新的输出目录。批量回放会读取每次运行的实际目标槽位及伺服高度：

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --manifest learning_data/placement/manifest.json --split test --limit 1000 \
  --place-perception shadow --place-tube-backend traditional \
  --place-grid-backend deeplsd --place-grid-device cuda \
  --output results/placement_grid_test_replay
```

`report.json` 保存原检测的接受/拒绝原因、候选差异、推理耗时、横向/竖向/斜向可见线段
及几何支持。蓝色线是模型候选，黄色线是所选槽边界，绿色点是管底中心。
DeepLSD 是通用直线检测器；其原始线段还包含架外边缘，只有通过现有整架编号检查的
目标边界才可用于伺服。图2的横向白色格板候选单独保存在 `grid_line_families_px.horizontal`。
D415 原有 A–K 伺服使用 `x=slope*y+intercept` 这一物理线族；不会根据屏幕横竖改变控制轴。

## 少量点击标注

当前清单已经准备好。以后整理新结果时，用新的输出目录，已有清单不会被覆盖：

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning prepare \
  --results-root results --keyframes-per-camera 20 \
  --output learning_data/placement_next
```

只读取 `wrist_column_*_raw.png` 与 `side_servo_*_raw.png`，不使用叠加图或 review MP4。
同一次运行的两路相机和全部重试属于同一个 train/val/test 分组，相同图片内容去重；
记录来源 SHA256、相机序列号、目标槽位和伺服高度。禁止同一个角色混入其他相机序列号。

先为每路审核 20 张训练图，每张在可见管体和夹指上各点几次即可，不必沿轮廓逐点描边：

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split train --limit 20

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera side --split train --limit 20
```

管体类别指夹爪前暴露的灰/黑色管体，用于测量外缘和底端。其他试管、红盖、格板属于
背景。当前 unet + traditional 支持只标管体，将夹指也作为背景；单独标 gripper
是可选增强，不要求夹指标签数大于 0。选择单独分夹指时才按 2 补标这一类别。
只标可见部分，无法判断的反光或遮挡区域可涂为 ignore。

| 按键/鼠标 | 操作 |
|---|---|
| `1` / `2` | 切换管体 / 夹指类别，并清空当前提示点 |
| 左键 / 右键 | 当前物体的正点 / 负点 |
| `p` | 根据当前点生成 SAM 掩膜建议；先看两侧、端部和夹指交界 |
| `b` | 切换画笔，左键涂当前类别，右键擦除 |
| `0` / `i` | 擦除类别 / 忽略像素（标签 255） |
| `c` | 清空当前提示点，保留已有掩膜 |
| `s` / `n` / `q` | 审核保存 / 跳过不确定图 / 退出 |
| `t` / `j` / `k` | 独立点击管底中心 / 槽位左边界两点 / 右边界两点 |

黄色框为训练 ROI。`p` 的 SAM 分数只是建议质量，不能证明管底像素正确；只有按 `s`
才将掩膜标为 `reviewed`。`--manual` 可完全用画笔，`--allow-empty` 可明确审核无管体负例。
侧视的夹指与管体相连时，追加负点或切换类别后重做掩膜。
默认跳过已审核图片；修正旧标签时追加 `--include-reviewed`，载入原掩膜或几何点击，
仍然只有 `s` 提交修改。`n` 或 `q` 不提交当前修改，不需要清空原清单。

窗口等待人工保存、跳过或退出。结束摘要的 `saved_masks` / `saved_geometry`
显示本次实际保存数量，`remaining` 显示待审核数量，不再使用固定的“进度已保存”提示。
GTK 后端不支持可见性查询时会改查图像窗口矩形，避免正常窗口一闪而过。

再分别用 `--split val --limit 5` 为两路审核少量独立验证图。20 张训练图是起点，
不能保证满足 1.5 px 对中要求；根据独立误差和失败样例补充，而不是连续标很多近似帧。

## 可选的连续序列传播

已有结果主要是伺服步骤截图，不能假设相邻文件属于连续视频。
只有实际记录了递增采集时间戳、间隔不超过 0.2 s 的原始序列才能传播。所有图片需先
进入清单，并且属于同一路相机、同一次训练运行；第一帧必须已经人工审核。
序列文件格式为：

```json
{
  "frames": [
    {"image": "/absolute/path/wrist_column_video_000_raw.png", "timestamp_s": 12.00},
    {"image": "/absolute/path/wrist_column_video_001_raw.png", "timestamp_s": 12.04}
  ]
}
```

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning propagate \
  --manifest learning_data/placement/manifest.json \
  --sequence-json learning_data/placement/sequence.json
```

明显面积、中心或连通性漂移进入 `needs_review`，训练不会使用。其余传播结果仍为
`pseudo`，只有训练时显式 `--allow-pseudo` 才以 0.25 权重使用；不会进入验证/测试。
`annotate --all-frames` 可审核这些建议，不需要对每帧都画轮廓。

## 训练与导出

完成两路 train 和 val 掩膜审核后，分别训练；每次使用新的输出目录：

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning train \
  --manifest learning_data/placement/manifest.json --camera wrist \
  --epochs 80 --input-size 160 160 --device cuda \
  --output learning_models/placement/wrist_run1

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning train \
  --manifest learning_data/placement/manifest.json --camera side \
  --epochs 80 --input-size 160 160 --device cuda \
  --output learning_models/placement/side_run1

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning export \
  --checkpoint learning_models/placement/wrist_run1/best.pt \
  --output learning_models/placement/wrist_tube.onnx

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning export \
  --checkpoint learning_models/placement/side_run1/best.pt \
  --output learning_models/placement/side_tube.onnx
```

U-Net 使用背景/管体/夹指三类、边界加权损失、曝光/模糊/微小仿射增强；按独立验证集
管体 IoU 选权重。导出校验 PyTorch 与 ONNX Runtime 数值一致性，并保存权重 SHA256、
相机角色/序列号、ROI、输入编码和验证结果。两路模型不能交换。
训练输出的 `hardware_validated=false` 表示没有实机验证。

## 独立像素误差与回放

掩膜 IoU 不足以评价视觉伺服。对每路 10 张测试图，只点管底中心和左右目标边界上的
两点，无需画完整掩膜；横向白格板候选另见线段诊断。

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split test --limit 10 --geometry-only

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera side --split test --limit 10 --geometry-only

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --manifest learning_data/placement/manifest.json --split test --limit 1000 \
  --place-perception shadow --place-tube-backend unet \
  --place-grid-backend traditional \
  --place-wrist-model learning_models/placement/wrist_tube.onnx \
  --place-side-model learning_models/placement/side_tube.onnx \
  --output results/placement_unet_shadow_test
```

另用新的目录和 `--place-perception learned` 回放学习输出。报告包含可检测帧数、
拒绝原因、管底误差、边界最大误差及相对对中误差的 median/P95。没有独立点击真值时，
`error_metrics` 为空；不会把 SAM 建议或与传统方法一致算成准确率。
`shadow` 的 `error_metrics` 对应实际返回的传统观察，学习候选的独立误差单列为
`candidate_error_metrics`；候选差异、拒绝原因和几何支持在每帧 `learned_perception` 中。
`--force-target --box 2 --slot C4` 才会覆盖清单内各次运行的真实目标。

## GUI / 抓放 CLI 参数

在现有包含 `--side-place-servo` 的启动命令后追加以下参数即可。
先用 `shadow` 比较；模型准备好且独立回放符合当前像素容差后，可显式改为 `learned`：

```bash
--place-perception shadow \
--place-tube-backend unet \
--place-wrist-model learning_models/placement/wrist_tube.onnx \
--place-side-model learning_models/placement/side_tube.onnx \
--place-grid-backend traditional \
--place-perception-device cpu \
--place-min-confidence 0.8 \
--place-max-inference-ms 200
```

| 参数 | 默认/含义 |
|---|---|
| `--place-perception` | `traditional`；`shadow` 比较；`learned` 使用候选 |
| `--place-tube-backend` | 非 traditional 模式默认 `unet`；`traditional` 可只试格板模型 |
| `--place-wrist-model` / `--place-side-model` | 默认 `learning_models/placement/{wrist,side}_tube.onnx`，需要同名 `.json` |
| `--place-grid-backend` | 默认 `traditional`；`deeplsd` 使用可见线段提供局部搜索证据 |
| `--place-deeplsd-checkpoint` | 默认 `learning_models/pretrained/deeplsd_md.tar` |
| `--place-deeplsd-repo` | 默认 `learning_models/vendor/DeepLSD` |
| `--place-perception-device` | 默认 `cpu`；小 U-Net 使用 ONNX Runtime 两个 CPU 线程 |
| `--place-grid-device` | 默认与上项一致；当前机器推荐 `cuda` |
| `--place-min-confidence` | 默认 0.8；仅用于 U-Net 的平均管体概率，不代表定位精度 |
| `--place-max-inference-ms` | 默认 200 ms，范围 `(0,250]`；含完整检测处理时间 |

当前安装的是 CPU ONNX Runtime，推荐小模型 CPU、DeepLSD GPU；全部用
`--place-perception-device cuda` 则需要另行配置 `onnxruntime-gpu`，缺少 provider 会拒绝启动。
DeepLSD 保留现有 `--d415-grid-mode fixed|dynamic` 的选择。默认 fixed 采用已经测量的
空架参考给线段编号，再用当前 DeepLSD 候选和白色脊线重新测量目标边界；必须同时看到
至少一侧原编号窗口内的黄色架边、六条分布在两侧的格板以及足够的纵向跨度，防止整格
平移造成编号混淆。参考相机序列号、图像尺寸、盒号及原图 SHA256 继续验证。
dynamic 使用原有两侧黄色架边锚定的整架模型。Wrist 使用 DeepLSD 候选附近的局部
图像边缘继续拟合并合并同一墙面的线段，再交给原有编号检查，保持像素测量精度。

学习分支保留原有持管身份、宽度、梯度、槽位编号、跨帧稳定性、边界净空和释放检查。
遮挡处不生成假可见线段；D415 最多允许模型在充分分布及上下半图一致性证据下
推断一条所选边界，两条都无直接支持时拒绝。槽架/黄色锚边看不清也可能拒绝，不能
为了模型通过而放松原门限。shadow 候选异常只记录原因，但若处理超预算使返回观察
过旧，仍停止该观察，防止将延迟图像用于运动。learned 模型在相机/CAN 连接前预热
并检查；运行中任何候选失败都会拒绝，不自动退回其他检测器。

## 验证

```bash
../.venv-tapir/bin/python -m pytest -q
```

测试覆盖默认行为、GUI 参数转发、模型预检早于硬件连接、相机契约、原图 SHA256、
整次运行分组、传播漂移、超时/低置信度拒绝、shadow 不替换控制结果、亮度变化下的
掩膜几何、身份拒绝，以及小数据训练和真实 ONNX 数值验证。
两张用户原图的 SAM 建议位于 `results/learned_placement_check_20261008/`，仅为离线建议，
没有标成 reviewed，也未训练成可部署权重。本次没有运行机械臂或相机。
