# 2026-10-08 shadow 运行问题与修正步骤

对应运行：`results/2026-10-08/2`，任务 `1:G3 → 2:D6`，两次尝试。
当前直接把 `--place-perception shadow` 改成 `learned` 仍不能解决腕部失败；
已经用这次失败的原图离线执行 learned，结果仍是拒绝。
第 1–7 节保留原排查过程；同一模型修复接入逻辑后的最新结果和下一步命令见第 8 节。
已完成 5 张 val 几何点击后的排查和下一步见第 9 节。

## 1. 两个独立问题

| 尝试 | 阶段与异常 | 原因和处理 |
|---|---|---|
| 1 | 抓取高位统一复核：`negative dimensions are not allowed` | 架格投影到图像外，负数切片边界绕回图像，随后 `np.mgrid` 生成负尺寸。已在 `_refine_dark_hole_center` 中先检查裁剪区域是否为空；图像外位置返回零证据。原失败帧离线格点重定位已通过，24 个内点。 |
| 2 | 放置腕部初始化：`D435 gray tube-bottom lacks a continuous outer contour` | 连续 12 帧缺少可靠管体外轮廓或双侧边缘。shadow 的传统检测和学习候选均失败。需要检查管体分割与实际边缘证据，不能只切换模式。 |

“达到自动重试次数上限”是上述失败后的终止结果，不是最初原因。
第一个问题发生在抓取复核，放置感知模式不会替换这一阶段。
退出并重新启动 GUI 后才会载入代码修复。此次只做了离线回放和测试，没有实机验证。

shadow 仍使用传统测量进行控制，同时记录学习候选。传统检测失败时，即使候选通过，
shadow 也不会接管控制。learned 使用学习候选，但仍要求真实边缘、持管身份和槽位
几何等检查通过，失败时停止。

## 2. 为什么现有学习模型也失败

本次第二次尝试的侧视学习候选全部通过（5/5），腕部全部拒绝（0/12）：
7 帧缺少连续外轮廓，5 帧缺少连续双侧边缘。
不是缺少 ONNX 或预检未通过。

腕部第一张失败图的管体平均置信度为 0.930，模型推理约 20 ms，但实际梯度测量
在 y=305–325 的下部测量带没有有效的左右边缘对。0.8 置信度门限已经通过；
降低这一门限不能补出缺失的轮廓。
直接 learned 回放报告：
`results/shadow_failure_review_20261008/wrist_learned/report.json`。

排查报错时使用的第一版模型，发现其 50 张 train/val 掩膜都没有 gripper 类别像素。
这仅说明该模型没有学习单独的夹指类别，不足以认定它是腕部拒绝的原因。
当前 unet + traditional 支持只标管体，把夹指作为背景；夹指建议效果差时可以
省去这一类别。重点是管体标签排除夹指、保留真实可见外缘和底端。

已有按运行隔离的 68 张测试图，其准入统计也不支持立即切换：

| 相机 | 测试图数 | 传统通过 | U-Net + traditional 格板通过 |
|---|---:|---:|---:|
| wrist | 23 | 14 | 4 |
| side | 45 | 45 | 45 |

通过数是几何检查的准入率，不是定位准确率；还要检查人工几何真值的像素误差。
此时更换 DeepLSD 格板后端不能解决持管外轮廓问题。

## 3. 检查管体标签，夹指类别可选

所有以下命令均离线运行，不打开相机或连接机械臂。保留原清单、原模型和测试集。
当前用户选择只标管体。已有绿色管体准确时可以保留，不必为补齐夹指重做 25 张图。
只修正管体误包含夹指或遗漏可见外缘的图片。以下命令可重新审核已有 20 张 train、
5 张 val；先查看少量图片时可以把 train 的 limit 改成 5。

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split train --limit 20 --include-reviewed --device cuda

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split val --limit 5 --include-reviewed --device cuda
```

`--include-reviewed` 是此次新增的重审入口，默认行为仍跳过已经审核的图片。
进入窗口后已有管体掩膜会显示出来。每张图：

1. 检查类别 1 的可见灰/黑管体，尤其左右外缘和下部夹指交界。黑色夹指、红盖、
   格板和其他管子不能混入管体。若要重做 SAM：按 `1`，在管体区域内左键点正点，
   在误包含的夹指或背景内右键点负点，再按 `p`。
2. 只标管体时跳过按 `2`，夹指留作背景。在 tube 模式，夹指上的右键负点表示
   “这不是管体”。如果已经保存了错误的蓝色夹指标签，可开画笔用右键擦掉；
   如果错误蓝色覆盖了管体，需要重新生成或修补绿色管体。单独分 gripper 是可选
   增强，只有选择这一方案时才按 `2` 并审核可见夹指。
3. 检查两类接壤处。需要局部修正时按 `b` 开画笔，左键涂当前类别、右键擦除；
   再按 `b` 回到提示点模式。按 `i` 可将确实无法判断的像素标为 ignore。
4. 按 `s` 保存并进入下一张。`n` 跳过、`q` 或 Esc 退出都不提交当前修改。

正负提示点都点在区域内部；几何测试真值才点在线上或底端轮廓中心。
一次 SAM 建议可能覆盖另一类别，按 `s` 前检查绿色管体及其外缘。
夹指类别数大于 0 不是训练或运行的条件，上一版指南的这一检查可以省去。
如果选择同时学习夹指，才应在全部已审核图片中一致标出可见夹指，避免类别混用。
修正标签不能保证模型已经达到精度要求。
当前 10 月 8 日的失败帧尚不在旧清单中，先作为新模型的独立失败样例回放。

## 4. 只重训腕部，用新文件保留原模型

完成上面的人工修正后再执行：

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning train \
  --manifest learning_data/placement/manifest.json --camera wrist \
  --epochs 80 --batch-size 8 --input-size 160 160 --device cuda \
  --output learning_models/placement/wrist_run2

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning export \
  --checkpoint learning_models/placement/wrist_run2/best.pt \
  --output learning_models/placement/wrist_tube_v2.onnx
```

训练使用全部已审核的腕部 train/val 掩膜，包括本轮修正的图片。
已有上述目录或文件时换一个新名称；不覆盖旧权重。此次先不重训侧视。

## 5. 先回放这张失败图，再回放腕部测试集

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --image results/2026-10-08/2/attempts/2/wrist_column_initial_raw.png \
  --camera wrist --box 2 --slot D6 \
  --place-perception learned --place-tube-backend unet \
  --place-grid-backend traditional --place-perception-device cpu \
  --place-wrist-model learning_models/placement/wrist_tube_v2.onnx \
  --place-side-model learning_models/placement/side_tube.onnx \
  --place-min-confidence 0.8 --place-max-inference-ms 200 \
  --output results/placement_wrist_v2_failed_frame

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split test --limit 1000 \
  --place-perception learned --place-tube-backend unet \
  --place-grid-backend traditional --place-perception-device cpu \
  --place-wrist-model learning_models/placement/wrist_tube_v2.onnx \
  --place-side-model learning_models/placement/side_tube.onnx \
  --place-min-confidence 0.8 --place-max-inference-ms 200 \
  --output results/placement_wrist_v2_test
```

重复回放用新的输出目录。检查 report.json 的全部拒绝帧及人工几何误差；
仅靠平均置信度、掩膜 IoU 或这张图通过，不能证明可用。
腕部对中容差为 3 px，学习测量误差应明显低于这一容差。
如果下部边缘仍不可见，应保留拒绝，并把可辨认的同类难例纳入后续独立分组的数据修正。

## 6. 后续 GUI 参数

重新验证时，在原完整 GUI 命令中先保持 `--place-perception shadow`，
把腕部模型路径改为 `--place-wrist-model learning_models/placement/wrist_tube_v2.onnx`。
侧视模型、格板后端、速度、高度和原有检查不变。
独立回放和现场 shadow 都确认定位正确后，才能把模式替换为
`--place-perception learned`。模式参数会同时启用两路学习感知。
完整前期处理和 GUI 命令见 [运行步骤](learned_placement_steps.md)。

代码修复及重审功能已通过 1287 项 V1.6 测试；模型是否可用需单独验证，尚未完成实机验证。

## 7. 第二轮腕部模型的实际结果

`wrist_run2` 已完成 80 轮训练，最佳权重在第 77 轮，5 张验证图的管体 IoU 为
0.934727。日志中的 frames=5 是验证集数量；gripper_iou=0 不代表管体训练失败。
已导出 `learning_models/placement/wrist_tube_v2.onnx` 和配套 JSON，导出数值最大误差
为 3.58e-6，保留了第一版模型。

已经完成下列离线回放，不需要再次导出到同名文件或重复使用同名报告目录：

| 回放 | 通过数 | 报告 |
|---|---:|---|
| 本次失败原图 | 0/1 | `results/placement_wrist_v2_failed_frame/report.json` |
| 腕部测试集 | 1/23 | `results/placement_wrist_v2_test/report.json` |

测试集拒绝的 22 张中，5 张缺少满足条件的连续管体外轮廓，17 张无法验证槽位编号。
唯一通过的测试帧没有人工几何真值，error_metrics 为空，不能据此判断定位精度。

失败原图的管体置信度为 0.9557，推理约 19 ms。其管体掩膜有 60 行侧边支持，
但边缘直线拟合的 90% 残差为 5.72 px，超过原有轮廓检查的 3 px 门限。
具体审计保存于 `results/placement_wrist_v2_failed_frame/contour_audit.json`。
因此当前问题不是训练未结束、模型未导出或平均置信度不足；仍须检查预测外缘与
轮廓/槽位几何检查的衔接。当前保持 shadow，不以这次训练 IoU 为依据切到实机 learned。

## 8. 同一模型的接入修复：腕部 1/23 → 17/23

发现并修复了一个接入错误：选择 `unet + traditional` 时，学习提议仍把全部红盖
加入额外遮挡掩膜。传统格板检测再扩大这个掩膜，抹掉了部分真实白色隔板证据，
导致大量槽位编号检查失败。现在额外掩膜仅供 DeepLSD 线段后端使用，traditional
恢复使用原有的实测管体和固定夹爪遮挡处理。置信度、轮廓、身份、编号和时间门限
均未放宽。原有遮挡检查仍保留，DeepLSD 仍在遮挡处切开线段。

本次没有重新训练、覆盖模型或修改人工标签。同一个 `wrist_tube_v2.onnx` 的离线对照为：

| 腕部检测方式 | 通过数 | 帧准入率 |
|---|---:|---:|
| 传统 | 14/23 | 60.9% |
| 第二轮模型，修复前 | 1/23 | 4.3% |
| 第二轮模型，修复后 | 17/23 | 73.9% |

传统通过的 14 张均被修复后的学习分支保留，另外增加 3 张。侧视为 45/45；
两路合计 62/68。完整报告为 `results/placement_unet_v2_grid_fixed_test/report.json`，
配对消融报告在 `results/placement_failure_audit_20261008/`。
腕部 23 张来自 4 次运行，部分是连续帧；这些数值不能当作实机任务成功率。

剩余腕部拒绝包括：

- 5 张来自 `2026-10-06/15`，管体轮廓检查失败。原图里红盖进入 y=305–325 的
  固定下部测量带；灰色管体分割与固定测量带可能不匹配。
- 1 张来自 `2026-10-06/35`，目标槽仍缺少可验证的连续隔板证据。
- 另外单独检查的 10 月 8 日现场首张失败图仍为 0/1，轮廓残差问题尚未解决。
  报告为 `results/placement_unet_v2_grid_fixed_failed_frame/report.json`。

局部边缘精修没有改善通过数。另一个临时实验在原 ROI 内缩短测量带，虽然让
上述腕部测试集达到 23/23，但有真值图的格板最大误差 P95 达到 7.47 px，
相对对中误差 P95 达到 3.38 px，而且现场失败原图仍拒绝。
因此这项实验没有加入运行代码，不能通过改变测量区域来只追求准入率。
实验结果保存在 `results/placement_failure_audit_20261008/v2_visible_body/report.json`。

当前修复后的精度统计也不足以直接启用实机 learned：

| 相机 | 通过且有完整几何真值的图数 | 相对对中误差中位数 | 相对对中误差 P95 |
|---|---:|---:|---:|
| wrist | 6 | 1.31 px | 2.41 px |
| side | 10 | 2.87 px | 4.98 px |

这是小样本、仅统计通过帧的结果。腕部对中容差为 3 px，侧视为 1.5 px；
模型测量误差应明显小于控制容差。侧视传统分支的同类误差 P95 也为 4.77 px，
所以还需检查几何点击定义、管底位置和格板测量，不能把侧视问题全归因于 U-Net。

下一步先不大批补标、不重复训练或导出。退出并重启现有 GUI 才会载入修复，
继续使用 `--place-perception shadow`，腕部模型路径使用 `wrist_tube_v2.onnx`。
少量人工工作先用于独立几何验证：给 5 张腕部 val 图各点一个管底中心和两侧
槽位边界各两个点，共 25 次左键点击，不生成 SAM 掩膜、不涂夹指。

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split val --limit 5 --geometry-only

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split val --limit 1000 \
  --place-perception learned --place-tube-backend unet \
  --place-grid-backend traditional --place-perception-device cpu \
  --place-wrist-model learning_models/placement/wrist_tube_v2.onnx \
  --place-side-model learning_models/placement/side_tube.onnx \
  --place-min-confidence 0.8 --place-max-inference-ms 200 \
  --output results/placement_v2_grid_fixed_val_geometry
```

每张图按 `t` 后点管底一次，按 `j` 后点左槽边界两次，按 `k` 后点右槽边界两次，
再按 `s` 保存。几何点击的完整说明见 [运行步骤第 6 节](learned_placement_steps.md#6-给测试图点几何真值)。
已有几何点击会默认跳过；修正它们才追加 `--include-reviewed`。
报告目录已存在时改用新名称。这两条命令均离线，不连接机械臂。

接下来优先解决可见管体与固定测量带的匹配，并核查格板误差。如果确认是分割
外缘错误，再从 train 的不同运行中挑 5–10 张同类难例补标管体；不将当前失败
test 帧转成训练样本，也不为这一步重涂全部图片。验证集用来评估改进，测试集
保留用于最终复核，后续还需要未参与此次排查的新运行验证。

接入修复新增了真实图像回归测试和 DeepLSD 遮挡保留测试，V1.6 全部 1289 项
测试通过。此次没有进行实机运行，尚不能宣称解决了现场失败。

## 9. 5 张 val 几何点击后的下一步

用户本次标注已保存 5 张几何真值，`saved_masks=0` 正常。回放检查了全部 15 张
腕部 val 原图，通过 8 张，其中只有 2 张有本次人工几何真值；其余 6 张通过图
还没有几何点击。已标注的另外 3 张因检测拒绝而没有进入误差统计。这不是几何
标注丢失，也不能把仅 2 张的误差 P95=1.26 px 当成可部署的证据。

全部 7 张拒绝图中，4 张是管体轮廓，3 张是格板编号。对本次已审核的两张管体
拒绝图分别使用模型掩膜和人工掩膜测量，结果均拒绝；y=320 一带两种标签都已
没有连续管体支持。原图红盖已进入固定的下部测量带。这进一步支持先检查
可见管体与固定测量带的匹配，而不是再次重复训练。
逐图审计为 `results/placement_v2_val_geometry_audit/mask_vs_roi.json`。

同时发现两条已保存的几何边界点上下间距不足 10 px：

| 图片 | record id | 需要修正 |
|---|---|---|
| `2026-10-06/21/wrist_column_initial_raw.png` | `6aff7997e8910d01` | 右边界间距 9 px，按 k 重点 |
| `2026-10-07/11/attempts/1/wrist_column_align_2_raw.png` | `86562db64ff357dc` | 左边界间距 8 px，按 j 重点 |

旧窗口没有在保存前拦截这一情况，现已增加红色提示和保存校验，并新增
`annotate --record-id` 来只重开指定图。回放单独记录 `geometry_error`；无效真值
不会把成功检测改成拒绝，也不会使 shadow 候选的误差计算中断整次回放。
本次两个短线标注所在图片的检测本身已经拒绝，所以修正报告后准入数仍是 8/15。
新报告 `results/placement_v2_val_geometry_audit/report.json` 显示
`geometry_reviewed_frames=5`、`geometry_invalid_frames=2`、`accepted_with_geometry=2`。

先只修正上述两条线，不用重新点管底或重新生成掩膜：

```bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split val --limit 2 --geometry-only --include-reviewed \
  --record-id 6aff7997e8910d01 --record-id 86562db64ff357dc
```

第一张先按 `k`，在同一条右槽边界上左键点两个可见位置，再按 `s`。
第二张先按 `j`，在同一条左槽边界上左键点两个可见位置，再按 `s`。
两个点要沿屏幕上下方向拉开，清楚时推荐 40–60 px，至少 10 px；横向距离再大
也不能替代上下距离。不点管体边缘、不换到邻槽的隔板。已有管底点及另一条
有效边界会保留。指定图的重审摘要只统计这两张，不代表全体 val 图已完成。

然后补完其余 5 张 val 几何图。它们来自 `2026-10-07/33` 和 `2026-10-07/9`，
能够补充不同运行的像素误差证据，只需约 25 次左键点击：

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split val --limit 5 --geometry-only
```

每张 `t` 点管底一次，`j` 点左槽边界两次，`k` 点右槽边界两次，`s` 保存。
仍按该张窗口提示的实际 box/slot 选目标槽，不能照抄上一张；不可见就跳过。

最后使用新报告目录回放同一模型，无需再训练或导出：

```bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split val --limit 1000 \
  --place-perception learned --place-tube-backend unet \
  --place-grid-backend traditional --place-perception-device cpu \
  --place-wrist-model learning_models/placement/wrist_tube_v2.onnx \
  --place-side-model learning_models/placement/side_tube.onnx \
  --output results/placement_v2_val_geometry_complete
```

这三条命令都离线。完成后检查 `geometry_invalid_frames=0`，并检查通过且有真值
的图数及对中误差；几何点击本身不会增加模型的检测通过数。
下一项算法工作仍是解决固定测量带匹配和格板编号拒绝，不修改人工标签来迎合
模型，也不通过降低门限追求通过率。GUI 继续使用 shadow；本次没有实机运行。
标注校验、指定图重审和回放统计修复已通过全部 1294 项 V1.6 测试。
