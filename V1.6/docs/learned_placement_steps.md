# V1.6 学习放置感知：从准备到运行

本机状态（2026-10-08）：依赖、官方预训练权重、443 张原始图片清单和两路试管
ONNX 模型已经准备好。每路已审核 20 张训练掩膜、5 张验证掩膜和 10 张测试图的
几何真值；目前腕部模型仍未通过本次放置画面的检查，不能直接切到实机 learned。
接入逻辑修复后，同一腕部模型的测试帧准入数从 1/23 提升至 17/23；本次现场
失败图仍拒绝，侧视的像素精度也需要继续检查。当前先不重复训练或大批补标，
最新对照结果、已完成 5 张验证图后的排查和后续命令见
[shadow 运行问题与修正步骤第 8–9 节](shadow_failure_20261008.md)。
已完成的准备步骤不必重做。

首次建立新数据集时，推荐用 SAM 点选辅助标注，分别训练腕部和侧视小 U-Net，
格板沿用 traditional。每路 20 张训练图、5 张验证图和 10 张独立几何测试图只是
第一轮起点，最终是否可用以独立像素误差和失败样例为准。

下面第 1–7 步都离线运行，不打开相机或连接机械臂。
第 8–9 步涉及现场相机或机械臂，第 10 步仍为离线试验。
所有 Python 命令使用现有的 Python 3.10 环境，不需要激活 LeRobot / ROS 环境。

## 1. 检查环境

~~~bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6
../.venv-tapir/bin/python - <<'PY'
import cv2
import numpy as np
import torch
import onnxruntime as ort
import sam2
from pathlib import Path

print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("OpenCV:", cv2.__version__, "NumPy:", np.__version__)
print("ORT providers:", ort.get_available_providers())
for name in ("sam2.1_hiera_tiny.pt", "deeplsd_md.tar"):
    path = Path("learning_models/pretrained") / name
    print(path, "PASS" if path.is_file() else "MISSING")
PY
~~~

本机 CUDA 应为 True，两个权重应为 PASS。训练和 SAM 用 GPU，小 U-Net 在线推理用
CPU；本机安装的是 CPU ONNX Runtime，所以不要直接把感知设备改成 cuda。
需要重新安装时才运行：

~~~bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6
bash scripts/setup_placement_learning.sh
~~~

预期最后输出 Placement dependencies PASS。脚本不连接硬件。

## 2. 使用已整理的原始图片

当前直接使用 learning_data/placement/manifest.json，不必再次 prepare。
443 张图包含腕部 145 张、侧视 298 张；每路选了 20 张 train、10 张 val、10 张
test 关键帧。新建清单初始为 unlabeled，当前清单已有前述人工审核结果。

输入必须是原始 RGB PNG，不使用带检测叠加的图片，也不从 review MP4 提取训练帧。
工具自动做 ROI 裁剪、缩放和训练增强；不必手工裁图、二值化或画每个轮廓点。
同一次运行的两路相机和所有重试被分到同一组，避免训练/测试泄漏；批量回放读取
每次运行的实际目标槽位和伺服高度。

以后新增结果时，用新目录重新整理；以下命令是可选的，运行后必须把后续所有
manifest 参数改为 learning_data/placement_next/manifest.json：

~~~bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning prepare \
  --results-root results --keyframes-per-camera 20 \
  --output learning_data/placement_next
~~~

不要覆盖已经人工审核的清单。

## 3. 少量点击审核掩膜

依次运行四条命令，每条完成后退出标注窗口再执行下一条：

~~~bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split train --limit 20 --device cuda

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera side --split train --limit 20 --device cuda

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split val --limit 5 --device cuda

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera side --split val --limit 5 --device cuda
~~~

每张图操作顺序：

1. 按 1 选择 tube。在夹爪前露出的灰/黑色管体内左键点 1–3 个正点，
   在相邻夹指、背景或错误分割区域右键点负点，然后按 p 生成 SAM 建议。
2. 检查两侧外轮廓和真正管底，误包含夹指或背景时追加负点再按 p。
   管体仅标可见部分，其他试管、红盖和格板属于背景，不补画被挡住的管体。
3. 可选：按 2 选择 gripper，点选 ROI 内可见夹指并按 p；两类接壤处检查标签。
   当前 unet + traditional 可以只标 tube，将夹指作为背景。夹指建议效果差时，
   跳过这一步；在 tube 模式用夹指上的右键负点排除它即可。
4. 按 b 进入画笔可做局部修正；左键画当前类别、右键擦除，按 i 可把无法判断
   的反光/遮挡区域标为 ignore。按 c 只清空提示点，不清空已有掩膜。
5. 确认后按 s 审核保存；n 跳过不确定图片，q 或 Esc 退出。黄色框之外不标掩膜。

按 s 才成为 reviewed，SAM 分数不等于定位精度。重新运行同一条命令会跳过已经审核
的图片；limit 是本次查看上限，跳过图片不会自动补足审核数。若关键帧不足或要补充
难例，可追加 --all-frames，从更多训练原图中选择，每路先补少量再评估。
不要为凑数把不可见底端标成确定轮廓。

需要修正已经保存的掩膜时，在 annotate 命令中追加 --include-reviewed。
窗口会载入已有标签，仅按 s 才提交修改；n 或 q 不提交当前修改。
同一参数也支持重新审核 --geometry-only 的已保存几何点击。
需要只修正指定图片时，可追加 --record-id，值为 manifest 中的 id；多个图片重复
这个参数。已审核的图片同时追加 --include-reviewed，不需要重开整批图。

窗口会停留在当前图片，等待 s 保存、n 跳过或 q / Esc 退出，不会定时自动翻页。
退出摘要中的 saved_masks 是本次实际审核保存的掩膜数，saved_geometry 是几何点击数，
remaining 是这一相机/分组尚待审核的图片数；值为 0 的保存计数不代表标注完成。
完成的分组会返回 no_pending_frames，不再创建空窗口。

OpenCV 4.5.4 的 GTK 后端不支持 WND_PROP_VISIBLE 查询，正常窗口也返回 -1；
标注工具现已使用图像窗口矩形作为后备检查，避免将“不支持”误判为窗口已关闭。

检查已审核数量：

~~~bash
../.venv-tapir/bin/python - <<'PY'
import json
from pathlib import Path
records = json.loads(Path("learning_data/placement/manifest.json").read_text())["records"]
for role in ("wrist", "side"):
    for split in ("train", "val", "test"):
        group = [r for r in records if r["camera_role"] == role and r["split"] == split]
        reviewed = sum(r.get("status") == "reviewed" for r in group)
        geometry = sum(bool(r.get("geometry_reviewed")) for r in group)
        print(role, split, "mask reviewed:", reviewed, "geometry reviewed:", geometry)
PY
~~~

第一轮建议每路 train 20、val 5。测试图不用于训练或选择最优权重。

## 4. 分别训练两路模型

~~~bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning train \
  --manifest learning_data/placement/manifest.json --camera wrist \
  --epochs 80 --batch-size 8 --input-size 160 160 --device cuda \
  --output learning_models/placement/wrist_run1

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning train \
  --manifest learning_data/placement/manifest.json --camera side \
  --epochs 80 --batch-size 8 --input-size 160 160 --device cuda \
  --output learning_models/placement/side_run1
~~~

每个目录生成 best.pt 和 history.json，以独立验证集管体 IoU 选择权重。
训练自动包含曝光、模糊和微小仿射增强。两路模型对应不同视角，不合并训练、不交换。
已存在 best.pt 时拒绝覆盖；第二轮改用 wrist_run2 / side_run2 等新目录。

## 5. 导出并预检 ONNX

~~~bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning export \
  --checkpoint learning_models/placement/wrist_run1/best.pt \
  --output learning_models/placement/wrist_tube.onnx

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning export \
  --checkpoint learning_models/placement/side_run1/best.pt \
  --output learning_models/placement/side_tube.onnx

../.venv-tapir/bin/python - <<'PY'
from wrist_tube_sorter.placement_perception import OnnxTubeSegmenter
for role in ("wrist", "side"):
    path = f"learning_models/placement/{role}_tube.onnx"
    model = OnnxTubeSegmenter(path, role, "cpu")
    model.warmup()
    print(role, "ONNX preflight PASS")
PY
~~~

应生成 wrist_tube.onnx / wrist_tube.json 和 side_tube.onnx / side_tube.json，
并输出两路 ONNX preflight PASS。导出本身也比较 PyTorch 与 ONNX 数值一致性。
JSON 记录角色、相机序列号、ROI 和权重哈希，部署时必须与 ONNX 配套保留。
这里的 PASS 只证明模型能加载运行，实际定位精度还需下一步。

## 6. 给测试图点几何真值

每路只查看 10 张图，不需要画测试掩膜：

~~~bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera wrist --split test --limit 10 --geometry-only

../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning annotate \
  --manifest learning_data/placement/manifest.json \
  --camera side --split test --limit 10 --geometry-only
~~~

建议分别运行两条命令，先完成 wrist，再运行 side。
窗口上方及终端显示当前相机、box、slot，例如 box 2 slot F4。
各次运行的目标槽可能不同，按每张图的提示找对应槽，不能统一当作 C4。
先点击窗口标题栏获得焦点，切换为英文输入，使用小写按键。
刚打开图片已经等待管底点，点击图像本身会记点，所以首次操作明确先按 t。

每张图完整操作是 t → 左键 1 次 → j → 左键 2 次 → k → 左键 2 次 → s：

1. 按 t，再在实际可见管底的端部轮廓中心左键单击一次。点在底端中央，
   不点管身中部、红盖或夹指。腕部图的灰色管底在画面上方；侧视图通常在
   灰黑管体下端。保存的紫色点代表这个中心。
2. 按 j，沿目标槽图像左侧的同一条真实分割线，左键分别点两个可见位置。
   点在线上；白色隔板有宽度时取可见白色脊线的中心位置。两点 y 差至少
   10 px，清楚时推荐上下相隔 40–60 px；第二点后会画出紫色线段。
3. 按 k，以同样方式在目标槽图像右侧分割线上左键点两次。
   左右指屏幕图像的左右，选择的是目标槽的边界，不是试管的左右边缘，
   也不能按试管当前中心附近的两条线猜槽位。
4. 核对管底点、两条分割线及当前目标槽，然后按 s，立即保存并进入下一张。

这一步所有几何点都用左键，右键不记录；不需要 p、1、2 或 b，也不需要生成 SAM 掩膜。
几何点可放在黄色 ROI 框外。窗口仅显示原图及人工几何点，不显示分割掩膜建议。
不要按 Shift；窗口说明的大写 T/J/K 表示键名，实际按小写 t/j/k。

| 按键 | 点错时如何重做 |
|---|---|
| t | 清掉旧管底点，再左键点一次 |
| j | 清掉整条旧左边界的两点，再左键点两次 |
| k | 清掉整条旧右边界的两点，再左键点两次 |
| s | 保存当前图并进下一张；至少已有管底点 |
| n | 跳过当前图，本图未保存的点击不提交 |
| q / Esc | 退出当前命令，之前按 s 保存的图片保留 |

c 不清除几何点，当前没有逐点撤销或返回上一张的按键，所以保存前先检查。
底端不可辨认时用 n 跳过；边界被完全遮住时不猜测。
若只能确定管底，可按 t 点中心后直接 s，该图只用于管底误差，
不会用于完整槽边界/相对对中误差。两侧都可见时优先完整点五个点。

此处 j/k 对应原有伺服使用的 x=a*y+b 槽位边界；D415 A–K 边界不是图2中横向
白色横格板。横格板候选由 DeepLSD 单独记录，见第 10 步。
这里的人工点击独立于 SAM 建议，不能直接照抄模型输出作真值。
按 s 后几何坐标立即写入 manifest.json，标记 geometry_reviewed=true；
结束摘要的 saved_geometry 是本次保存张数，saved_masks=0 在此模式下正常。
如果边界只点了一个点，或两点的上下间距不足 10 px，窗口会显示红色提示并
停留在当前图，不提交修改。按对应的 j/k 清掉该条线再点两次。旧标注中的无效
边界会在回放中单独记为 geometry_error，不再改变检测的 accepted/rejected 状态。
再次执行默认跳过已审核的几何图片；需要修正时追加 --include-reviewed。

## 7. 离线对比与学习输出回放

先运行 shadow：

~~~bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --manifest learning_data/placement/manifest.json --split test --limit 1000 \
  --config config/wrist_only.yaml \
  --place-perception shadow --place-tube-backend unet \
  --place-grid-backend traditional --place-perception-device cpu \
  --place-wrist-model learning_models/placement/wrist_tube.onnx \
  --place-side-model learning_models/placement/side_tube.onnx \
  --place-min-confidence 0.8 --place-max-inference-ms 200 \
  --output results/placement_unet_shadow_test
~~~

再回放 learned，两条命令都不运动机械臂：

~~~bash
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --manifest learning_data/placement/manifest.json --split test --limit 1000 \
  --config config/wrist_only.yaml \
  --place-perception learned --place-tube-backend unet \
  --place-grid-backend traditional --place-perception-device cpu \
  --place-wrist-model learning_models/placement/wrist_tube.onnx \
  --place-side-model learning_models/placement/side_tube.onnx \
  --place-min-confidence 0.8 --place-max-inference-ms 200 \
  --output results/placement_unet_learned_test
~~~

limit 1000 覆盖本清单全部 68 张测试图，默认 limit 50 会少回放一部分。
每个输出目录包含 report.json 和逐帧叠加图，已有报告目录不覆盖；重复回放换新目录。
批量回放使用清单里的真实目标，不要把各次运行都强制成 C4。

查看摘要：

~~~bash
../.venv-tapir/bin/python - <<'PY'
import json
from pathlib import Path
for name in ("placement_unet_shadow_test", "placement_unet_learned_test"):
    report = json.loads((Path("results") / name / "report.json").read_text())
    print(name, "frames:", report["frames"], "accepted:", report["accepted"],
          "candidate_accepted:", report["candidate_accepted"])
    field = "candidate_error_metrics" if report["mode"] == "shadow" else "error_metrics"
    print(field, json.dumps(report[field], ensure_ascii=False, indent=2))
PY
~~~

shadow 的 accepted / error_metrics 是原检测结果，candidate_accepted /
candidate_error_metrics 才是学习候选。learned 的 error_metrics 是实际学习输出。
没有人工几何真值时误差字段为空，不能把准入率或传统/学习一致率当准确率。
误差只在被接受且有人工作真值的帧上统计，所以同时检查全部帧的拒绝率和拒绝原因。

重点查看管底、槽边界和 relative_alignment_error_px 的 median/P95，以及单帧
learned_perception 中的耗时、低置信度、身份与槽位编号拒绝。当前 D415 容差为
1.5 px、D435 为 3 px；学习测量误差需要明显小于相应容差，并在遮挡和反光样例
中保持正确身份。仅有较高 IoU 或 0.8 平均概率不足以改为实机 learned。
不满足时，先补审核少量失败类型的 train 图，用新目录训练和导出，再重做独立回放。

## 8. 现场准备与空架参考

关闭其他占用 can0、D435、D415 的程序，检查工作区和急停。
配置固定绑定腕部 D435 801212071416 和侧视 D415 211622069098。
不要交换相机角色或序列号。

如果 D415 或架子位置改变，关闭 GUI、清空目标架，再重新取得空架参考：

~~~bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6
../.venv-tapir/bin/python scripts/capture_d415_fixed_grid.py \
  --config config/wrist_only.yaml --box 2
~~~

这条命令只打开相机取图，不连接机械臂。预期输出 Saved 11 indexed A-K boundaries
及分割叠加图路径，查看 config/d415_fixed_grid_overlay.png 核对槽位线。
位置未变时直接使用已有参考；明显改变的视角还需补充对应视角的训练数据。
不要在回放旧图之前用新场景参考覆盖旧参考，先完成旧场景离线验证。

机械臂上电后激活 CAN：

~~~bash
cd /home/danny/Piper_Project/QuestArmTeleop
sudo ip link set can0 down 2>/dev/null || true
bash src/agx_arm_ros/scripts/can_activate.sh can0 1000000
ip -details link show can0
~~~

应显示 can0 为 UP，bitrate 1000000。断电重启过机械臂或夹爪时标定夹爪：

~~~bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6
../.venv-tapir/bin/python -m wrist_tube_sorter.calibrate_gripper \
  --can-port can0 --max-range-m 0.07
~~~

按脚本提示清空夹爪、手动完全捏合并输入 CALIBRATE，等待
Gripper open verification PASS。仅重启 GUI、没有硬件断电时可跳过这次标定。

## 9. 启动完整 GUI 命令

下面沿用当前 README 的 E3 → C4、速度、高度和重试参数，新增学习感知参数。
shadow 会实际执行原有抓放，同时记录学习候选；它不是离线模式或空运行。

~~~bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6
../.venv-tapir/bin/python -m gui.app \
  --config config/wrist_only.yaml \
  --window-width 1100 --window-height 1300 \
  --control-height 580 --log-height 150 \
  --box 1 --slot E3 --place-box 2 --place-slot C4 \
  --tracking-method tapir --tracking-min-fps 15 \
  --speed-percent 30 --observation-speed-percent 40 \
  --place-servo-speed-percent 10 \
  --servo-z 0.195 --servo-start-error-max-px 90 \
  --servo-max-steps 45 --servo-tolerance-px 4.5 \
  --servo-xy-step-mm 2 --servo-gripper-width-mm 13 \
  --grasp-descent-mm 16 --grasp-width-mm 6.5 --grasp-force-n 1.0 \
  --place-release-z 0.204 --side-place-servo \
  --side-place-servo-z 0.229 --side-place-tolerance-px 1.5 \
  --side-place-xy-tolerance-mm 0.25 --side-place-z-tolerance-mm 0.30 \
  --no-place-entry-projection --d415-grid-mode fixed \
  --auto-retry --max-retries 1 \
  --place-perception shadow --place-tube-backend unet \
  --place-grid-backend traditional --place-perception-device cpu \
  --place-wrist-model learning_models/placement/wrist_tube.onnx \
  --place-side-model learning_models/placement/side_tube.onnx \
  --place-min-confidence 0.8 --place-max-inference-ms 200
~~~

启动后点击“观察位”，核对双盒库存及源/目标选择，再点击“抓取-放置”。
E3 / C4 是当前标准任务示例，实际槽位以本次任务及界面选择为准。
查看 side_servo_*_diagnostics.json、腕部检测诊断及其中 learned_perception 的
候选接受/拒绝、差异和耗时，确认两路模型都在正常运行。

离线误差与现场 shadow 均通过后，退出 GUI，把上面完整命令唯一的感知模式
参数由 --place-perception shadow 改为 --place-perception learned，再执行。
这时学习管体进入控制测量，其余身份、槽位、稳定性、净空和释放检查保持生效。
运行中模型或几何失败会拒绝，不能依靠自动退回传统检测完成任务。

回到原检测时，可直接用 README 中的原始完整命令；也可删掉上面最后五行学习参数，
并去掉 --max-retries 1 后的末尾续行反斜杠。可省略 place-perception 或显式选择
traditional。不能保留模型/backend 等参数再只把模式改为 traditional，解析会拒绝。
结束先停止/等待任务结束，再关闭 GUI，等待相机和 CAN 释放，最后关闭硬件电源。

## 10. 可选：零标注 DeepLSD 格板线试验

这条离线命令现在就能运行，不依赖两路试管 ONNX：

~~~bash
cd /home/danny/Piper_Project/Project_No_Calibration/Test2_Wrist_Only/V1.6
../.venv-tapir/bin/python -m wrist_tube_sorter.placement_learning replay \
  --manifest learning_data/placement/manifest.json --split test --limit 1000 \
  --place-perception shadow --place-tube-backend traditional \
  --place-grid-backend deeplsd --place-grid-device cuda \
  --output results/placement_grid_shadow_test
~~~

蓝色为原始模型线段，黄色为通过槽位几何检查的边界，绿色为管底中心。
图2横向白色格板候选在诊断 grid_line_families_px.horizontal。
不要把红盖边缘、桌沿或原始候选线直接当成带槽位编号的分割线。

此前 68 图回放中传统接受 59 张，DeepLSD 候选仅 11 张通过完整几何检查；
这是准入统计而非准确率，当前 DeepLSD 只建议 shadow 研究。
初次实机升级继续使用 unet + traditional。

连续 SAM 视频传播也已支持，但现有伺服步骤截图不是连续视频，第一轮可跳过。
确有同相机、同 train 运行、间隔不超过 0.2 s 的带时间戳原始序列时，
再按 [详细说明](learned_placement.md) 的 propagate 格式处理，保留人工审核。

完整参数与方法说明见 [learned_placement.md](learned_placement.md)。
