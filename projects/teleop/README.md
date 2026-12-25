# Quest USB 遥操 Piper X 与三路 RGB 录像

右手柄 **A** 开始遥操和三路录像，**B** 停止遥操并保存视频。**默认在按 B 后约 0.5 秒请求机械臂回零**，操作前确认回零路径畅通。三台相机默认录制 640×480、30 FPS 的 H.264 MP4。

[工作站首页](../../README.md) · [Quest 首次部署](README_official_zh_CN.md) · [策略桥接](src/piper_policy_bridge/README.md)

以下步骤适用于已构建的 ROS 2 Humble 工作站。首次部署需先安装依赖并在 `projects/teleop/` 下构建工作区，生成 `install/setup.bash`。本机使用 Miniforge 的 `vt` 环境，其他机器按实际安装路径调整。

## 1. 准备设备和终端

给 Piper X 上电，接好 CAN、Quest USB 数据线和三台相机。退出占用机械臂或相机的分拣、搬运、示教和录制程序，确认急停可用，工具与当前配置一致（TCP 偏移 132.5 mm，夹爪最大开度 90 mm）。在新 Bash 终端依次执行，后续步骤沿用同一终端。

```bash
cd projects/teleop  # 从仓库根目录进入 ROS 工作区
source /opt/ros/humble/setup.bash
source install/setup.bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate vt

ros2 run oculus_reader check_quest_usb.sh
rs-enumerate-devices -s
ip -details link show can0
```

- **Quest**：戴上头显，允许 USB 调试。检查脚本应显示 `Quest USB ADB is ready`。若提示缺少应用，在本目录执行 `adb -d install src/oculus_reader/APK/teleop-debug.apk`，然后重新检查。
- **相机**：核对下表三组型号和序列号都已出现。
- **CAN**：确认连接 Piper X 的 `can0` 已 `UP`，波特率为 `1000000`。若尚未配置，且已确认只有这一只 CAN 适配器，执行 `bash src/agx_arm_ros/scripts/can_activate.sh can0 1000000`，再检查接口状态。

| 相机 | 默认选择 | ROS 图像话题 |
| --- | --- | --- |
| 腕部 D435 | 型号及序列号 `801212071416` | `/camera/wrist_camera/color/image_raw` |
| 侧面 D415 | 型号及序列号 `211622069098` | `/camera/side_camera/color/image_raw` |
| 全局 D455 | 型号及序列号 `324422300699` | `/camera/global_camera/color/image_raw` |

## 2. 启动实机遥操和三台相机

执行以下命令会启动真实机械臂驱动。每次运行使用独立目录，同一次运行中可多次按 A/B 分段录像。

```bash
record_dir="$PWD/recordings/quest_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$record_dir"
echo "$record_dir"
ros2 launch oculus_reader teleop_single_piper_usb_realsense_record.launch.py \
  video_output_dir:="$record_dir"
```

等待腕部、侧面和全局相机各自报告 `RealSense Node Is Up!`，以及三个录像节点各自报告 `RealSense recorder ready`。保持启动终端打开。若希望 B 只结束本段遥操和录像，可在上面的启动命令末尾追加 `auto_home_on_stop:=false`。

## 3. 用右手柄开始和停止一段录像

1. **开始**。保持右手柄平稳，点按一次 **A**。终端显示“开始遥操作，已锁定当前 TCP 参考”后，移动右手柄即可控制机械臂。三路录像节点会在各自收到首帧时打印 `Writing video to`，确认出现 `d435_`、`d415_`、`d455_` 三个文件名。若提示手柄位姿过期或尚未收到 TCP 反馈，等跟踪和反馈恢复后重新点按 A。
2. **操控**。缓慢移动或转动右手柄，右食指扳机控制夹爪，扣下闭合、松开张开。需要重新选取舒适的手柄参考位时，在遥操过程中点按右摇杆 **RJ**。
3. **停止并保存**。点按一次 **B**。三路录像器分别结束文件并打印 `Saved ... frames to ...`。默认会随后请求回零，保持回零路径畅通。若要录下一段，等回零完成后再次点按 A。
4. **结束测试**。最后一段出现三条 `Saved`，且回零动作完成后，在启动终端按 **Ctrl+C** 退出。在同一终端执行 `ls -lh "$record_dir"/*.mp4` 查看录像。

每段有三份独立视频，文件名含相机型号和该路首帧到达的本地时间，三者的时间戳可能略有差异。录像日志中的 `timestamp-fill frames` 是重复补帧数，`New frames per complete video second` 是每个完整视频秒实际写入的新帧数。

## 配置与构建

切换到低分辨率时，在启动命令末尾追加 `color_profile:=424x240x30`。更换相机时可通过 `d435_serial_no`、`d415_serial_no`、`d455_serial_no` 覆盖默认序列号。Fast DDS 图像传输使用 16 MiB 共享内存段，已设置的 DDS 配置文件优先。

本机工作区已经构建。首次部署或修改 launch 后，可在工作区根目录加载 `/opt/ros/humble/setup.bash`，执行 `colcon build --symlink-install`，然后从第 1 步加载环境。

## 项目来源

本目录由 TubesPickAndPlace 统一管理，迁入版本为 [QuestArmTeleoperation 的 97e04ac](https://github.com/ivy112233/QuestArmTeleoperation/tree/97e04ac241d5cef9b30f53f60178ac6f5690b3f1)。Quest 首次安装和依赖配置见[中文说明](README_official_zh_CN.md)或[英文说明](README_official.md)。

## 搬运盒子任务采集

从仓库根目录启动 P5 持盒交接与任务采集的入口是 `projects/box_transfer/box-arm collect place_on_table`。该任务使用腕部 D435-1 与全局 D455，B 结束本条示范。操作步骤和每个数据文件的含义见[盒子任务采集说明](../box_transfer/docs/demonstrations.md)。
