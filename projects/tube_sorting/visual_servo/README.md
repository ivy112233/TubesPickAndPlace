# 视觉伺服

从 `projects/tube_sorting/` 运行 `./scripts/run_visual_servo.sh`。默认打开模拟界面，跟踪方式为 LK 光流。两套方法的运行条件见 [操作指南](../START_HERE.md)。

默认界面使用模拟后端。扫码阶段可用键盘输入测试编号并按 Enter。选择 TAPIR 时需另备检查点，实机准备见[操作指南](../START_HERE.md#视觉伺服)。

## 从界面到抓放

| 代码 | 职责 |
| --- | --- |
| [interface/cycle_gui.py](interface/cycle_gui.py) | 选孔、设置跟踪方式、显示进度 |
| [interface/cycle_controller.py](interface/cycle_controller.py) | 单次与连续任务、扫码、库存和重试 |
| [workflow/observation2_cycle.py](workflow/observation2_cycle.py) | 先定位放置孔，再观察源架，完成抓取和转运 |
| [workflow/grasp_only.py](workflow/grasp_only.py) | 跟踪接近、测量管口偏差和抓取对准 |
| [workflow/grasp_servo.py](workflow/grasp_servo.py) | 根据反馈执行抓取修正 |
| [workflow/placement_servo.py](workflow/placement_servo.py) | 放置对准、响应检查和收敛判定 |
| [workflow/servo_control.py](workflow/servo_control.py) | PD 控制与反馈响应 |

中央码单管任务使用 [中央码操作说明](../docs/central_auto.md) 中的脚本。双观察位流程的操作细节见 [扫码、库存与重试](../docs/gui_episodes.md)。

## 开发和验证

视觉伺服控制流程在本目录维护。标定、相机、驱动、运动学、工位参数和数据记录见 [共用模块](../common/README.md)。从 `tube_sorting.visual_servo` 导入本目录的模块。不要将本目录加入 PYTHONPATH 后再次导入同一模块。

以下用例位于原工作站的 `test/` 目录，窗口测试需要图形会话。仅有 Git 仓库时可先运行 `../../scripts/python.sh V4 -m pytest -q ppo/test_entrypoints.py`，其中也覆盖视觉伺服入口。

```bash
../../scripts/python.sh V4 -m pytest -q test/test_cycle_gui.py test/test_grasp_pd_servo.py
```
