# V10.2 P0 直腕抓取

与 v10_dual 并列安装。使用原版六份权重和工位联锁。现场只使用 [分阶段工作台](gui/README.md)，终端文件回放命令不启动硬件。P0 尚无真机动作验证。

从 projects/tube_sorting 运行下列离线命令。

```bash
../../scripts/python.sh V4 -B -m v10_dual_p0 check
../../scripts/python.sh V4 -B -m v10_dual_p0 replay --record output/ppo/v10_dual/20261227_142148_116257_v10_gui/20261227_142223_985477_AF5_BE4_pick
../../scripts/python.sh V4 -B experiments/ppo/20261227_1441_v102_p0/checks/replay_p0.py
```

第一条核对模型，第二条生成按原历史逐帧回放的 JSON。第三条需要该工位的旧记录，核对照片、留一结果、末端几何和记录的各段指令，只在实验目录新建诊断输出。不把原订单的下一张图当作新动作产生的效果。新订单请替换第二条的目录。正式的旧版目录与启动方式均保留。
