# V10.2 P5 试管分拣工作台

[查看现场操作、存档回放与自动闭爪条件](../README.md)

先按现场规程确认已从上次停机状态恢复，确认空爪起点、相机、夹爪和急停。启动前关闭旧会话。实机模式需要现场操作员确认，存档模式不会连接设备。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
../../scripts/python.sh V4 -B -m v10_dual_p5.gui --station
```

P5 只改直腕抓取的双帧复核。双帧确认后会自动进入工位闭爪流程。若夹持或净空存疑，按现场规程接管。
