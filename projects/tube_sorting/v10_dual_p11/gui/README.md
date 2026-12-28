# V10.2 P9 试管分拣工作台

[首次停稳复拍、现场接管、分阶段实测与离线回放](../README.md)

若仍处于低位或持管状态，勿直接启动。现场人员按工位规程接管并确认已恢复至允许的空爪起点，关闭旧窗口，核对工作区净空、双架开盖、急停可用。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
../../scripts/python.sh V4 -B -m v10_dual_p9.gui --station
```

「抓取并持管回程」将实际抓取。原位新拍两组仅在复核达标后进入原闭爪流程。提离、回程和放置须分别核实。
