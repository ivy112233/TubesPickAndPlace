---
name: code-write
description: 在 TubesPickAndPlace 中编写新功能、脚本或修改现有代码时，按项目约定处理运行日志、终端输出和 GUI 日志。涉及 print、logger、日志落盘或子进程输出时使用。仅规划目录或分析历史运行结果时无需使用。
---

# 代码编写规范

## 一、日志输出规范

**先分清输出由谁读取。** 面向操作员的进度、关键参数、警告和错误统一走项目 logger。新增业务日志不用 `print()`，不自行拼接时间、行号、等级或色码。

- **单管分拣**（视觉伺服和 PPO）复用 `tube_sorting.common.terminal_logging.get_logger(__name__)`。视觉伺服完整循环沿用 `log_phase(logger, number)` 和既有 Phase 0–11，跳过的阶段不重排，失败或取消时不输出成功阶段。其他流程使用自己的阶段名。
- **整盒搬运**在入口通过 `common.diagnostics.configure_logging("tube_box_transfer")` 配置项目命名空间。包内模块使用 `logging.getLogger(__name__)`，独立脚本使用入口返回的 logger 或该命名空间下的子 logger。不要改根 logger 或重复添加处理器。
- **格式**沿用 `projects/common/diagnostics/terminal_logging.py` 的 `LOG_FORMAT`。如封装日志函数，使用合适的 `stacklevel` 指向实际调用行。终端颜色由公共格式器控制，GUI、复制文本和 `console.log` 使用 `plain_text()` 去除 ANSI 色码。已捕获标准输出时，避免把同一条日志再次写入同一文件。

```text
2026-12-25 14:30:00 | observation2_cycle.py [130] | INFO | Phase 2: 前往放置粗位置
```

| 等级 | 使用场景 |
| --- | --- |
| DEBUG | 参数、误差、反馈和耗时。高频数据按需采样，完整逐帧数据写入该次运行的结构化记录 |
| INFO | 任务开始、运行目录、模型版本、关键阶段、结果及需操作员确认的事项 |
| WARNING | 可恢复的异常、重试、降级或跳过步骤，说明后续行为 |
| ERROR | 阶段失败、任务中止或保持状态未确认。记录失败阶段、原因和已确认的设备状态。异常处理块内需保留堆栈时使用 `logger.exception(...)` |

记录关键点时写清对象、目标值、实测值及单位。区分指令已发送、反馈已确认、实物结果已验证。清理或保存失败时保留首个故障，不将未验证的抓放写成成功。

**保留程序间的输出约定。** 修改前检查读取方。CLI 的 JSON、交互确认、标准输出中的路径和控制信号保持原有格式、通道和刷新时机。例如 `ppo/gui.py` 按原文解析 `ppo/deploy.py` 输出的运行路径、`GRID02_READY`、`[准备]` 与 `[工作站停止]`。这些行不能直接添加日志前缀。需要分流时先核对 GUI 是否合并了 stdout 和 stderr。不要批量替换第三方代码或已有日志适配器中的 `print`。

修改后用离线测试或模拟输出核对实际调用行、等级、重复输出、纯文本落盘及 GUI 消息解析。单管项目可参考 `test/test_terminal_logging.py` 和 `ppo/test_gui.py`。
