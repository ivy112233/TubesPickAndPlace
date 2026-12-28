# Repository Guidelines

## Project Structure & Module Organization

- `visual_servo/` owns the visual servo GUI and controllers. `ppo/` owns Grid02 inference and deployment. Both use `common/` for tube-specific hardware, calibration, vision, motion, and settings.
- Import modules directly from `tube_sorting.common` and `tube_sorting.visual_servo`. Use real source directories without symlinks. Keep both directories in the source fingerprint. The separate `projects/common/` package serves multiple projects.
- `scripts/` contains operator-facing entry points and offline diagnostics. Calibration and diagnostic helpers have their own subdirectories and READMEs.
- `config/` stores YAML/JSON run profiles. `data/` and `datasets/` hold calibration inputs, geometry, captured frames, and experiment corpora; treat them as provenance-sensitive evidence.
- `test/` contains pytest tests and fixtures. New live runs go under `output/ppo/` or `output/visual_servo/`. Use `experiments/ppo/` and `experiments/tests/` for offline work. Preserve historical records and their paths.

## Build, Test, and Development Commands

From this directory, install the package and test extras with:

```bash
python3 -m pip install -e '.[test]'
```

Run the offline suite with `python3 -m pytest test -q` (or `../../scripts/python.sh V4 -m pytest test -q` when using the project TAPIR environment). The console entry points are `piper-v4` and `piper-v4-gui`; equivalent script entry points live under `scripts/`. Commands such as `python3 scripts/run_slot_approach.py <slot>` can move the Piper arm, so use simulation, `--observe-only`, or an approved hardware procedure before running them.

## Coding Style & Naming Conventions

Use Python 3.10+ with four-space indentation, PEP 8 spacing, and type hints for public interfaces. Name modules, functions, and variables in `snake_case`; classes and exceptions in `PascalCase`; constants in `UPPER_SNAKE_CASE`. Keep geometry units explicit in names and serialized fields (for example, `_m`, `_mm`, or `_rad`). No repository formatter or linter is configured; keep changes readable and run the relevant pytest tests.

## Testing Guidelines

Name tests `test_<behavior>.py` and test functions `test_<expected_outcome>`. Add focused tests beside the affected subsystem, using fixtures and simulated hardware rather than live devices. Optional Torch/ONNX, GUI, camera, or robot tests may skip when dependencies or hardware are unavailable. Record the exact command and any skipped tests in the change summary.

## Commit & Pull Request Guidelines

Use short, imperative, lower-case commit subjects consistent with history, such as `update placement workflow` or `add ... snapshot`. Pull requests should explain behavior changes, list validation commands and results, identify any hardware interaction, and link relevant issues or run evidence. Include screenshots or report paths for visual/diagnostic changes, and avoid committing generated `output/` artifacts unless they are the intended evidence.

## Hardware and Data Safety

Preserve calibration and run provenance. Prefer new timestamped output directories; do not overwrite captured images, accepted calibration JSON, or prior reports. Review the active profile and device-lock requirements before connecting a camera or CAN-controlled arm.

## Implementation Principles

### Creative problem solving
- 鼓励主动思考、探索创新方案，而非机械执行用户的字面要求。
- 可以主动发现潜在问题、提出改进建议和更优的实现思路。
- 不局限于最简单的方案，应综合考虑效果、可靠性、复杂度和长期价值。
- 允许采用创新性设计、算法或技术方案，只要能够合理解释其优势。
- 鼓励对关键假设进行深入分析，必要时通过小规模实验验证想法。
- 不因追求简洁而牺牲实际效果、技术质量或有价值的创新。
- 区分探索与实施：可以大胆探索不同方案，但应审慎引入实际复杂度。

### Implementation quality
- 优先实现用户的核心目标，同时保持代码质量、可维护性和可靠性。
- 遵循 KISS 和 YAGNI 原则，但不将其作为限制创新或必要设计的绝对规则。
- 优先复用已有工具与代码，必要时允许引入能够明显改善效果的新方法。
- 复杂设计应由实际需求、技术约束或明确收益驱动。
- 不为假设中的问题提前构建大量抽象、兼容层或辅助机制。
- 当更复杂的方案具有明确优势时，可以采用，但应确保复杂度与收益相匹配。

### Evaluation boundaries
- 允许主动分析效果、识别风险，并开展对当前任务有实际价值的评估。
- 不主动构建与当前目标无直接关系的评测框架、Benchmark 或评分系统。
- 不为了体现严谨性而增加大量评测指标、判定条件或评估流程。
- 不凭空添加准确率阈值、成功率阈值、置信度阈值或评分门控。
- 阈值和判定规则应来源于实际需求、可靠依据或必要的技术约束。
- 如果关键阈值不可缺少但尚未定义，应优先参考已有标准，必要时向用户确认。
- 不为尚未证实的问题增加复杂的异常判定逻辑或多层条件分支。
- 评估的目的是支持技术决策和验证实际效果，而不是建立额外的评估体系。

### Testing and verification
- 保持严谨性，确保实现具有必要的正确性、可靠性和安全性。
- 鼓励进行能够发现实际问题或验证关键假设的测试与实验。
- 根据修改规模、技术风险和任务重要性决定验证深度。
- 优先运行与当前修改直接相关的测试，必要时允许扩大验证范围。
- 不为了简单改动构建完整的测试基础设施。
- 不主动添加与当前目标无关的压力测试、性能测评或覆盖率检查。
- 避免重复开展没有新信息价值的测试或实验。
- 不因追求测试数量、覆盖率或形式上的完整性而偏离主要任务。
- 测试发现实际问题时，应深入分析并解决，而不是为了减少测试而忽略问题。

### Scope and autonomy
- 始终围绕用户的实际目标开展工作，但允许主动探索有价值的改进方向。
- 对能够直接改善核心目标的优化，可以自主分析并合理实施。
- 对明显超出当前任务范围的扩展，应先提出建议，而不是直接实施。
- 不擅自将局部任务扩大为全项目重构或独立的系统工程。
- 不因为某项技术或工具可用，就主动引入与任务无关的功能。
- 在不影响核心目标的前提下，保留合理的技术决策自主权。
- 遇到不确定性时，优先独立分析；仅在关键决策会显著影响结果时请求确认。

### Execution and completion
- 优先解决实际问题，允许充分思考，但避免无必要的实现和验证工作。
- 根据任务复杂度合理分配分析、实现、实验和验证的投入。
- 不因已有方案能够运行就忽略明显的关键缺陷或改进机会。
- 也不因存在进一步优化空间就无限延长任务。
- 当核心目标完成、必要验证通过且不存在已知关键问题时，可以交付结果。
- 可简要说明有价值的后续优化方向，但不自动启动额外工程。

### General rules
- 鼓励创新、深入思考和主动解决问题。
- 保持技术严谨性，但不将严谨性等同于更多测试、阈值和判定机制。
- 每项新增工程复杂度都应具有明确目的或合理收益。
- 不限制必要的探索，而是避免缺乏依据的实现扩张。
- 在创新性、正确性、可靠性和工程简洁性之间保持合理平衡。