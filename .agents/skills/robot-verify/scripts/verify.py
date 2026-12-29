"""Plan targeted offline pytest runs. Only named regression tests are executable."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


A = "projects/tube_sorting"
B = "projects/box_transfer"
TRAIN = "box-training"
TRAIN_PYTHON = Path.home() / "miniforge3/envs/umi_blackwell/bin/python"
VERSIONS = ("p13", "p14", "p15", "p17")
# Fixed test files and nodes only. Never pass a changed path to pytest.
SUITES = {
    "tube-binding": (A, "test/test_can_binding.py"),
    "grid02": (A, "ppo/test_weights.py ppo/test_entrypoints.py"),
    "geometry": (A, "ppo/test_live_geometry.py ppo/test_grip_median.py"),
    "servo": (A, "test/test_inner_rim.py test/test_placement_servo.py test/test_cycle_episode_state.py"),
    "barcode": (A, "test/test_barcode_scan.py"),
    "central": (A, "test/test_central_grip.py test/test_central_insert.py test/test_transport.py"),
    "outputs": (A, "ppo/test_output_layout.py test/test_cycle_episode_state.py"),
    "logging": (A, "test/test_terminal_logging.py ppo/test_telemetry.py"),
    "gui": (A, "ppo/test_gui.py::test_gui_entry_uses_ppo "
               "ppo/test_gui.py::test_selected_slots_pass_to_runner_without_operator_input "
               "ppo/test_gui.py::test_missing_press_never_reports_completion "
               "ppo/test_gui.py::test_grid02_prepares_before_allowing_one_explicit_selection "
               "test/test_cycle_gui.py::test_insertion_confirmation_accepts_only_current_prompt"),
    "v5": (A, "v5_dual/tests/test_policy.py v5_dual/tests/test_cycle.py"),
    "p13": (A, "v10_dual_p13/tests/test_p13.py"),
    "p14": (A, "v10_dual_p14/tests/test_p14.py"),
    "p15": (A, "v10_dual_p15/tests/test_p15.py"),
    "p17": (A, "v10_dual_p17/tests/test_p17.py v10_dual_p17/gui/tests/test_contracts.py"),
    "box-place": (B, "test/test_placement_validation.py test/test_baseline_trials.py"),
    "box-pick": (B, "test/test_pick_validation.py"),
    "box-stop": (B, "test/test_expert_stop.py test/test_can_connection_binding.py test/test_validation_can_binding.py"),
    "box-cycle": (B, "test/test_box_cycle.py"),
    "box-multistage": (B, "test/test_multistage_live.py"),
    "box-contact": (TRAIN, "test/test_pick_contact.py"),
    "roll-jepa": (B, "test/test_roll_jepa_validation.py "
                     "test/test_e2_route.py::test_release_paths_and_exclusive_checksum "
                     "test/test_e2_route.py::test_unknown_release_fails_before_file_access "
                     "test/test_e2_route.py::test_validation_client_handles_only_16_step_roll_history"),
    "roll-worker": (TRAIN, "test/test_e2_route.py::test_worker_checks_release_before_warmup"),
    "e3": (TRAIN, "test/test_roll_jepa_e3_eval.py test/test_roll_jepa_e3_live.py "
                  "test/test_roll_jepa_e3_goal_box.py test/test_roll_jepa_e3_phase.py test/test_roll_jepa_e3_train.py"),
    "e4": (TRAIN, "test/test_roll_jepa_e4_eval.py test/test_roll_jepa_e4_features.py "
                  "test/test_roll_jepa_e4_live.py test/test_roll_jepa_e4_tracker.py"),
    "station": (".", "scripts/test_record_real.py"),
}

# A match selects a starting point, not a coverage guarantee. Multiple matches combine.
RULES = (
    (r"^projects/common/diagnostics/", "logging outputs gui box-place box-pick"),
    (r"^projects/common/(geometry|kinematics|trajectory)/", "geometry central box-place box-pick"),
    (r"^scripts/(test_record_real|record_real|station_capture)\.py$", "station box-stop"),
    (r"^projects/tube_sorting/.*(can_binding|piper_driver|can_adapters)", "tube-binding box-stop station"),
    (r"^projects/tube_sorting/(ppo/|config/grid02\.json|scripts/run_ppo)", "grid02"),
    (r"^projects/tube_sorting/(ppo/(?!weights/|test_weights)|config/grid02|common/(calibration|hardware|vision)/)", "geometry"),
    (r"^projects/tube_sorting/.*(barcode|scan_and_register)", "barcode servo"),
    (r"^projects/tube_sorting/(visual_servo/|common/vision/|scripts/run_observation2_cycle)", "servo"),
    (r"^projects/tube_sorting/(.*/)?(test_)?(central_|run_central_|transport\.)", "central geometry"),
    (r"^projects/tube_sorting/(common/recording/|.*(cycle_store|output_layout|organize_outputs))", "outputs"),
    (r"^projects/tube_sorting/.*(terminal_logging|telemetry)", "logging"),
    (r"^projects/tube_sorting/ppo/(deploy|grid_station|gui|review|test_gui)\.py$", "outputs gui"),
    (r"^projects/tube_sorting/(ppo/.*gui|visual_servo/interface/|scripts/run_(visual_servo|ppo))", "gui"),
    (r"^projects/tube_sorting/v5_dual/", "v5"),
    *((rf"^projects/tube_sorting/v10_dual_{version}(/|$)", version) for version in VERSIONS),
    (r"^projects/box_transfer/test/conftest.py$", "box-stop box-cycle box-place box-pick"),
    (r"^projects/box_transfer/.*(placement|baseline_|place_on_table|fixture_pick)", "box-place"),
    (r"^projects/box_transfer/.*(validate_pick|pick_validation|pick_contact|policy/pick\.)", "box-pick"),
    (r"^projects/box_transfer/.*(can_binding|piper_can|can_connection|expert_stop)", "box-stop"),
    (r"^projects/box_transfer/(box-arm|.*(diagnostics|policy/live|policy/act_trace|act_actions)\.py)", "box-place box-pick"),
    (r"^projects/box_transfer/.*(roll_jepa|policy/release_switch|test_e2_|placement_inference_worker)", "roll-jepa roll-worker"),
    (r"^projects/box_transfer/.*roll_jepa[/_]e3[/_]", "e3"),
    (r"^projects/box_transfer/.*roll_jepa[/_]e4[/_]", "e4"),
    (r"^projects/box_transfer/.*box_cycle", "box-cycle box-stop"),
    (r"^projects/box_transfer/.*multistage", "box-multistage box-place"),
    (r"^projects/box_transfer/.*pick_contact", "box-contact"),
)


def changed_files() -> list[str]:
    """Index, working tree and non-ignored new files. Keep both sides of renames."""
    paths = set()
    for args in (["diff", "--cached", "--name-only", "--no-renames"],
                 ["diff", "--name-only", "--no-renames"],
                 ["ls-files", "--others", "--exclude-standard"]):
        data = subprocess.check_output(["git", *args, "-z"])
        paths.update(os.fsdecode(item) for item in data.split(b"\0") if item)
    return sorted(paths)


def select(paths: list[str], selected: set[str]) -> list[str]:
    unmatched = []
    for value in paths:
        path = str(Path(value))
        matches = {suite for pattern, names in RULES if re.search(pattern, path)
                   for suite in names.split()}
        if not matches:
            unmatched.append(value)
        selected.update(matches)
    return unmatched


def check_manifests(version: str, run: bool) -> None:
    """Check packaged bytes, including the separate GUI manifest. Never update them."""
    root = Path(A) / f"v10_dual_{version}"
    for base in (root, root / "gui"):
        manifest = base / "SHA256SUMS"
        print(f"[sha256] {manifest}", flush=True)
        if not run:
            continue
        if root.is_symlink() or base.is_symlink() or manifest.is_symlink():
            raise ValueError(f"拒绝链接目录或清单 {manifest}")
        rows = manifest.read_text(encoding="utf-8").splitlines()
        if not rows:
            raise ValueError(f"空清单 {manifest}")
        for row in rows:
            digest, name = row.split(None, 1)
            target = base / name
            if (Path(name).is_absolute() or ".." in Path(name).parts or target.is_symlink()
                    or not target.resolve().is_relative_to(base.resolve()) or not target.is_file()):
                raise ValueError(f"无效清单路径 {target}")
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"清单不匹配 {target}")


def verify(project: str, tests: list[str], run: bool) -> int:
    cwd = B if project == TRAIN else project
    python = TRAIN_PYTHON if project == TRAIN else Path.cwd() / ".venv/bin/python"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="")
    prefix = ["./scripts/python.sh", "V4"] if cwd == A else [str(python)]
    if cwd != A:
        env["PYTHONPATH"] = os.pathsep.join(str(Path.cwd() / p) for p in
                                            (B + "/src", "projects", "pyAgxArm"))
    missing = [t for t in tests if not (Path(cwd) / t.split("::")[0]).is_file()]
    if missing:
        print(f"缺少测试 {missing}", file=sys.stderr)
    if not python.is_file():
        print(f"缺少解释器 {python}", file=sys.stderr)
        return 2
    available = [t for t in tests if t not in missing]
    if not available:
        return 2
    command = prefix + ["-B", "-m", "pytest", "-q", "-rs", "--tb=short",
                        "-p", "no:cacheprovider", *available]
    # python.sh enters tube_sorting itself. B and workstation tests use separate processes.
    workdir = "." if cwd == A else cwd
    print(f"[cwd={workdir}] {shlex.join(command)}", flush=True)
    if not run:
        return 2 if missing else 0
    try:
        code = subprocess.run(command, cwd=workdir, env=env, check=False).returncode
    except OSError as exc:
        print(f"启动失败 {exc}", file=sys.stderr)
        return 2
    if code == 2:  # Interrupted pytest or failed collection.
        raise SystemExit(2)
    return 2 if missing and code == 0 else code


def main() -> int:
    cli = argparse.ArgumentParser(description="默认只列计划。--run 仅运行预选的离线测试")
    cli.add_argument("--suite", action="append", default=[], choices=SUITES, help="可重复指定检查组")
    cli.add_argument("--path", action="append", default=[], help="仓库相对文件路径，可重复")
    cli.add_argument("--changed", action="store_true", help="读取本地 Git 改动，包含未跟踪且未忽略的文件")
    cli.add_argument("--run", action="store_true", help="执行已选择的离线测试")
    cli.add_argument("--list", action="store_true", help="列出固定测试入口后退出")
    args = cli.parse_args()
    if args.list:
        for name, (folder, tests) in SUITES.items():
            print(f"{name} [{folder}] {tests}")
        return 0
    if not (Path("scripts/python.sh").is_file() and Path(A).is_dir() and Path(B).is_dir()):
        cli.error("请从 TubesPickAndPlace 仓库根目录运行")
    suites = set(args.suite)
    paths = args.path + (changed_files() if args.changed else [])
    unmatched = select(paths, suites)
    if unmatched:
        print(f"未匹配 {len(unmatched)} 个文件，需另行核对：{unmatched[:8]}", file=sys.stderr)
    if not suites:
        cli.error("没有匹配项，请用 --list 查看可选检查组")
    print("执行" if args.run else "仅计划", ", ".join(sorted(suites)), flush=True)
    results = []
    for version in sorted(suites.intersection(VERSIONS)):
        try:
            check_manifests(version, args.run)
        except (ValueError, OSError) as exc:
            print(f"{exc}，已停止本轮。可单独选择不依赖该包的检查组。", file=sys.stderr)
            return 1
    for project in (A, B, TRAIN, "."):
        tests = [t for name, (folder, items) in SUITES.items()
                 if project == folder and name in suites for t in items.split()]
        if tests:
            status = verify(project, list(dict.fromkeys(tests)), args.run)
            if status < 0:
                return 2
            results.append(status)
    if any(results):
        return 1 if 1 in results else 2
    return 2 if unmatched else 0


if __name__ == "__main__":
    raise SystemExit(main())
