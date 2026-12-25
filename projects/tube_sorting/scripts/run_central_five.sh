#!/usr/bin/env bash
# Each pair runs in a fresh process. The original --execute stays interactive.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

pairs=("G4 E4" "F5 D5" "F6 E6" "G7 D7" "H7 E8")
observation=output/runs/central_grasp/20261214_163754_564884_box1_H8
reference=output/runs/central_placement/D9_tube_teach_20261213_200923/placement_reference.json
if [[ ${1:-} == --auto ]]; then
    shift
    clearance=()
    if [[ ${1:-} == --clearance-run && -n ${2:-} && ${2:-} != -* ]]; then
        clearance=(--clearance-run "$2")
        shift 2
    fi
    lift_options=()
    if [[ ${1:-} == --admittance ]]; then
        lift_options=(--admittance)
        shift
    fi
    if [[ ${1:-} == --tube-slot ]]; then
        lift_options+=(--tube-slot)
        shift
    fi
    if (( $# > 1 )) || [[ $# == 1 && $1 != --execute ]]; then
        echo '用法：--auto [--clearance-run 实测H3_D9目录] [--admittance] [--tube-slot] [--execute]' >&2
        exit 2
    fi
    trap 'exit 130' INT
    trap 'exit 143' TERM
    run_batch() {
        local i source_slot target_slot status
        for i in "${!pairs[@]}"; do
            read -r source_slot target_slot <<< "${pairs[i]}"
            printf '\n[%d/%d] 盒 1 %s → 盒 2 %s\n' "$((i + 1))" "${#pairs[@]}" "$source_slot" "$target_slot"
            ../../scripts/python.sh V4 scripts/run_central_insert.py \
                --from-grasp "$source_slot" "$target_slot" --base-forward-75mm \
                --observation-run "$observation" --reference "$reference" \
                --auto --rack-batch --press \
                "${clearance[@]}" "${lift_options[@]}" \
                "$@" </dev/null || {
                status=$?
                printf '第 %d 组 %s → %s 未完成，停止批次。核实现场状态，持管时不要重启。\n' \
                    "$((i + 1))" "$source_slot" "$target_slot" >&2
                exit "$status"
            }
        done
    }
    echo '预检五组标称路径，固定净空基准 25 mm。仅适用于同一固定工位、同规格试管。跨槽净空为估算值。'
    run_batch
    if [[ ${1:-} == --execute ]]; then
        echo '五组预检通过，开始全自动抓取、插管、松爪、抬升、按压和回撤。'
        run_batch --execute
        echo '五组自动指令与回撤确认均已完成。'
    else
        echo '五组离线预检通过，未启动实机。'
    fi
    exit 0
fi
if (( $# == 0 )); then
    printf '仅预览，不连接设备。五组顺序为\n'
    printf '  盒 1 → 盒 2   %s\n' "${pairs[@]}"
    printf '模式选择  --auto 离线预检，--auto --execute 全自动运行，单独 --execute 保留原交互流程。\n'
    exit 0
fi
if [[ $# != 1 || $1 != --execute || ! -t 0 ]]; then
    printf '请在交互终端运行 bash %s --execute\n' "$0" >&2
    exit 2
fi
trap 'exit 130' INT
trap 'exit 143' TERM
for i in "${!pairs[@]}"; do
    read -r source_slot target_slot <<< "${pairs[i]}"
    printf '\n[%d/%d] 盒 1 %s → 盒 2 %s，交互放置，不自动按压。\n' \
        "$((i + 1))" "${#pairs[@]}" "$source_slot" "$target_slot"
    ../../scripts/python.sh V4 scripts/run_central_insert.py \
        --from-grasp "$source_slot" "$target_slot" --base-forward-75mm \
        --observation-run "$observation" --reference "$reference" --execute || {
        status=$?
        printf '第 %d 组 %s → %s 未完成，停止后续测试。请先核实夹持和现场状态。\n' \
            "$((i + 1))" "$source_slot" "$target_slot" >&2
        exit "$status"
    }
done
printf '\n五组交互式抓取放置均已完成。\n'
