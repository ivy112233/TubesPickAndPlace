"""Persistent logical inventory owned by the tube-sorter GUI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Mapping


ROWS = tuple("ABCDEFGHJK")
BOX_IDS = ("01", "02")
TUBE_PATTERN = re.compile(r"^(?:00[1-9]|0[1-9][0-9]|100)$")
SLOT_PATTERN = re.compile(r"^[A-HJK](?:[1-9]|10)$")
SCHEMA_VERSION = 2
# Occupancy is known even when the camera cannot read a tube identifier.
UNKNOWN_TUBE_ID = "UNKNOWN"
DEFAULT_INVENTORY_PATH = Path(__file__).resolve().parents[1] / "data/gui/inventory.json"


class InventoryError(RuntimeError):
    """Raised when persistent inventory is invalid or an operation is unsafe."""


def all_slot_names() -> tuple[str, ...]:
    """Return the canonical row-major A1..K10 slot sequence."""
    return tuple(f"{row}{column}" for row in ROWS for column in range(1, 11))


def normalize_box_id(value: str | int) -> str:
    """Normalize one of the two supported box identifiers."""
    text = str(value).strip()
    if text.isdigit():
        text = f"{int(text):02d}"
    if text not in BOX_IDS:
        raise InventoryError("盒子编号必须为 01 或 02")
    return text


def normalize_slot(value: str) -> str:
    """Normalize and validate an A1..K10 slot, excluding row I."""
    text = str(value).strip().upper()
    if SLOT_PATTERN.fullmatch(text) is None:
        raise InventoryError("位置编码必须为 A1-K10，且不包含 I 行")
    return text


def normalize_tube_id(value: str | int) -> str:
    """Normalize and validate a tube identifier in the range 001..100."""
    text = str(value).strip()
    if text.isdigit():
        text = f"{int(text):03d}"
    if TUBE_PATTERN.fullmatch(text) is None:
        raise InventoryError("试管编号必须为 001-100")
    return text


def tube_display_name(tube_id: str | None) -> str:
    """Return an operator label without presenting unknown IDs as empty."""
    if tube_id == UNKNOWN_TUBE_ID:
        return "编号未知"
    return tube_id if tube_id is not None else "无"


def initial_inventory() -> dict[str, object]:
    """Build the required first-run two-box inventory."""
    slots = all_slot_names()
    return {
        "version": SCHEMA_VERSION,
        "boxes": {
            "01": {slot: f"{index:03d}" for index, slot in enumerate(slots, 1)},
            "02": {slot: None for slot in slots},
        },
    }


class InventoryStore:
    """Load, validate, query, and atomically update rack inventory."""

    def __init__(self, path: str | Path = DEFAULT_INVENTORY_PATH) -> None:
        self.path = Path(path).expanduser()
        if not self.path.exists():
            payload = initial_inventory()
            self._validate(payload)
            self._write(payload)
        self._payload = self._read()

    def reload(self) -> None:
        """Reload inventory from disk and reject invalid external edits."""
        self._payload = self._read()

    def restore_initial(self) -> None:
        """Atomically restore the required factory inventory mapping."""
        payload = initial_inventory()
        self._validate(payload)
        self._write(payload)
        self._payload = payload

    def reconcile_occupancy(
        self,
        observed: Mapping[str, Mapping[str, bool]],
    ) -> dict[str, object]:
        """Atomically reconcile logical slots with verified visual occupancy.

        Occupancy always follows the complete current observation. Keep known
        IDs in unchanged slots and recover unambiguous transfers; ambiguous
        additions are occupied with UNKNOWN IDs rather than guessed numbers.
        """
        normalized_observed: dict[str, dict[str, bool]] = {}
        expected_slots = set(all_slot_names())
        try:
            observed_box_ids = {normalize_box_id(value) for value in observed}
        except (TypeError, InventoryError) as error:
            raise InventoryError("视觉库存必须包含盒子 01 和 02") from error
        if observed_box_ids != set(BOX_IDS) or len(observed) != len(BOX_IDS):
            raise InventoryError("视觉库存必须包含盒子 01 和 02")
        for raw_box_id, rack in observed.items():
            box_id = normalize_box_id(raw_box_id)
            if not isinstance(rack, Mapping) or set(rack) != expected_slots:
                raise InventoryError(
                    f"盒子 {box_id} 的视觉结果必须包含全部100个位置"
                )
            if any(type(value) is not bool for value in rack.values()):
                raise InventoryError("视觉占用结果必须为布尔值")
            normalized_observed[box_id] = dict(rack)

        self.reload()
        current = {
            box_id: dict(self._payload["boxes"][box_id]) for box_id in BOX_IDS
        }
        removed = []
        added = []
        for box_id in BOX_IDS:
            for slot in all_slot_names():
                logical_occupied = current[box_id][slot] is not None
                visual_occupied = normalized_observed[box_id][slot]
                if logical_occupied and not visual_occupied:
                    removed.append((box_id, slot, current[box_id][slot]))
                elif visual_occupied and not logical_occupied:
                    added.append((box_id, slot))
        if not removed and not added:
            return {
                "cleared": 0, "restored": 0, "unknown_added": 0,
                "unknown_total": sum(
                    value == UNKNOWN_TUBE_ID
                    for rack in current.values() for value in rack.values()
                ),
                "unknown_slots": [
                    f"{box_id}:{slot}"
                    for box_id, rack in current.items()
                    for slot, value in rack.items()
                    if value == UNKNOWN_TUBE_ID
                ],
                "unchanged": 200,
            }

        updated = {
            "version": SCHEMA_VERSION,
            "boxes": {box_id: dict(current[box_id]) for box_id in BOX_IDS},
        }
        # Unknown entries represent distinct tubes; count them individually
        # so they cannot make a many-to-one transfer appear unambiguous.
        displaced = [tube_id for _, _, tube_id in removed]
        for box_id, slot, _tube_id in removed:
            updated["boxes"][box_id][slot] = None

        restored = 0
        remaining_added = []
        slot_sequence = all_slot_names()
        home_ids = {
            slot: f"{index:03d}"
            for index, slot in enumerate(slot_sequence, 1)
        }
        for box_id, slot in added:
            home_id = home_ids.get(slot) if box_id == "01" else None
            if home_id is not None and home_id in displaced:
                updated["boxes"][box_id][slot] = home_id
                displaced.remove(home_id)
                restored += 1
            else:
                remaining_added.append((box_id, slot))
        if len(remaining_added) == 1 and len(displaced) == 1:
            box_id, slot = remaining_added.pop()
            updated["boxes"][box_id][slot] = displaced.pop()
            restored += 1
        for box_id, slot in remaining_added:
            updated["boxes"][box_id][slot] = UNKNOWN_TUBE_ID
        self._validate(updated)
        self._write(updated)
        self._payload = updated
        return {
            "cleared": len(removed),
            "restored": restored,
            "unknown_added": len(remaining_added),
            "unknown_total": sum(
                value == UNKNOWN_TUBE_ID
                for rack in updated["boxes"].values() for value in rack.values()
            ),
            "unknown_slots": [
                f"{box_id}:{slot}"
                for box_id, rack in updated["boxes"].items()
                for slot, value in rack.items()
                if value == UNKNOWN_TUBE_ID
            ],
            "unchanged": 200 - len(removed) - len(added),
        }

    def box(self, box_id: str | int) -> dict[str, str | None]:
        """Return a copy of one complete rack."""
        key = normalize_box_id(box_id)
        return dict(self._payload["boxes"][key])

    def tube_at(self, box_id: str | int, slot: str) -> str | None:
        """Return the tube at one position, or None when it is empty."""
        return self._payload["boxes"][normalize_box_id(box_id)][normalize_slot(slot)]

    def find_tube(self, tube_id: str | int) -> tuple[str, str] | None:
        """Return (box, slot) for a tube, or None when it is not recorded."""
        target = normalize_tube_id(tube_id)
        for box_id in BOX_IDS:
            for slot, current in self._payload["boxes"][box_id].items():
                if current == target:
                    return box_id, slot
        return None

    def validate_move(
        self,
        source_box: str | int,
        source_slot: str,
        target_box: str | int,
        target_slot: str,
    ) -> str:
        """Validate a logical transfer and return its tube identifier."""
        source_box_id = normalize_box_id(source_box)
        target_box_id = normalize_box_id(target_box)
        source_name = normalize_slot(source_slot)
        target_name = normalize_slot(target_slot)
        if (source_box_id, source_name) == (target_box_id, target_name):
            raise InventoryError("抓取目标和放置目标不能是同一位置")
        tube_id = self.tube_at(source_box_id, source_name)
        if tube_id is None:
            raise InventoryError(f"盒子 {source_box_id} 的 {source_name} 没有试管")
        occupied = self.tube_at(target_box_id, target_name)
        if occupied is not None:
            raise InventoryError(
                f"盒子 {target_box_id} 的 {target_name} 已有试管 "
                f"{tube_display_name(occupied)}"
            )
        return tube_id

    def commit_move(
        self,
        source_box: str | int,
        source_slot: str,
        target_box: str | int,
        target_slot: str,
        expected_tube_id: str | int | None = None,
    ) -> str:
        """Atomically commit one already-successful physical transfer."""
        self.reload()
        source_box_id = normalize_box_id(source_box)
        target_box_id = normalize_box_id(target_box)
        source_name = normalize_slot(source_slot)
        target_name = normalize_slot(target_slot)
        tube_id = self.validate_move(
            source_box_id, source_name, target_box_id, target_name
        )
        if expected_tube_id is not None:
            expected = (
                UNKNOWN_TUBE_ID if expected_tube_id == UNKNOWN_TUBE_ID
                else normalize_tube_id(expected_tube_id)
            )
            if tube_id != expected:
                raise InventoryError("执行期间源位置的试管编号发生变化，库存未更新")
        updated = {
            "version": SCHEMA_VERSION,
            "boxes": {
                box_id: dict(self._payload["boxes"][box_id]) for box_id in BOX_IDS
            },
        }
        updated["boxes"][source_box_id][source_name] = None
        updated["boxes"][target_box_id][target_name] = tube_id
        self._validate(updated)
        self._write(updated)
        self._payload = updated
        return tube_id

    def _read(self) -> dict[str, object]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise InventoryError(f"无法读取库存文件 {self.path}: {error}") from error
        self._validate(payload)
        # Version 1 uses the same known-ID/null layout and remains readable.
        # Upgrade on the next successful write; merely opening the GUI does
        # not change the stored occupancy.
        payload["version"] = SCHEMA_VERSION
        return payload

    @staticmethod
    def _validate(payload: Mapping[str, object]) -> None:
        if not isinstance(payload, Mapping) or payload.get("version") not in (
            1, SCHEMA_VERSION
        ):
            raise InventoryError("库存文件版本无效")
        boxes = payload.get("boxes")
        if not isinstance(boxes, Mapping) or set(boxes) != set(BOX_IDS):
            raise InventoryError("库存文件必须且只能包含盒子 01 和 02")
        expected_slots = set(all_slot_names())
        seen: set[str] = set()
        for box_id in BOX_IDS:
            rack = boxes[box_id]
            if not isinstance(rack, Mapping) or set(rack) != expected_slots:
                raise InventoryError(f"盒子 {box_id} 必须包含全部100个合法位置")
            for tube_id in rack.values():
                if tube_id is None:
                    continue
                if (
                    tube_id == UNKNOWN_TUBE_ID
                    and payload["version"] == SCHEMA_VERSION
                ):
                    continue
                normalized = normalize_tube_id(tube_id)
                if normalized != tube_id:
                    raise InventoryError(f"试管编号格式无效: {tube_id!r}")
                if tube_id in seen:
                    raise InventoryError(f"试管编号重复: {tube_id}")
                seen.add(tube_id)

    def _write(self, payload: Mapping[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=self.path.name + ".",
                suffix=".tmp",
                delete=False,
            ) as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
                temporary_path = Path(stream.name)
            os.replace(temporary_path, self.path)
        except OSError as error:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise InventoryError(f"无法保存库存文件 {self.path}: {error}") from error
