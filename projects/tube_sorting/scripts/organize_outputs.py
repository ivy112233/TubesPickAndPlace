#!/usr/bin/env python3
"""Prepare local tube-sorting output folders without relocating existing records."""

import json
from pathlib import Path


def prepare_outputs(root: Path) -> list[str]:
    """Create missing destination directories only. Never follow a linked destination."""
    created = []
    for parent, children in (("output", ("ppo", "visual_servo")),
                             ("experiments", ("ppo", "tests"))):
        base = root / parent
        if base.is_symlink():
            raise ValueError(f"输出目录不能使用符号链接 {base}")
        base.mkdir(exist_ok=True)
        for child in children:
            path = base / child
            if path.is_symlink():
                raise ValueError(f"输出目录不能使用符号链接 {path}")
            try:
                path.mkdir()
            except FileExistsError:
                if not path.is_dir():
                    raise
            else:
                created.append(str(path.relative_to(root)))
    return created


if __name__ == "__main__":
    folders = prepare_outputs(Path(__file__).resolve().parents[1])
    print(json.dumps({"created": folders, "moved": 0}, ensure_ascii=False))
