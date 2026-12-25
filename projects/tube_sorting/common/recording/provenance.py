"""Content fingerprints for the software and selected offline input artifacts."""

from functools import lru_cache
import hashlib
from pathlib import Path

from tube_sorting.common.source_tree import source_files


@lru_cache(maxsize=128)
def _digest(path, size, modified_ns):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def file_identity(path):
    if path is None:
        return {"configured": False}
    path = Path(path).resolve()
    if not path.is_file():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    return {"path": str(path), "size_bytes": stat.st_size,
            "sha256": _digest(str(path), stat.st_size, stat.st_mtime_ns)}


def provenance(config):
    source = Path(__file__).resolve().parents[2]
    code = {str(p.relative_to(source)): file_identity(p)["sha256"]
            for p in sorted(source_files())}
    inputs = {}
    for section, key in [("grasp", "center_model"), ("tracking", "checkpoint_path"),
                         ("observation", "keypoint_model"), ("observation", "rack_geometry_path"),
                         ("pressing", "tool_profile_path")]:
        path = config.path(config[section][key])
        inputs[f"{section}.{key}"] = file_identity(path)
        if path is not None and path.suffix == ".onnx":
            inputs[f"{section}.{key}.metadata"] = file_identity(path.with_suffix(".json"))
    return {"python_sources": code, "inputs": inputs}
