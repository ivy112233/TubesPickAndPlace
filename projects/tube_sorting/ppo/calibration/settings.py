"""Fixed optical, tool and policy conventions. No scenes or robot feedback."""
import json
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / "config/grid02.json"
GRID = json.loads(FILE.read_text())
HAND_EYE = FILE.parents[1] / GRID["handeye"]
GEOMETRY = FILE.parents[1] / GRID["geometry"]
