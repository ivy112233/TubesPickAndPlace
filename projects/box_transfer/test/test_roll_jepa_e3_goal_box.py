"""D455 box fitting accepts only initial observations at prediction time."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("torch")
pytest.importorskip("torchvision")
PROJECT = Path(__file__).resolve().parents[1]
for directory in (PROJECT / "training", PROJECT / "src", PROJECT.parent, PROJECT.parents[1] / "pyAgxArm"):
    sys.path.insert(0, str(directory))

from roll_jepa.e3 import goal_box as g


def test_distinct_initial_positions_reconstruct_known_fixed_goal():
    x = np.array([[110, 130, 210, 230], [105, 135, 205, 235], [140, 180, 240, 280]])
    target = np.array([[190, 134, 292, 232], [190, 139, 292, 237], [190, 184, 292, 282]])
    p = g.fit(x, target)
    assert p["x1"] == 292 and p["shift_v"] == 3
    for boxes in g.predict([[118, 150, 218, 250]], p).values():
        np.testing.assert_allclose(boxes, [[190, 154, 292, 252]])
    with pytest.raises(ValueError):
        g.predict([[118, 380, 218, 480]], p)
    with pytest.raises(ValueError):
        g.fit(x[:2], target[:2])


def test_proxy_uses_only_table_edge_annotations(tmp_path):
    source = tmp_path/"track.csv"
    header = "video_index,x0,y0,x1_exclusive,y1_exclusive,mode\n"
    source.write_text(header+"0,100,105,198,202,initial\n")
    with pytest.raises(ValueError, match="Missing reference"):
        g.proxy(source)
    source.write_text(source.read_text()+"1,125,110,237,210,leading_edge\n"
                      "2,190,115,292,211,table_edge\n3,192,115,292,211,table_edge\n"
                      "4,216,155,309,250,color\n")
    np.testing.assert_equal(g.proxy(source), [191,115,292,211])
