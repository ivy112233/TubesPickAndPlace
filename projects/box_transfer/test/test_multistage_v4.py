"""Regression tests for causal V4 vision, conditioning and transition history."""
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'training'))
from visual_subgoals import CHANNELS, STAGES, detect, features

REF = dict(coef_mm=[[300,380],[0,-1.5],[-1.5,0]],
           contact=dict(yz_mm=[233,124],quat=[0,0,0,1]))
MAPPING = {k:[[245,0],[0,0],[0,1]] for k in ('before_release','g1_exit','g2_ready')}


def sample():
    poses = np.tile([0.,233.,124.,40.],(90,1))
    boxes = np.tile([245.,200.,5.,1.],(90,1))
    boxes[:10] = 0.
    boxes[50:,0] -= np.arange(40)
    return poses,np.tile([0.,0.,0.,1.],(90,1)),boxes


def test_detect_clutter_and_missing():
    frame=np.zeros((480,640,3),np.uint8)
    cv2.rectangle(frame,(360,0),(454,96),(0,255,0),-1)
    assert detect(frame)[-1]==0
    cv2.rectangle(frame,(200,150),(289,249),(0,0,255),-1)
    np.testing.assert_allclose(detect(frame),[245,200,0,1],atol=.1)
    cv2.rectangle(frame,(100,320),(195,410),(0,255,255),-1)
    assert detect(frame)[-1]==0


@pytest.mark.parametrize('stage',STAGES)
def test_visual_inputs_are_causal_and_mask_missing(stage):
    p,q,b=sample()
    v=features(stage,p,q,b,[160,200],REF,MAPPING)
    assert v.shape==(90,len(CHANNELS))
    np.testing.assert_equal(v[:10,:7],0.)
    np.testing.assert_equal(v[:10,10:12],0.)
    np.testing.assert_equal(v[10,5:7],0.)
    np.testing.assert_allclose(v[15,10:12],0.)
    assert v[15,1] < 0 if stage=='push' else v[15,1]==0
    np.testing.assert_equal(v[:52],features(stage,p[:52],q[:52],b[:52],[160,200],REF,MAPPING))


def test_transition_no_future_sensor_leak():
    pytest.importorskip('torch')
    pytest.importorskip('h5py')
    from visual_transition_v4 import predict_scores, network
    cfg=dict(reference=REF,mapping=MAPPING)
    model=network().eval()
    p,q,b=sample()
    full=predict_scores(model,p,q,b,[160,200],cfg)
    short=predict_scores(model,p[:55],q[:55],b[:55],[160,200],cfg)
    np.testing.assert_allclose(full[:55],short,atol=1e-6)


def test_input_projection_preserves_original_push_when_initialized():
    torch=pytest.importorskip('torch')
    pytest.importorskip('h5py')
    from train_placement import GoalStateProjection
    from train_visual_subgoals import ExtendedState
    base=GoalStateProjection(torch.nn.Linear(7,512),2)
    new=ExtendedState(base,len(CHANNELS))
    x=torch.randn(8,9+len(CHANNELS))
    torch.testing.assert_close(new(x),base(x[:,:9]))
    new(x).sum().backward()
    assert new.visual.weight.grad.abs().sum()>0
