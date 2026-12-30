"""D455 reference and fusion, entirely offline. No model download, camera or CAN."""
import json
import shutil
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import pytest

from piperx_capture import __main__ as cli
from piperx_capture.d455_clean import clean, replace, review_masks, suspect_missing
from piperx_capture.d455_match import background_drift, dtw, register
from piperx_capture.d455_segment import prompts, segment
from piperx_capture.episode import aligned_views, export, model_rgb, read_rgb
from piperx_capture.recorded_mask import source_id
from piperx_capture.replay_control import play, State
from piperx_capture.replay_live import ArmPort
from piperx_capture.replay_plan import make_plan
from piperx_capture.replay_sim import fixture, simulate
from piperx_capture.signals import TOP, CAMERAS, HEIGHT, WIDTH


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("d455")
    q = np.tile([0.,.7,-.7,0.,0.,0.],(101,1))
    q[:,0] = .025*np.sin(np.arange(len(q))*.06)
    src = fixture(root/"source",(q,np.linspace(45.,60.,len(q)),np.full(len(q),-.34)))
    plan = make_plan(src,reference=True,speed=.5)
    report = simulate(plan,root/"reference")
    return src, root/"reference/raw.h5", plan, report


@pytest.fixture(scope="module")
def fusion(pair):
    source, ref, _, _ = pair
    dest = ref.parent.parent/"fused"
    report = clean(source,dest,reference=ref,fixture=True,movie=False)
    assert not report["review"]
    return dest/"cleaned.h5"


def test_reference_default_and_explicit_task_mode():
    assert not cli.parser().parse_args(["replay","--fixture"]).task_replay
    assert cli.parser().parse_args(["replay","--fixture","--task-replay"]).task_replay


def test_reference_captures_only_top_and_never_drives_gripper(pair):
    src,ref,plan,report = pair
    assert not plan.events and not plan.contact.any() and np.ptp(plan.gap)==0
    assert report["grip_writes"]==0 and list(report["frames"])==[TOP]
    with h5py.File(src) as f,h5py.File(ref) as r:
        assert r.attrs["capture_kind"]=="d455_reference"
        assert r["replay"].attrs["recording_id"]==source_id(f)
        assert len(r[TOP]["robot"])>len(f[TOP]["robot"])
        assert "mask" not in r[TOP] and set(CAMERAS).intersection(r)=={TOP}
        assert list(dict(aligned_views(r,r["time_ns"][:])))==[TOP]
        assert (r["replay"][TOP][:,1]==-1).all()
        assert (r["replay/ticks"]["grip_begin_ns"]==-1).all()
    with pytest.raises(RuntimeError,match="不允许写入"):
        ArmPort(None,None,SimpleNamespace(reference=True)).gripper(45,1)


@pytest.mark.parametrize("gap,force", [(56.8,0.),(55.,-.25)])
def test_reference_stops_on_gripper_change(pair,gap,force):
    plan = pair[2]
    port = SimpleNamespace(now=lambda:0,read=lambda:State(plan.q[0],gap,force,0),
                           wait_until=lambda t:None)
    with pytest.raises(ValueError,match="空爪"):
        play(plan,port,[])


def test_clean_changes_only_supported_pixels(pair,fusion):
    src,ref,_,_ = pair
    with h5py.File(src) as raw,h5py.File(fusion) as c,h5py.File(ref) as r:
        idx = c["reference_index"][:]
        assert np.all(np.diff(idx)>=0) and len(idx)==len(raw[TOP]["time_ns"])
        assert c["pose_error_px"][:].max()<1
        for i in (0,len(idx)//2,len(idx)-1):
            orig = read_rgb(raw[TOP],i)
            alpha = c["alpha"][i]
            protected = c["protected"][i]>0
            assert protected.any() and (alpha==255).any()
            assert not alpha[protected].any()
            assert np.array_equal(orig[alpha==0],c["rgb"][i][alpha==0])
            ref_rgb = read_rgb(r[TOP],idx[i])
            inside = alpha==255
            err = lambda im:np.mean(np.abs(ref_rgb[inside].astype(float)-im[inside]))
            assert err(c["rgb"][i])<err(orig)*.1


def test_export_keeps_original_timeline_robot_force_and_other_views(pair,fusion,tmp_path):
    src = pair[0]
    a = export(src,tmp_path/"control.h5")
    b = export(src,tmp_path/"clean.h5",clean_d455=fusion)
    with h5py.File(a) as x,h5py.File(b) as y,h5py.File(fusion) as c:
        assert json.loads(y.attrs["parameters"])["clean_d455"]
        def same(name,ds):
            if isinstance(ds,h5py.Dataset) and name!="observations/images/"+TOP:
                assert np.array_equal(ds[:],y[name][:]),name
        x.visititems(same)
        key = "observations/images/"+TOP
        assert not np.array_equal(x[key][:],y[key][:])
        for i,j in enumerate(y["alignment/frame_index"][:,CAMERAS.index(TOP)]):
            assert np.array_equal(model_rgb(TOP,c["rgb"][j],clean_d455=True),y[key][i])


@pytest.mark.parametrize("fault",["static_test","review","time","recording_id","complete"])
def test_unsafe_or_unrelated_clean_file_cannot_be_published(pair,fusion,tmp_path,fault):
    path=shutil.copy(fusion,tmp_path/"bad.h5")
    with h5py.File(path,"r+") as c:
        if fault=="time":
            c["time_ns"][0]+=1
        elif fault=="review":
            c["review_reason"][0]=b"registration"
        else:
            c.attrs[fault]={"static_test":True,"recording_id":"other","complete":False}[fault]
    dest=tmp_path/"out.h5"
    with pytest.raises(ValueError):
        export(pair[0],dest,clean_d455=path)
    assert not dest.exists()


@pytest.mark.parametrize("fault",["recording_id","outcome","grip","frame","geometry","sim"])
def test_reject_invalid_reference(pair,tmp_path,fault):
    src,ref,_,_=pair
    path=shutil.copy(ref,tmp_path/"bad.h5")
    with h5py.File(path,"r+") as r:
        if fault=="recording_id":
            r["replay"].attrs[fault]="other"
        elif fault=="outcome":
            r.attrs[fault]="interrupted"
        elif fault=="grip":
            r["replay/ticks"][0,"grip_begin_ns"]=0
        elif fault=="frame":
            r["replay"][TOP][5,0]=999
        elif fault=="sim":
            r.attrs["sim"]=False
        else:
            cfg=json.loads(r.attrs["calibration"])
            cfg["T_camera_base"][0][3]+=.005
            r.attrs["calibration"]=json.dumps(cfg)
    with pytest.raises(ValueError):
        clean(src,tmp_path/"dest",reference=path,fixture=True,movie=False)


def test_dtw_stays_on_correct_pass_and_rejects_disconnected_progress():
    src=np.zeros((5,7,2))
    src[:,:,0]=np.array([0,4,8,4,0])[:,None]
    ref=np.repeat(src,2,axis=0)
    t=np.arange(5)*120_000_000
    progress=np.repeat(t,2)
    ix=dtw(src,ref,t,progress)
    assert np.array_equal(ix//2,np.arange(5))
    with pytest.raises(ValueError):
        dtw(src,ref,t,progress+1_000_000_000)
    with pytest.raises(ValueError):
        dtw(src,ref,t,progress[::-1])


def test_registration_corrects_known_local_translation_and_reports_camera_shift():
    rgb=np.random.default_rng(72).integers(0,255,(HEIGHT,WIDTH,3),dtype="u1")
    pts=np.tile([300.,240.],(7,1))
    mask=np.zeros((HEIGHT,WIDTH),"u1")
    def shifted(x,y):
        return cv2.warpAffine(rgb,np.float32([[1,0,x],[0,1,y]]),(WIDTH,HEIGHT))
    moved,shift,support=register(rgb,shifted(2,-1),pts,pts+[2,-1],mask)
    assert support>=5 and np.allclose(shift,[2,-1],atol=.15)
    assert np.abs(moved[220:260,280:320].astype(float)-rgb[220:260,280:320]).mean()<12
    assert 4.5<background_drift(rgb,shifted(4,3),mask)<5.5
    assert background_drift(rgb,rgb,mask+255) is None


def test_protection_always_wins_and_empty_mask_warning():
    original=np.zeros((HEIGHT,WIDTH,3),"u1")
    hand=np.zeros((HEIGHT,WIDTH),"u1")
    hand[40:120,40:120]=255
    original[hand>0]=[215,136,94]
    bg=np.zeros_like(original)
    protected=np.zeros_like(hand)
    protected[70:90,70:90]=255
    prior=np.full_like(hand,255)
    result,alpha,conflict=replace(original,bg,hand,prior,protected)
    assert conflict>.03 and (alpha[protected>0]==0).all()
    assert np.array_equal(result[protected>0],original[protected>0])
    assert suspect_missing(original,bg,prior,protected)
    assert not suspect_missing(original,bg,prior,hand)


def test_prompt_identity_range_and_bidirectional_segment(pair,tmp_path):
    torch=pytest.importorskip("torch")
    src=pair[0]
    with h5py.File(src) as raw:
        job=dict(recording_id=source_id(raw),points={"hand":{"3":[[11,10,1],[21,20,0]]}})
        with pytest.raises(ValueError):
            prompts(dict(job,recording_id="other"),raw,2,6)
        with pytest.raises(ValueError):
            prompts(job,raw,4,6)
    calls=[]
    class Predictor:
        def init_state(self,**kwargs):
            return {}
        def reset_state(self,state):
            pass
        def add_new_points_or_box(self,**kwargs):
            assert kwargs["frame_idx"]==1 and kwargs["labels"].tolist()==[1,0]
        def propagate_in_video(self,state,start_frame_idx,reverse):
            calls.append(reverse)
            x=torch.full((1,1,HEIGHT,WIDTH),-5.)
            x[0,0,10,11]=6
            for i in (range(start_frame_idx,-1,-1) if reverse else range(start_frame_idx,4)):
                yield i,[1],x
    path=segment(src,job,tmp_path/"seg.h5",lo=2,hi=6,device="cpu",model=Predictor())
    assert calls==[False,True]
    with h5py.File(path) as f:
        assert f.attrs["complete"] and f["hand"][:].sum()==4*255
    assert review_masks(src,path,tmp_path/"review.mp4")== (4,4)
    with pytest.raises(FileExistsError):
        review_masks(src,path,tmp_path/"review.mp4")
    report=clean(src,tmp_path/"test",still=0,masks=path,movie=False)
    assert report["static_test"] and report["frames"]==4
    with pytest.raises(ValueError,match="静止"):
        export(src,tmp_path/"out.h5",clean_d455=tmp_path/"test/cleaned.h5")
