"""Read-only trace of the relative-TCP ACT used as the base for the residual experiments.
Run with the project's ACT training environment and PYTHONPATH from training/README.md.
"""
import hashlib
import json
from pathlib import Path
import torch
from placement_matrix import BASE, REL_ACT
from relative_tcp import add_relative_chunks
from train_placement import act_inputs, load_checkpoint, make_batch, read_trial

torch.set_num_threads(2)
torch.manual_seed(42)
model, stats, ck = load_checkpoint(REL_ACT/"best.pt")
assert ck["action_representation"]=="relative_tcp" and "goal_uv_mean" not in stats
episode=read_trial(BASE/"episodes"/"episode_0.hdf5")
add_relative_chunks(episode,50)
ticks=[0,500,1080,1251]
b=make_batch({1:episode},[(1,t) for t in ticks],"act")
q,im=act_inputs(b,stats)
action=(b["action"]-stats["action_mean"])/stats["action_std"]
trace=dict(checkpoint=str((REL_ACT/"best.pt").relative_to(BASE.parent)),
           sha256=hashlib.sha256((REL_ACT/"best.pt").read_bytes()).hexdigest(),
           step=ck["step"],config=ck["config"],input_size_wh=ck["input_size_wh"],
           fps=ck["fps"],parameters=sum(p.numel() for p in model.parameters()),
           trial=1,ticks=ticks,training={},inference={})
net=model.model
hooks=[]
for name in ["encoder","latent_proj","latent_out_proj","input_proj","input_proj_robot_state",
             "transformer.encoder","transformer","action_head","is_pad_head"]:
    def record(module, inputs, out, name=name):
        trace[mode].setdefault(name,[]).append([list(inputs[0].shape),list(out.shape)])
        if mode=="inference" and name=="latent_out_proj":
            assert not inputs[0].count_nonzero()
        if name=="transformer":
            captured["stack"]=out.detach()
        if name=="action_head":
            assert torch.equal(inputs[0],captured["stack"][0])
    hooks.append(net.get_submodule(name).register_forward_hook(record))
mode="training"
captured={}
model.train()
loss=model(q,im,action,b['pad'])
loss['loss'].backward()
decoder=net.transformer.decoder
grads=[float(layer.linear1.weight.grad.norm()) for layer in decoder.layers]
assert grads[0]>0 and not any(grads[1:])
assert net.is_pad_head.weight.grad is None
trace.update(decoder_ffn_gradient_norm=grads, pad_head_gradient=None)
mode="inference"
model.eval()
with torch.no_grad():
    predicted=model(q,im)
    assert not trace["inference"].get("encoder")
    assert list(predicted.shape)==[4,50,7]
    for h in hooks: h.remove()
    trace["stack_shape"]=list(captured["stack"].shape)
    trace["action_head_uses_first"]=True
    trace["inference_z_zero"]=True
    layers=decoder.layers
    try:
        decoder.layers=layers[:1]
        reduced=model(q,im)
    finally:
        decoder.layers=layers
    trace["max_abs_action_change_after_skipping_layers_2_to_7"]=float((predicted-reduced).abs().max())
    assert torch.equal(predicted,reduced)
print(json.dumps({k:trace[k] for k in list(trace)[-6:]}))
Path(__file__).with_name('verification.json').write_text(json.dumps(trace,indent=2))
