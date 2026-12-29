"""Render switchable D455 box coordinates on unmodified demonstration frames in HTML."""
import argparse
import base64
import csv
import json
from pathlib import Path

import cv2
import h5py

from common.diagnostics import configure_logging
from ..prepare import PROJECT, manifest


def frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, im = cap.read()
    if not ok or im.shape != (480,640,3):
        raise ValueError("Missing 640 × 480 D455 image")
    ok, data = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise ValueError("Could not encode preview")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def load(root):
    source, rows, held = manifest("pick")
    with (root / "per_trial.csv").open() as stream:
        records = [row for row in csv.DictReader(stream) if row["method"] == "fixed_edge"]
    if [int(r["trial"]) for r in records] != held:
        raise ValueError("Unexpected evaluation set")
    items = []
    for r in records:
        trial = int(r["trial"])
        row = rows[trial - 1]
        path = PROJECT / "datasets/pick_from_table" / row["source"] / "global_d455.mp4"
        with h5py.File(source / "episodes" / row["hdf5"]) as f:
            idx = int(f["video_indices/global_d455"][row["stage_ticks"]["open_for_grasp"]])
        cap = cv2.VideoCapture(str(path))
        try:
            pair = [frame(cap, i) for i in (0, idx)]
        finally:
            cap.release()
        item = dict(trial=trial, frames=pair, index=idx)
        for name in ("first","predicted","proxy"):
            item[name] = [float(r[f"{name}_{key}"]) for key in ("x0","y0","x1_exclusive","y1_exclusive")]
        items.append(item)
    return items


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>D455 反推目标框 · 五条留出记录</title>
<style>
body{margin:auto;padding:4vw;max-width:1320px;background:#f6f7f4;color:#163643;font:16px/1.65 system-ui}
h1{font-size:clamp(22px,3vw,35px);line-height:1.3;margin:.3em 0}
small{font-size:14px;letter-spacing:1px;color:#526674}
nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin:18px 0}
button{border-radius:8px;padding:7px 17px;border:1px solid #ccd9da;background:white;color:#244958;cursor:pointer;font-size:16px}
button[aria-pressed=true]{background:#12465b;color:white}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px}
figure{margin:0;background:white;border:1px solid #dae1df;border-radius:12px;overflow:hidden}
svg{display:block;width:100%} figcaption{padding:10px 17px}
label{cursor:pointer} input{accent-color:#19455a} .key{display:inline-block;width:24px;vertical-align:middle;margin:0 6px}
#readout{background:white;padding:12px 17px;margin:14px 0;border-radius:10px}
</style><body>
<small>白桌取盒　/　D455　/　640 × 480　/　仅作离线诊断</small>
<h1>反推前就可以确定期望盒位</h1>
用首帧盒心的纵坐标和训练示范的外缘位置生成黄色目标框。两张图的黄色框完全相同。
<nav id="trials">留出记录</nav>
<nav id="options">
<label><input id="first" type="checkbox" checked><i class="key" style="border-top:4px solid #02ab8d"></i>起始盒位</label>
<label><input id="predicted" type="checkbox" checked><i class="key" style="border-top:4px dashed #f0ab00"></i>预先生成的停止框</label>
<label><input id="proxy" type="checkbox" checked><i class="key" style="border-top:4px solid #108bcc"></i>事后参考框</label></nav>
<main><figure><div id="before"></div><figcaption>① 反推前 · 只用这一帧确定目标</figcaption></figure>
<figure><div id="after"></div><figcaption id="caption"></figcaption></figure></main>
<div id="readout"></div>
推理时用稳定的初始检测代替示范首帧。停止框固定，实际盒外缘需要另行跟踪。右图来自同一示范撤手后的画面，仅用于核对位置。蓝框为离线跟踪估计，未参与该条的目标生成。此页未运行任何控制策略。
<script>
const rows=DATA_HERE, el=id=>document.getElementById(id)
let chosen=0
function picture(d,k){
 let text='<svg viewBox="0 0 640 480"><image width="640" height="480" href="'+d.frames[k]+'"/>'
 for(const key of [k?'proxy':'first','predicted']){
  if(!el(key).checked)continue
  const [x,y,r,b]=d[key],color={first:'#15ffb5',predicted:'#ffda19',proxy:'#2abaff'}[key]
  for(const [c,w] of [['#092232',4],[color,2.5]]){
   text+='<rect x="'+x+'" y="'+y+'" width="'+(r-x)+'" height="'+(b-y)+'" fill="none" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+(key==='predicted'?'9 5':'none')+'"/>'
  }
 }
 return text+'</svg>'
}
function draw(){
 const d=rows[chosen]
 document.querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',i===chosen))
 el('before').innerHTML=picture(d,0)
 el('after').innerHTML=picture(d,1)
 el('caption').textContent='② 反推后 · 第 '+d.index+' 帧核对盒外缘'
 el('readout').textContent='目标框 ['+d.predicted.join(', ')+']　·　预测右边界 '+d.predicted[2]+' px　·　参考右边界 '+d.proxy[2]+' px　·　差值 '+(d.predicted[2]-d.proxy[2])+' px'
}
rows.forEach((d,i)=>{const b=document.createElement('button');b.textContent=String(d.trial).padStart(2,'0');b.onclick=()=>{chosen=i;draw()};el('trials').append(b)})
el('options').onchange=draw; draw()
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run / "goal_box"
    logger = configure_logging("tube_box_transfer", color=False)
    items = load(root)
    with (root / "viewer.html").open("x") as f:
        f.write(PAGE.replace("DATA_HERE", json.dumps(items, separators=(",", ":"))))
    logger.info("D455 viewer | %d held-out trials | %s", len(items), root)


if __name__ == "__main__":
    main()
