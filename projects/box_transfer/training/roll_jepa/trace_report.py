"""生成白桌放盒、取盒十条留出示范的离线交互回放。无需连接设备。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from .metrics import _ensemble, _ticks, score
from .prepare import manifest, sha256


def trace(task, row, episode, predictions):
    """Compute the same metrics and signed errors as the offline comparison."""
    times = episode["time_ns"].numpy()
    truth = episode["y"].numpy()
    qpos = episode["qpos"].numpy()
    expert = truth[:, 0, 6]
    opened, closed = np.flatnonzero(np.diff(expert > .070)) + 1
    event, endpoint = _ticks(task, row, times, closed)
    marks = {"松爪" if task == "place" else "闭爪": int(event), "推送结束": int(endpoint)}
    marks["收爪" if task == "place" else "张爪"] = int(closed if task == "place" else opened)
    result = dict(task=task, trial=row["trial"], event=int(event),
                  marks=dict(sorted(marks.items(), key=lambda item: item[1])),
                  seconds=((times - times[0]) * 1e-9).round(6).tolist(),
                  expert=(expert.astype(float) * 1000).round(3).tolist())
    for name, pred in predictions.items():
        pred = pred[:, :16]
        metrics = score(task, row, times, truth, pred, qpos)
        signed = _ensemble((pred - truth)[:, :, [0, 1, 2, 6]])
        result[name] = dict(distance=(1000 * np.linalg.norm(signed[:, :3], axis=1)).round(4).tolist(),
                            width=(1000 * (expert + signed[:, 3])).round(3).tolist(),
                            mean=metrics["ensemble_xyz_mm"], raw8=metrics["xyz8_mm"],
                            delay=metrics["jaw_delay_frames"])
    return result


def held_out(run):
    for task in ("place", "pick"):
        _, rows, held = manifest(task)
        cache = run / "cache" / task
        records = json.loads((cache / "manifest.json").read_text())["episodes"]
        for row in rows:
            trial = row["trial"]
            if trial not in held:
                continue
            path = cache / f"{trial:02d}.pt"
            if sha256(path) != records[trial - 1]["cache_sha256"]:
                raise ValueError(f"Cache hash mismatch: {path}")
            episode = torch.load(path, map_location="cpu", weights_only=True)
            filename = f"{trial:02d}.npy"
            pred = dict(act=np.load(run / "act" / task / filename, allow_pickle=False),
                        roll=np.load(run / task / "roll_42/predictions" / filename, allow_pickle=False))
            yield trace(task, row, episode, pred)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>白桌抓放 · 离线轨迹回放</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px 3vw;max-width:1160px;color:#173047;background:#f3f6f8;
font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header,nav,.bar{display:flex;align-items:center;flex-wrap:wrap;gap:8px}header{justify-content:space-between}
h1{font-size:clamp(22px,4vw,30px);margin:0}p{margin:7px 0 15px;color:#486274}
section{background:white;padding:16px 2vw;border:1px solid #d9e3ea;border-radius:14px;margin:12px 0}
button,select{font:inherit;padding:5px 12px;border:1px solid #c2d2db;border-radius:7px;
background:white;color:inherit;cursor:pointer}button:hover,select:hover{border-color:#1d736e}
select{font-weight:600;color:#145c60;border-color:#7fadaa}
#play{min-width:72px;font-weight:600;color:white;background:#145c60}
input{accent-color:#177e75;flex:1 1 120px;min-width:95px}output{min-width:158px;text-align:right}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px}
th,td{border-bottom:1px solid #e2eaef;padding:5px 8px}th:first-child{text-align:left}
thead{color:#496375}small,footer{font-size:13px;color:#506a7b}
canvas{display:block;width:100%;height:205px;cursor:crosshair;touch-action:pan-y}
#events{display:flex;gap:6px;flex-wrap:wrap}#events button{font-size:14px}
@media(max-width:620px){th,td{padding:5px 3px;font-size:12px}body{padding-top:14px}
canvas{height:186px}output{font-size:13px;min-width:135px}#play{min-width:56px;padding:4px 6px}}
</style>
<header><h1>白桌抓放 · 离线轨迹回放</h1><select id="trial" aria-label="留出轨迹"></select></header>
<p>两种策略都读取专家轨迹记录的观测。模型命令不反馈到下一帧，回放不能说明真机成功率。</p>
<section>
<nav><button id="play">播放</button><input id="frame" type="range" min="0" step="1" aria-label="观测帧">
<output id="clock"></output></nav>
<nav style="margin:12px 0"><div id="events"></div><button id="zoom">局部放大</button></nav>
<table><thead><tr><th>策略</th><th>当前开度<br>mm</th><th>当前位置误差<br>mm</th><th>全程均值<br>mm</th>
<th>前 8 步均值<br>mm</th><th>夹爪时差<br>帧</th></tr></thead><tbody id="values"></tbody></table>
<canvas id="position" aria-label="末端 XYZ 距离误差"></canvas>
<canvas id="gripper" aria-label="夹爪开度命令"></canvas>
<small>在图上点选时刻，或用滑块逐帧查看。虚线标记专家事件。开度显示原始集成结果，未裁剪到设备范围。</small>
</section>
<footer>两任务各用 45 条训练、5 条留出。此处展示种子 42 的 Roll-JEPA 和原相对 TCP ACT，
不含 50 条全量重训模型。两者的输入特征和训练配置有差异。<br>
每秒 30 帧。曲线和全程均值采用两模型各自前 16 步的时间加权集成。位置误差是末端命令与专家指令的三维欧氏距离。
前 8 步均值直接统计该轨迹所有有效预测，未集成。<br>
夹爪时差比较放盒松爪或取盒闭爪时刻，正数为晚，负数为早。模型开度连续 3 帧越过 70 mm 才计入。
放盒松爪标线取示范阶段起点，可能与开度指令变化相差一帧。</footer>
<script>
"use strict";
const trials=__TRACES__, get=id=>document.getElementById(id);
const select=get('trial'), frame=get('frame'), play=get('play'), zoom=get('zoom');
const colors={roll:'#047f72',act:'#b4521c',expert:'#364a70'};
let d, k, lo, hi, timer;
trials.forEach((t,i)=>select.add(new Option((t.task==='place'?'白桌放盒':'白桌取盒')+' · 试次 '+String(t.trial).padStart(2,'0'),i)));
function stop(){clearInterval(timer);timer=null;play.textContent='播放'}
function windowAt(local){
  lo=local?Math.max(0,k-60):0; hi=local?Math.min(d.seconds.length-1,k+60):d.seconds.length-1;
  frame.min=lo;frame.max=hi;zoom.textContent=local?'查看全程':'局部放大';
}
function seek(i){stop();const local=lo>0||hi<d.seconds.length-1;k=i;windowAt(local);render()}
function choose(){
  stop();d=trials[select.selectedIndex];k=d.event;windowAt(false);
  const el=get('events');el.replaceChildren();
  for(const [name,i] of Object.entries(d.marks)){
    const b=document.createElement('button');b.textContent=name+' '+d.seconds[i].toFixed(2)+' s';
    b.onclick=()=>seek(i);el.append(b);
  }
  render()
}
function draw(id,title,data){
  const canvas=get(id),w=canvas.clientWidth,h=canvas.clientHeight,s=window.devicePixelRatio||1;
  canvas.width=w*s;canvas.height=h*s;
  const ctx=canvas.getContext('2d');ctx.scale(s,s);ctx.font='12px system-ui';
  const x=i=>42+(w-63)*(i-lo)/(hi-lo);
  const vals=Object.values(data).flatMap(arr=>arr.slice(lo,hi+1)), max=Math.max(...vals);
  const gap=id==='gripper'?25:Math.max(.1,Math.ceil(max*2.5)/10);
  const a=id==='gripper'?Math.floor(Math.min(0,...vals)/gap)*gap:0;
  const b=Math.max(id==='gripper'?100:gap,Math.ceil(max/gap)*gap);
  const y=v=>h-25-(h-72)*(v-a)/(b-a);
  function line(x1,y1,x2,y2,color){ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke()}
  ctx.fillStyle='#173047';ctx.fillText(title+'  /  mm',3,19);
  ctx.textAlign='right';ctx.fillStyle='#4c6574';
  for(let v=a;v<=b+1e-6;v+=gap){line(42,y(v),w-21,y(v),'#e3ebef');ctx.fillText(+v.toFixed(1),36,y(v)+4)}
  ctx.textAlign='center';const n=w<480?3:6;
  for(let j=0;j<=n;j++){const i=Math.round(lo+(hi-lo)*j/n);ctx.fillText(d.seconds[i].toFixed(1)+'s',x(i),h-6)}
  for(const [name,i] of Object.entries(d.marks)){
    if(i<lo||i>hi)continue;
    ctx.setLineDash([3,4]);line(x(i),37,x(i),h-25,'#94a2ad');ctx.setLineDash([]);
    ctx.fillText(name,x(i),33)
  }
  for(const [key,arr] of Object.entries(data)){
    ctx.strokeStyle=colors[key];ctx.lineWidth=key==='roll'?2:1.5;ctx.beginPath();
    for(let i=lo;i<=hi;i++)ctx.lineTo(x(i),y(arr[i]));ctx.stroke();
  }
  ctx.lineWidth=1;line(x(k),37,x(k),h-25,'#24384b');
  for(const [name,arr] of Object.entries(data)){
    ctx.fillStyle=colors[name];ctx.beginPath();ctx.arc(x(k),y(arr[k]),3,0,Math.PI*2);ctx.fill()
  }
  canvas.onclick=e=>{stop();k=Math.max(lo,Math.min(hi,Math.round(lo+(e.offsetX-42)*(hi-lo)/(w-63))));render()}
}
function render(){
  frame.value=k;get('clock').textContent=d.seconds[k].toFixed(2)+' s · 第 '+(k+1)+' 帧';
  const row=(key,name,width,cells)=>'<tr><th style="color:'+colors[key]+'">● '+name+
    '</th><td>'+[width.toFixed(2),...cells].join('</td><td>')+'</td></tr>';
  function model(key,name){
    const m=d[key],delay=m.delay===null?'未检出':(m.delay>0?'+':'')+m.delay;
    return row(key,name,m.width[k],[m.distance[k].toFixed(3),m.mean.toFixed(3),m.raw8.toFixed(3),delay])
  }
  get('values').innerHTML=row('expert','专家',d.expert[k],['—','—','—','—'])+model('act','ACT')+model('roll','Roll-JEPA');
  draw('position','末端位置误差',{act:d.act.distance,roll:d.roll.distance});
  draw('gripper','夹爪开度命令',{expert:d.expert,act:d.act.width,roll:d.roll.width})
}
play.onclick=()=>{
  if(timer)return stop();
  if(k===hi)k=lo;
  play.textContent='暂停';const start=performance.now(),first=k;
  timer=setInterval(()=>{k=Math.min(hi,first+Math.floor((performance.now()-start)*.03));render();if(k===hi)stop()},1000/30)
};
zoom.onclick=()=>{stop();windowAt(lo===0&&hi===d.seconds.length-1);render()};
frame.oninput=()=>{stop();k=+frame.value;render()};select.onchange=choose;window.onresize=render;choose();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="含缓存、ACT 与 roll_42 预测的实验目录")
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    data = list(held_out(args.run))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    dest = args.run / "report/replay.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(PAGE.replace("__TRACES__", payload), encoding="utf-8")
    logger.info("离线回放已生成，共 %d 条留出轨迹，路径 %s", len(data), dest)


if __name__ == "__main__":
    main()
