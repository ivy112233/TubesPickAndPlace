"""Build a portable, self-contained D455 viewer from the E4 fixed-input replay."""
import argparse
from base64 import b64encode
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np

from common.diagnostics import configure_logging
from .live import MODELS, PROJECT, WINDOWS, fixed

LIMIT = 10_000_000
CLIPS = (("place", "reversal", 2), ("pick", "push_out", 3), ("pick", "stalled", 5))


def read_csv(path, with_model=False):
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["task"], int(row["tick"]))
            if with_model:
                key += (row["model"],)
            if key in rows:
                raise ValueError(f"Duplicate {key} in {path}")
            rows[key] = row
    return rows


def observation(row):
    def box(label):
        return [float(row[f"{label}_{edge}"]) for edge in ("x0", "y0", "x1", "y1")]

    valid, speed_ok = int(row["valid"]), int(row["speed_valid"])
    conf = float(row["confidence"])
    if valid != (conf > 0) or speed_ok > valid:
        raise ValueError("Inconsistent box masks")
    return dict(t=int(row["tick"]), target=box("target"), current=box("current") if valid else None,
                conf=conf, age=int(float(row["age"])), gap=float(row["remaining"]) if valid else None,
                speed=float(row["speed"]) if speed_ok else None)


def clips(folder):
    boxes = read_csv(folder / "boxes.csv")
    trace = read_csv(folder / "trace.csv", with_model=True)
    result = []
    for task, name, step in CLIPS:
        start, stop = WINDOWS[task][name]
        ticks = range(start, stop)
        frames = [observation(boxes[task, t]) for t in ticks]
        dy = [[float(trace[task, t, m]["ensemble_dy_mm"]) for t in ticks] for m in MODELS]
        # Include both endpoints and distribute rounding evenly. The plots retain every tick.
        span = len(ticks)-1
        intervals = min(span//2, int(np.ceil(span/step)))
        samples = np.rint(np.linspace(0, span, 1 + intervals)).astype(int)
        if not np.all((np.diff(samples) >= 2) & (np.diff(samples) <= 5)):
            raise ValueError("Unexpected image sampling interval")
        result.append(dict(task=task, start=start, stop=stop, dy=dy,
                           valid=sum(f["current"] is not None for f in frames),
                           frames=[frames[i] for i in samples]))
    return result


def pictures(path, frames, quality, width):
    ticks = [f["t"] for f in frames]
    sql = "SELECT tick, d455_png FROM ticks WHERE tick IN (" + ",".join("?" for _ in ticks) + ") ORDER BY tick"
    count = 0
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for tick, blob in db.execute(sql, ticks):
            if count >= len(ticks) or tick != ticks[count]:
                raise ValueError(f"Unexpected tick {tick} in {path}")
            image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (480, 640, 3):
                raise ValueError(f"Invalid D455 frame at {tick}")
            if width != 640:
                image = cv2.resize(image, (width, width*3//4), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality,
                                                  cv2.IMWRITE_JPEG_OPTIMIZE, 1])
            if not ok:
                raise ValueError(f"JPEG encoding failed at {tick}")
            frames[count]["jpg"] = b64encode(jpg).decode("ascii")
            count += 1
    if count != len(ticks):
        raise ValueError(f"Missing D455 frame in {path}")


def build(folder):
    data = dict(models=MODELS, clips=clips(folder))
    for quality, width in ((83, 640), (74, 640), (62, 640), (55, 480), (45, 320)):
        for clip in data["clips"]:
            record, _ = fixed.RECORDS[clip["task"]]
            pictures(PROJECT / "output" / record / "act_trace.sqlite3", clip["frames"], quality, width)
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        page = HTML.replace("/*DATA*/", raw.replace("<", r"\u003c")).encode("utf-8")
        if len(page) < LIMIT:
            return page
    raise ValueError("Unable to fit the three D455 windows in 10 MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    folder = parser.parse_args().run / "live"
    path = folder / "viewer.html"
    if path.exists():
        parser.error(f"Output exists: {path}")
    logger = configure_logging("tube_box_transfer", color=False)
    cv2.setNumThreads(1)
    page = build(folder)
    with path.open("xb") as stream:
        stream.write(page)
    logger.info("已生成 D455 离线对照页，%.2f MB | %s", len(page)/1e6, path)


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>E4 · 放盒与取盒逐拍对照</title>
<style>
:root{--ink:#132c35;--soft:#516773;--rule:#dce4e5;--mint:#096f68;--paper:#f2f5f4}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1152px,95%);margin:22px auto}
header,.row,.caption,.controls,nav,.legend,.stat{display:flex;align-items:center;gap:12px}
header,.row,.caption,.stat{justify-content:space-between}
header{margin-bottom:16px;flex-wrap:wrap}
h1,h2,p,figure{margin:0}
h1{font-size:clamp(23px,3vw,30px);letter-spacing:.02em;line-height:1.4}
h2{font-size:18px}
small,p,footer,.caption{font-size:13px;color:var(--soft)}
.tag{font-size:12px;letter-spacing:.09em;font-weight:750;color:var(--mint)}
button,input{cursor:pointer;accent-color:var(--mint)}
button{font:inherit;font-size:14px;color:var(--ink);border:1px solid transparent;background:transparent;border-radius:8px;padding:7px 12px;white-space:nowrap}
button:hover{background:#e5efec}
button:disabled{opacity:.35;cursor:default}
button:focus-visible,input:focus-visible{outline:3px solid #3181fe;outline-offset:3px}
nav{padding:4px;gap:3px;background:#fff;border-radius:12px;border:1px solid var(--rule)}
nav button[aria-pressed=true]{background:var(--ink);color:white}
article{display:grid;grid-template-columns:1.32fr 1fr;gap:16px}
figure,aside,section{background:white;border:1px solid var(--rule);border-radius:16px;overflow:hidden;box-shadow:0 4px 18px #263a4405}
.photo{position:relative;background:#182a36;aspect-ratio:4/3}
.photo img,.photo svg{position:absolute;display:block;width:100%;height:100%;inset:0}
.photo svg{filter:drop-shadow(0 0 1.5px #000);fill:none;stroke-width:2.6}
.stamp{position:absolute;top:12px;left:12px;right:12px;display:flex;justify-content:space-between;pointer-events:none}
.stamp span{font:600 13px/1.6 ui-monospace,monospace;border-radius:6px;background:#071c27cf;color:#fafefc;padding:4px 9px}
.caption{padding:10px 16px;flex-wrap:wrap;gap:6px}
.legend{gap:10px;flex-wrap:wrap}
label{cursor:pointer;display:flex;align-items:center;gap:5px;white-space:nowrap}
label input{margin:0}
.swatch{display:inline-block;width:18px;height:11px;border:2px solid #ce7800;border-radius:2px}
.target{border:2px dashed #078fa6}
.controls{padding:0 16px 14px}
.controls button{border-color:var(--rule)}
#slider{flex:1;min-width:0;width:100%}
aside{display:flex;flex-direction:column;justify-content:space-between;padding:20px 24px;gap:8px}
#visible{font-size:13px;padding:3px 10px;border-radius:8px;background:#e6f5ef;color:var(--mint);font-weight:650}
#visible.missing{color:#94400a;background:#fff2db}
.distance{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin:4px 0}
#distance{font-size:38px;font-weight:720;line-height:1.35;letter-spacing:-.03em}
.measure{border-bottom:1px solid var(--rule);padding-bottom:13px}
.stat{gap:4px;align-items:start;margin-top:12px}
.stat div{display:flex;flex-direction:column;gap:1px}
.stat strong{font-weight:650;font-size:17px}
.commands{margin:8px 0}
.command,.scale{display:grid;grid-template-columns:63px 1fr 84px;gap:6px;align-items:center}
.command{font-size:14px;padding:6px 0}
.command b{display:flex;gap:6px;align-items:center;font-weight:650}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--color)}
.command strong{text-align:right;font:600 16px ui-monospace,monospace}
.rail{position:relative;background:#eef2f4;border-radius:3px;height:12px}
.rail:after{content:"";position:absolute;left:50%;top:-4px;height:20px;border-left:1px solid #66787e}
.bar{position:absolute;height:100%;background:var(--color);border-radius:2px}
.scale span{grid-column:2;display:flex;justify-content:space-between;font-size:12px;color:var(--soft)}
.scale i{font-style:normal}
section{margin-top:16px;padding:16px 22px}
section .row{flex-wrap:wrap;gap:4px 12px}
#legend{font-size:13px}
#legend .dot{margin-right:5px}
.plot{margin:13px 0 4px;position:relative;cursor:crosshair;height:142px;background:#f8fafb;border:1px solid var(--rule)}
.plot svg{width:100%;height:100%;display:block}
.plot line,.plot polyline{vector-effect:non-scaling-stroke;fill:none}
#chart{display:grid;grid-template-columns:45px 1fr;gap:0 8px}
#axis{display:flex;flex-direction:column;justify-content:space-between;text-align:right;color:var(--soft);font-size:12px;margin:4px 0 -4px}
#ends{grid-column:2;display:flex;justify-content:space-between;color:var(--soft);font-size:12px}
footer{margin:12px 4px 26px}
footer p{margin-top:4px}
@media(max-width:950px){article{grid-template-columns:1fr 1fr}figure{align-self:start}aside{padding:14px}.stat strong{font-size:15px}.controls{gap:4px}}
@media(max-width:800px){article{grid-template-columns:1fr}main{max-width:640px;margin-top:14px}aside,section{padding:16px}nav{width:100%}nav button{flex:1;padding:7px 4px;font-size:13px}.controls button{padding:6px 8px}.caption,.controls{padding-left:12px;padding-right:12px}}
@media(max-width:385px){nav button{font-size:12px}.stat strong{font-size:14px}.controls button{font-size:13px}}
</style>
</head>
<body>
<main>
  <header>
    <div><div class="tag">ROLL-JEPA　/　E4 实验　·　固定 E0 观测离线比较</div>
      <h1>放盒与取盒逐拍对照</h1></div>
    <nav aria-label="选择回放窗口">
      <button>放盒 · 近目标</button><button>取盒 · 反推</button><button>取盒 · 复位后</button>
    </nav>
  </header>
  <article>
    <figure>
      <div class="photo">
        <img id="image" alt="D455 历史画面，绿色提示框来自原始记录">
        <svg viewBox="0 0 640 480" aria-hidden="true">
          <rect id="box" stroke="#ffac18" stroke-width="3.5"/>
          <rect id="goal" stroke="#29eeff" stroke-width="3.5" stroke-dasharray="9 6"/>
        </svg>
        <div class="stamp"><span>D455 · E0 实录</span><span id="tick"></span></div>
      </div>
      <figcaption class="caption">
        <div class="legend">
          <label><input type="checkbox" id="showBox" checked><i class="swatch"></i>当前框</label>
          <label><input type="checkbox" id="showGoal" checked><i class="swatch target"></i>停止目标</label>
        </div>
        <span id="prompt"></span>
      </figcaption>
      <div class="controls">
        <button id="prev" title="左方向键">← 上一帧</button>
        <input id="slider" type="range" min="0" value="0" aria-label="采样画面">
        <button id="next" title="右方向键">下一帧 →</button>
      </div>
    </figure>
    <aside>
      <div class="measure">
        <div class="row"><h2>沿推向剩余距离</h2><span id="visible"></span></div>
        <div class="distance"><strong id="distance"></strong><span id="meaning"></span></div>
        <p id="edges"></p>
        <div class="stat">
          <div><small>跟踪置信度</small><strong id="conf"></strong></div>
          <div><small>推向速度 · px/拍</small><strong id="speed"></strong></div>
          <div><small>本段可见率</small><strong id="coverage"></strong></div>
        </div>
      </div>
      <div>
        <div class="row"><h2>当拍集成 ΔY</h2><small>相对实测 TCP · mm</small></div>
        <div class="commands" id="commands"></div>
        <div class="scale"><span><i id="lo"></i><i>0</i><i id="hi"></i></span></div>
        <p id="direction"></p>
      </div>
    </aside>
  </article>
  <section>
    <div class="row">
      <h2>集成 ΔY 随时间变化 <small>mm</small></h2>
      <div class="legend" id="legend"></div>
    </div>
    <div id="chart">
      <div id="axis"><span id="high"></span><span>0</span><span id="low"></span></div>
      <div class="plot" id="plot" title="点选曲线位置，跳转至最近的采样画面">
        <svg viewBox="0 -100 1000 200" preserveAspectRatio="none" role="img" aria-label="四个版本逐拍预测的集成 ΔY">
          <line x1="0" x2="1000" stroke="#91a5ac" stroke-dasharray="5 3"/>
          <g id="curves"></g>
          <line id="cursor" y1="-100" y2="100" stroke="#0d2530" stroke-width="2"/>
        </svg>
      </div>
      <div id="ends"><span id="start"></span><span id="end"></span></div>
    </div>
    <p id="sampling"></p>
  </section>
  <footer>
    <p><b>读图说明</b>　两条 E0 失败实录固定了图像与机械臂反馈。四个模型各用 50 条示范训练，种子 42。16 拍集成指令不能逐拍相加，也无法据此确认闭环停止位置或抓取成功。</p>
    <p><b>模型区别</b>　E2 为基线。E4 系列更新训练时的提示框来源，A 输入停止目标坐标，B 在 A 上加入当前坐标与可见性，C 在 B 上加入余量、速度、置信度和丢失时长。</p>
    <p><b>测量口径</b>　绿框已画入实录。停止目标和当前框为分析叠加层。置信度是跟踪器的启发式分数，缺测时隐藏当前框。速度取连续可见的 5 帧间 4 拍均值，正值沿推向。像素差仅表示图像平面上的边缘偏差。</p>
  </footer>
</main>
<script>
const data = /*DATA*/;
const $ = id => document.getElementById(id);
const put = (id, value) => { $(id).textContent = value; };
const tabs = [...document.querySelectorAll("nav button")];
const colors = ["#526575","#165dbc","#b74b1e","#007b68"];
const signed = (x,n) => {
  const abs = Math.abs(x).toFixed(n);
  return (Number(abs) === 0 ? "" : x > 0 ? "+" : "−") + abs;
};
const widths = data.models.map((name,i) => {
  const dot = '<i class="dot" style="--color:'+colors[i]+'"></i>';
  $("legend").insertAdjacentHTML("beforeend","<span>"+dot+name+"</span>");
  $("commands").insertAdjacentHTML("beforeend",
    '<div class="command" style="--color:'+colors[i]+'"><b>'+dot+name+
    '</b><div class="rail"><div class="bar" id="bar'+i+'"></div></div><strong id="y'+i+'"></strong></div>');
  return $("bar"+i);
});
let clip, index, scale;
function drawBox(id, active, rect) {
  const el = $(id);
  el.style.display = active && rect ? "" : "none";
  if (!rect) return;
  const [x,y,right,bottom] = rect;
  el.setAttribute("x", x);
  el.setAttribute("y", y);
  el.setAttribute("width", right-x);
  el.setAttribute("height", bottom-y);
}
function overlays() {
  const f = clip.frames[index];
  drawBox("box", $("showBox").checked, f.current);
  drawBox("goal", $("showGoal").checked, f.target);
}
function show(i) {
  index = Math.max(0,Math.min(i,clip.frames.length-1));
  const f = clip.frames[index];
  const offset = f.t-clip.start;
  const place = clip.task === "place";
  $("slider").value = index;
  $("slider").setAttribute("aria-valuetext","第 "+f.t+" 拍");
  $("prev").disabled = !index;
  $("next").disabled = index === clip.frames.length-1;
  $("image").src = "data:image/jpeg;base64,"+f.jpg;
  overlays();
  put("tick",f.t+" 拍 · "+(f.t/30).toFixed(2)+" s");
  put("visible", f.current ? "已跟踪" : f.age ? "缺测 "+f.age+" 拍" : "未检出");
  $("visible").classList.toggle("missing",!f.current);
  put("conf",f.current ? f.conf.toFixed(3) : "—");
  put("speed",f.speed === null ? "—" : signed(f.speed,2));
  put("distance",f.current ? signed(f.gap,1)+" px" : "缺测");
  put("meaning",!f.current ? "无有效观测" : f.gap < 0 ? "已越过目标边缘" :
      f.gap > 0 ? "尚未抵达目标边缘" : "边缘对齐");
  const k = place ? 0 : 2;
  const where = place ? "左缘" : "右缘";
  put("edges",(place ? "← 向左推" : "向右推 →")+"　当前"+where+" "+
      (f.current ? f.current[k] : "—")+" · 目标"+where+" "+f.target[k]+" px");
  clip.dy.forEach((series,j) => {
    const y = series[offset];
    put("y"+j,signed(y,3));
    widths[j].style.left = (50+Math.min(0,y)*50/scale)+"%";
    widths[j].style.width = Math.abs(y)*50/scale+"%";
  });
  const pos = 1000*offset/(clip.stop-clip.start-1);
  $("cursor").setAttribute("x1",pos);
  $("cursor").setAttribute("x2",pos);
}
function select(i) {
  clip = data.clips[i];
  tabs.forEach((tab,j) => tab.setAttribute("aria-pressed",i===j));
  $("slider").max = clip.frames.length-1;
  const n = clip.stop-clip.start;
  put("coverage",(100*clip.valid/n).toFixed(1)+"%");
  put("prompt",i ? "实录绿框为启动时盒位" : "实录绿框为放盒目标");
  put("direction",[
    "正值表示继续前推。停推判据需连续 5 拍 ΔY ≤ 0。",
    "负值表示反推方向，正值为伸爪方向。",
    "翻落并人工复位后的停滞片段。伸爪信号需连续 3 拍 ΔY > 1 mm。"
  ][i]);
  put("sampling","点击曲线跳至最近画面，或用 ← → 切换。曲线保留全部 "+n+
      " 拍，照片采样 "+clip.frames.length+" 张。时间从第 0 拍按 30 Hz 换算。");
  put("start",clip.start+" 拍");
  put("end",(clip.stop-1)+" 拍");
  scale = Math.max(.5,Math.ceil(Math.max(...clip.dy.flat().map(Math.abs))*2)/2);
  for(const id of ["hi","high"]) put(id,signed(scale,1));
  for(const id of ["lo","low"]) put(id,signed(-scale,1));
  $("curves").innerHTML = clip.dy.map((series,j) => {
    const points = series.map((y,k) => (k*1000/(n-1)).toFixed(2)+","+(-y*100/scale).toFixed(3)).join(" ");
    return '<polyline stroke="'+colors[j]+'" stroke-width="2" stroke-linejoin="round" points="'+points+'"/>';
  }).join("");
  show(0);
}
tabs.forEach((tab,i) => tab.onclick = () => select(i));
$("showBox").onchange = $("showGoal").onchange = overlays;
$("prev").onclick = () => show(index-1);
$("next").onclick = () => show(index+1);
$("slider").oninput = e => show(Number(e.target.value));
$("plot").onclick = e => {
  const r = $("plot").getBoundingClientRect();
  const t = clip.start+(e.clientX-r.left)/r.width*(clip.stop-clip.start-1);
  let nearest = 0;
  clip.frames.forEach((f,i) => {
    if (Math.abs(f.t-t) < Math.abs(clip.frames[nearest].t-t)) nearest = i;
  });
  show(nearest);
};
document.addEventListener("keydown",e => {
  if (e.altKey || e.ctrlKey || e.metaKey || !["ArrowLeft","ArrowRight"].includes(e.key)) return;
  e.preventDefault();
  show(index+(e.key==="ArrowRight" ? 1 : -1));
});
select(0);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
