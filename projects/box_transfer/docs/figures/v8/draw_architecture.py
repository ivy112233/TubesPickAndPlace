"""Regenerate the single-page V8 architecture in PDF, SVG and PNG with Cairo/Pango."""
from pathlib import Path
from math import atan2, cos, sin, pi
import cairo
import gi
gi.require_version('Pango','1.0')
gi.require_version('PangoCairo','1.0')
from gi.repository import Pango, PangoCairo
W,H=2048,1450
root=Path(__file__).resolve().parent
navy='#122C47'; slate='#42596D'; muted='#536B81'; wire='#526B83'
white='#FFFFFF'; rule='#CFDCE6'; blue='#1F5998'; ice='#EFF5FC'; sky='#ADC7E2'
teal='#006D64'; mint='#E9F8F4'; sea='#83C9B9'; ochre='#AD4F13'; peach='#FFF5E9'
violet='#614295'; lilac='#F5F1FC'; mauve='#C7BAE4'; gray='#F7F9FC'
def color(h):
    c.set_source_rgb(*[int(h[i:i+2],16)/255 for i in (1,3,5)])
def box(x,y,w,h,bg=white,stroke=rule,r=10,width=1.8,dash=False):
    c.new_path()
    for a,b,start in [(x+w-r,y+r,-90),(x+w-r,y+h-r,0),(x+r,y+h-r,90),(x+r,y+r,180)]:
        c.arc(a,b,r,start*pi/180,(start+90)*pi/180)
    c.close_path()
    if bg:
        color(bg);c.fill_preserve()
    if stroke:
        color(stroke); c.set_line_width(width); c.set_dash([9,6] if dash else []); c.stroke();c.set_dash([])
    else: c.new_path()
def line(points,col=wire,weight=2.5,arrow=True,dash=False):
    c.new_path();c.move_to(*points[0])
    for xy in points[1:]: c.line_to(*xy)
    color(col);c.set_line_width(weight);c.set_dash([9,6] if dash else []);c.stroke();c.set_dash([])
    if arrow:
        x,y=points[-1];a,b=points[-2];an=atan2(y-b,x-a)
        c.move_to(x,y)
        for theta in [an+.42,an-.42]: c.line_to(x-13*cos(theta),y-13*sin(theta))
        c.close_path();c.fill()
def arrow(a,b,y,col=wire,dash=False):line([(a+2,y),(b-3,y)],col,2.8,True,dash)
def label(x,y,s,size=24,col=navy,bold=False,align='center',width=None):
    l=PangoCairo.create_layout(c)
    desc=Pango.FontDescription('Noto Sans CJK SC')
    if bold:desc.set_weight(Pango.Weight.BOLD)
    desc.set_absolute_size(size*Pango.SCALE);l.set_font_description(desc)
    l.set_markup(s,-1)
    _,rec=l.get_extents();w=rec.width/Pango.SCALE;h=rec.height/Pango.SCALE
    if width and w>width:print('wide',s,round(w),width)
    x-=w*{'left':0,'center':.5,'right':1}[align]
    c.move_to(x,y-h/2);color(col);PangoCairo.show_layout(c,l)
def parts(x,y,w,h,lines,fill=white,border=rule,dash=False):
    box(x,y-h/2,w,h,fill,border,11,2,dash)
    for dy,txt,sz,col,b in lines:label(x+w/2,y+dy,txt,sz,col,b,width=w-15)
def two(x,y,w,h,t,b,col=navy,fill=white,border=rule):
    parts(x,y,w,h,[(-19,t,25,col,True),(20,b,22,slate,False)],fill,border)
def three(x,y,w,h,t,b,d,col=navy,fill=white,border=rule,dash=False):
    parts(x,y,w,h,[(-37,t,25,col,True),(2,b,22,navy,False),(38,d,21,slate,False)],fill,border,dash)
def section(y,num,title,detail,col):
    box(60,y-19,44,38,col,None,6)
    label(82,y-1,num,23,white,True)
    label(122,y-1,title,29,navy,True,'left')
    label(1988,y,detail,21,muted,False,'right')
def stamp(x,y,text,col):
    box(x-21,y-21,42,42,col,None,7)
    label(x,y-1,text,24,white,True)
def draw():
    c.set_line_join(cairo.LINE_JOIN_ROUND);color(white);c.paint()
    label(58,57,'推盒与撤手的连续动作修正网络',46,navy,True,'left')
    label(746,62,'V8-A  /  V8-B',30,teal,True,'left')
    for x,col,fill,t in [(1186,blue,ice,'冻结模块'),(1399,teal,mint,'共享 Y 修正'),(1648,ochre,peach,'仅 V8-B 输入图像特征')]:
        box(x,46,36,24,fill,col,4,2.3,col==ochre)
        label(x+49,57,t,22,slate,False,'left')
    line([(60,105),(1988,105)],navy,2.2,False)
    section(149,'a','观测编码与基础动作预测','单次推理省略批次维度  ·  预测长度 H = 50  ·  控制频率 30 Hz',blue)
    y=256
    box(60,189,334,134,white,sky)
    # Two input planes, with simple sensor symbols.
    for yy,txt in [(216,'全局 D455'),(257,'腕部 D435i')]:
        box(87,yy-12,42,26,ice,blue,5,2)
        c.arc(108,yy+1,7,0,2*pi);color(blue);c.stroke()
        label(151,yy,txt,24,navy,True,'left')
    label(227,298,'各 3 × 120 × 160  RGB',21,slate)
    arrow(394,454,y)
    three(454,y,308,134,'共享 ResNet-18','每路 512 × 4 × 5','全局特征 F，腕部特征 W',blue,ice,sky)
    arrow(762,824,y)
    three(824,y,458,134,'ACT Transformer','编码器 × 4   ·   解码器 × 7   ·   8 头','42 × 512  →  50 × 512',blue,ice,sky)
    arrow(1282,1344,y)
    two(1344,y,274,106,'Action Head','逐步线性  512 → 7',blue,ice,sky)
    arrow(1618,1680,y)
    parts(1680,y,308,134,[(-33,'原始动作块',25,blue,True),(12,'A⁰  ∈  ℝ<sup>50 × 7</sup>',30,navy,True),(43,'50 步相对 TCP 动作',19,slate,False)],white,sky)
    y=402
    two(60,y,334,100,'本体状态 q  ∈  ℝ⁷','6 关节角 + 1 夹爪宽度')
    arrow(394,454,y)
    two(454,y,442,100,'状态与隐变量投影','q  7 → 512     ·     z = 0  32 → 512',blue,ice,sky)
    line([(898,y),(979,y),(979,327)])
    two(1080,y,282,100,'D455 目标框','中心特征  (u, v)  ∈  ℝ²')
    arrow(1362,1420,y)
    two(1420,y,233,100,'目标回归头','Linear   2 → 2',blue,ice,sky)
    arrow(1653,1711,y)
    two(1711,y,277,100,'标准化目标  X, D','放置 X  与总推距 D',blue,white,sky)
    line([(60,482),(1988,482)],rule,2,False)
    section(527,'b','阶段分类与残差修正','同名符号引用上方张量  ·  M 为 50 维二值掩码  ·  r 为修正量',teal)
    x1,x2,x3,x4=128,630,1096,1530
    w1,w2,w3,w4=442,406,374,458
    y=647
    stamp(82,y,'P',blue)
    three(x1,y,w1,144,'阶段视觉编码器','F  →  16 × 4 × 5  →  320 → 64','每个空间位置投影  512 → 16',blue,ice,sky)
    arrow(x1+w1,x2,y)
    three(x2,y,w2,144,'特征拼接  ·  92 维','视觉 64 + 状态 q  7 + 动作 21','取 A⁰ 的第 1、25、50 步',blue,white,sky)
    arrow(x2+w2,x3,y)
    three(x3,y,w3,144,'VisualPhaseHead','92 → 128 → 128 → 400','重排为 50 × 8，再做 Softmax',blue,ice,sky)
    arrow(x3+w3,x4,y)
    three(x4,y,w4,144,'阶段概率  P  ∈  ℝ<sup>50 × 8</sup>','每步取概率最大的阶段','X 用阶段和置信度，Y 仅用阶段',blue,white,sky)
    y=823
    stamp(82,y,'X',violet)
    three(x1,y,w1,144,'逐步局部输入  ·  50 × 15','q  7 + A⁰ 每步 7 + 步序 1','归一化步序  k / 50',violet,white,mauve)
    arrow(x1+w1,x2,y)
    three(x2,y,w2,144,'搬运残差 MLP','15 → 96 → 96 → 21','每步 7 轴 ×（1 偏置 + 2 增益）',blue,ice,sky)
    arrow(x2+w2,x3,y)
    three(x3,y,w3,144,'提取 X 轴系数','r<sub>x</sub> = b<sub>x</sub> + g<sub>x</sub> · X','r<sub>x</sub>  ∈  ℝ<sup>50</sup>',violet,lilac,mauve)
    arrow(x3+w3,x4,y,violet)
    three(x4,y,w4,144,'搬运门控   M<sub>x</sub> ⊙ r<sub>x</sub>  ∈  ℝ<sup>50</sup>','从首步连续判为搬运，置信度 ≥ 0.99','额外检查后续 4 步',violet,lilac,mauve)
    y=1014
    box(60,920,1928,188,'#F3FBF9',None,13)
    stamp(82,y,'Y',teal)
    three(x1,y,w1,154,'视觉投影  ·  32 维','V8-A 输入全零特征，V8-B 输入 F','F → 12 × 4 × 5 → 240 → 32',ochre,peach,ochre,True)
    arrow(x1+w1,x2,y,ochre,True)
    three(x2,y,w2,154,'特征拼接  ·  90 维','视觉 32 + q  7 + D  1 + Y 序列 50','Y 序列取自原始动作块 A⁰',teal,white,sea)
    arrow(x2+w2,x3,y,teal)
    three(x3,y,w3,154,'共享 VisualActionHead','90 → 96 → 96 → 50','r<sub>y</sub> = s ⊙ tanh(MLP 输出)',teal,mint,sea)
    arrow(x3+w3,x4,y,teal)
    three(x4,y,w4,154,'连续门控   M<sub>y</sub> ⊙ r<sub>y</sub>  ∈  ℝ<sup>50</sup>','从首步起保留推盒或撤手的连续前缀','推盒 ⇄ 撤手时保持开启',teal,mint,sea)
    line([(1991,647),(2019,647),(2019,1014)],blue,2.2,False)
    for yc in [823,1014]:line([(2019,yc),(1991,yc)],blue,2.2)
    line([(60,1136),(1988,1136)],rule,2,False)
    section(1180,'c','动作融合与时间集成','⊙ 表示逐元素乘法  ·  s 为 50 维限幅，取训练集绝对误差的第 95 百分位',navy)
    y=1304
    three(60,y,556,148,'组装残差  R  ∈  ℝ<sup>50 × 7</sup>','R = [ M<sub>x</sub> ⊙ r<sub>x</sub> ,  M<sub>y</sub> ⊙ r<sub>y</sub> ,  0<sub>50 × 5</sub> ]','仅修正 X、Y，其他 5 维保持原值',teal,mint,sea)
    arrow(616,692,y)
    three(692,y,354,148,'修正动作块  50 × 7','A = A⁰ + R','反标准化，恢复绝对位姿',navy,gray,rule)
    arrow(1046,1121,y)
    three(1121,y,430,148,'ACT 时间集成','对齐最近 50 个动作块的同一拍','由旧到新加权  exp(−0.01 i)',navy,gray,rule)
    arrow(1551,1626,y)
    parts(1626,y,362,148,[(-38,'单拍 TCP 目标',26,white,True),(3,'位置 3 + 四元数 4',23,white,False),(38,'+ 夹爪宽度 1  =  8 维',22,white,False)],navy,navy)
    label(60,1413,'动作向量  [ Δx, Δy, Δz, Δr<sub>x</sub>, Δr<sub>y</sub>, Δr<sub>z</sub>, w ]     ·     相对平移 3 维，旋转向量 3 维，绝对夹爪宽度 1 维',20,slate,False,'left')
    label(1988,1413,'ContinuousResidualACT     /     Inference',20,slate,True,'right')
for ext in ('pdf','svg','png','preview.png'):
    dest=str(root/('V8_architecture.'+ext))
    scale={'pdf':.65,'svg':1,'png':2,'preview.png':.75}[ext]
    if ext=='pdf':surface=cairo.PDFSurface(dest,W*scale,H*scale)
    elif ext=='svg':surface=cairo.SVGSurface(dest,W,H)
    else:surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,int(W*scale),int(H*scale))
    c=cairo.Context(surface);c.scale(scale,scale)
    opts=cairo.FontOptions();opts.set_hint_metrics(cairo.HINT_METRICS_OFF);c.set_font_options(opts)
    draw()
    if ext.endswith('png'):surface.write_to_png(dest)
    else:c.show_page()
    surface.finish()
