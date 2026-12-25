"""Regenerate the single-page original ACT architecture in PDF, SVG and PNG with Cairo/Pango."""
from pathlib import Path
from math import atan2, cos, sin, pi
import cairo
import gi
gi.require_version('Pango','1.0')
gi.require_version('PangoCairo','1.0')
from gi.repository import Pango, PangoCairo
W,H=2048,1840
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
def dot(x,y,col,r=4):
    c.arc(x,y,r,0,2*pi);color(col);c.fill()
def tiny_grid(x,y,tint):
    for i in range(5):
        for j in range(4):
            box(x+14*i,y+14*j,11,11,tint,None,2)
def draw():
    c.set_line_join(cairo.LINE_JOIN_ROUND);color(white);c.paint()
    label(58,54,'原版 ACT 网络结构',48,navy,True,'left')
    label(530,60,'Action Chunking Transformer',29,blue,True,'left')
    for x,col,fill,t in [(1180,blue,ice,'训练与推理共用'),(1485,ochre,peach,'仅训练'),(1690,teal,mint,'仅推理')]:
        box(x,47,32,22,fill,col,4,2.3,col==ochre)
        label(x+45,57,t,22,slate,False,'left')
    line([(60,107),(1988,107)],navy,2.2,False)
    section(153,'a','CVAE 后验编码器','训练时从示范动作采样隐变量 z     ·     推理时跳过本区，直接令 z = 0',ochre)
    y=282
    box(60,199,336,166,peach,ochre,10,1.8,True)
    label(228,237,'专家示范与当前状态',25,ochre,True)
    label(228,282,'动作 A*   50 × 7',24,navy)
    label(228,324,'状态 q   7 维',23,navy)
    arrow(396,457,y,ochre,True)
    three(457,y,368,166,'独立投影   7 → 512','[ CLS,  q,  A* ]   →   52 × 512','1 个 CLS + 1 个状态 + 50 步动作',ochre,peach,ochre,True)
    arrow(825,886,y,ochre,True)
    three(886,y,350,166,'Transformer Encoder × 4','位置编码 + 填充掩码','仅取 CLS 输出   1 × 512',ochre,peach,ochre,True)
    arrow(1236,1297,y,ochre,True)
    three(1297,y,286,166,'后验参数投影','Linear   512 → 64','μ、log σ²  各 32 维',ochre,peach,ochre,True)
    arrow(1583,1644,y,ochre,True)
    three(1644,y,344,166,'重参数采样','z = μ + σ ⊙ ε','ε ∼ N(0, I)     ·     z 为 32 维',ochre,peach,ochre,True)
    line([(60,407),(1988,407)],rule,2,False)
    section(453,'b','双相机观测与状态融合','图像形状按 C × H × W 标注     ·     省略批次维     ·     两路相机共用同一组视觉权重',blue)
    # The latent, state and two visual streams join one sequence of length 42.
    x=60
    parts(x,566,318,106,[(-19,'训练   z ∼ q<sub>φ</sub>(z | q, A*)',23,ochre,True),(20,'后验采样   32 维',21,slate,False)],peach,ochre,True)
    two(60,701,318,106,'推理   z = 0','固定零向量   32 维',teal,mint,sea)
    line([(380,566),(419,566),(419,633)],ochre,2.6,False,True)
    line([(380,701),(419,701),(419,633)],teal,2.6,False)
    dot(419,633,blue,5)
    arrow(419,465,633)
    two(465,633,296,126,'隐变量投影','Linear   32 → 512',blue,ice,sky)
    line([(763,633),(819,633),(819,565),(1193,565)],wire,2.7)
    label(1009,538,'隐变量嵌入   1 × 512',22,blue,True)
    two(60,856,318,112,'实测状态 q   7 维','6 关节角 + 1 夹爪宽度')
    arrow(378,465,856)
    two(465,856,296,112,'本体状态投影','Linear   7 → 512',blue,ice,sky)
    line([(763,856),(819,856),(819,723),(1193,723)],wire,2.7)
    label(1009,694,'状态嵌入   1 × 512',22,blue,True)
    y=1037
    box(60,946,318,182,white,sky)
    for j,(title,desc) in enumerate([('全局 D455','图像叠加绿色目标框'),('腕部 D435','当前腕部画面')]):
        yy=986+j*82
        box(81,yy-22,61,46,ice,blue,4,1.5)
        if j==0:
            box(92,yy-10,24,20,None,'#13884A',1,3.0)
            box(119,yy+1,14,11,sky,None,2)
        else:
            for s in (-1,1):
                line([(111+22*s,yy-16),(111+11*s,yy-6),(111+11*s,yy+12)],blue,4,False)
        label(161,yy-11,title,23,navy,True,'left')
        label(161,yy+20,desc,19,slate,False,'left')
    arrow(378,436,y)
    three(436,y,291,160,'共享 ResNet-18','各 3 × 120 × 160','输出各 512 × 4 × 5',blue,ice,sky)
    arrow(727,785,y)
    three(785,y,343,160,'1 × 1 卷积与拼接','沿宽度拼为 512 × 4 × 10','展平为 40 × 512',blue,ice,sky)
    arrow(1128,1196,y)
    box(1196,513,356,615,gray,sky,13,2)
    label(1374,560,'序列拼接',28,blue,True)
    label(1374,600,'Concat + 位置编码',21,slate)
    for yy,fill,txt,col in [(664,'#FBEAD8','z     1 × 512',ochre),(737,'#E4ECFC','q     1 × 512',blue)]:
        box(1230,yy-29,288,58,fill,None,6)
        label(1374,yy-1,txt,24,col,True)
    box(1230,781,288,148,'#E6EFF9',None,6)
    tiny_grid(1276,802,blue)
    tiny_grid(1408,802,'#5A91C0')
    label(1374,892,'双视角   (20 + 20) × 512',21,blue,True)
    line([(1374,940),(1374,975)],blue)
    label(1374,1017,'42 × 512',38,navy,True)
    label(1374,1076,'融合序列 S',23,slate)
    arrow(1552,1612,816)
    box(1612,513,376,615,ice,sky,12,2)
    label(1800,566,'Transformer Encoder',27,blue,True)
    label(1800,609,'主策略编码器  × 4',24,navy,True)
    box(1645,665,310,90,white,sky,7)
    label(1800,710,'多头自注意力  ·  8 头',23,navy,True)
    line([(1800,756),(1800,797)],blue)
    box(1645,800,310,97,white,sky,7)
    label(1800,830,'前馈网络 FFN',23,navy,True)
    label(1800,867,'512 → 3200 → 512',21,slate)
    label(1800,935,'各子层均含残差连接与层归一化',20,slate)
    line([(1800,965),(1800,991)],blue)
    label(1800,1024,'Memory  M',25,blue,True)
    label(1800,1070,'42 × 512',31,navy,True)
    line([(60,1172),(1988,1172)],rule,2,False)
    section(1218,'c','并行解码与动作输出','图示对应相对 TCP 基线第 4,000 步权重     ·     模型参数 83.88 M     ·     30 Hz',blue)
    two(60,1330,318,102,'编码特征 M','42 × 512',blue,ice,sky)
    two(60,1487,318,102,'可学习动作查询 Q','50 × 512',blue,ice,sky)
    arrow(378,439,1330)
    arrow(378,439,1487)
    box(439,1279,487,259,ice,sky,11,2)
    label(682,1315,'Transformer Decoder × 7',26,blue,True)
    label(682,1356,'自注意力 → 交叉注意力 → FFN',22,slate)
    for i in range(7):
        x=466+63*i
        box(x,1393,53,51,blue if i==0 else gray,blue if i==0 else rule,5)
        label(x+26,1418,str(i+1),22,white if i==0 else muted,True)
    label(682,1493,'堆叠输出   7 × 50 × 512',23,blue,True)
    arrow(926,991,1408)
    parts(991,1408,286,194,[(-54,'读取第 1 层',26,blue,True),(-4,'H = hs[0]',27,navy,True),(48,'50 × 512',24,slate,False)],white,sky)
    line([(1278,1408),(1310,1408),(1310,1330),(1340,1330)],wire,2.6)
    line([(1310,1408),(1310,1487),(1340,1487)],wire,2.4,True,True)
    dot(1310,1408,wire)
    two(1343,1330,251,102,'Action Head','Linear   512 → 7',blue,ice,sky)
    two(1343,1487,251,102,'Padding Head','Linear   512 → 1',slate,gray,rule)
    arrow(1594,1650,1330)
    arrow(1594,1650,1487,muted,True)
    parts(1650,1330,338,122,[(-22,'预测动作块  Â',26,white,True),(22,'50 × 7',30,white,True)],navy,navy)
    two(1650,1487,338,102,'填充预测   50 × 1','当前损失未使用此输出',slate,gray,rule)
    box(60,1586,931,126,peach,ochre,10,1.8,True)
    label(89,1620,'训练目标',24,ochre,True,'left')
    label(248,1620,'L = L₁(Â, A*) + 10 · KL [ q<sub>φ</sub>(z | q, A*) ‖ N(0, I) ]',25,navy,True,'left')
    label(89,1673,'L₁ 使用示范的有效步掩码，KL 项约束后验分布。',22,slate,False,'left')
    box(1034,1586,954,126,mint,sea,10,2)
    label(1064,1620,'推理输出',24,teal,True,'left')
    label(1225,1620,'每步 7 维    [ Δx, Δy, Δz, Δr<sub>x</sub>, Δr<sub>y</sub>, Δr<sub>z</sub>, w ]',25,navy,True,'left')
    label(1064,1673,'相对平移 3 维 + 相对旋转向量 3 维 + 绝对夹爪宽度 1 维',22,slate,False,'left')
    line([(60,1750),(1988,1750)],rule,2,False)
    label(60,1791,'实现核对',23,blue,True,'left')
    label(205,1791,'解码器返回每层的输出。当前代码取第 1 层送入动作头，第 2–7 层仍执行计算，但不影响动作预测。',23,navy,False,'left')
    label(1988,1791,'ACT   /   Relative TCP',21,slate,True,'right')
for ext in ('pdf','svg','png','preview.png'):
    dest=str(root/('ACT_original.'+ext))
    scale={'pdf':.65,'svg':1,'png':2,'preview.png':.65}[ext]
    if ext=='pdf':surface=cairo.PDFSurface(dest,W*scale,H*scale)
    elif ext=='svg':surface=cairo.SVGSurface(dest,W,H)
    else:surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,int(W*scale),int(H*scale))
    c=cairo.Context(surface);c.scale(scale,scale)
    opts=cairo.FontOptions();opts.set_hint_metrics(cairo.HINT_METRICS_OFF);c.set_font_options(opts)
    draw()
    if ext.endswith('png'):surface.write_to_png(dest)
    else:c.show_page()
    surface.finish()
