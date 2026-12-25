"""Tk saved-image labelling UI; no camera or robot ownership."""

from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from tube_sorting.common.calibration.camera.grid_pnp_review import ROWS, compare, grid_point
from tube_sorting.common.recording.storage import atomic_json


def launch(run, annotations, output):
    """Label CAD wall-cross identities before displaying any PnP predictions."""
    root = tk.Tk()
    root.title('离线格栅交点标注 / 三种 PnP 对照（不连接硬件）')
    view = tk.StringVar(value='observation')
    box = tk.IntVar(value=2)
    row = tk.IntVar(value=1)
    column = tk.IntVar(value=1)
    zoom = tk.DoubleVar(value=1.5)
    status = tk.StringVar()
    identity = tk.StringVar()
    counter = 0
    photo = None
    magnifier_photo = None
    top = ttk.Frame(root, padding=6)
    top.pack(fill='x')
    ttk.Label(top, text=f'来源：{run["path"].name}').pack(anchor='w')
    ttk.Label(top, text='选示意图中的隔板十字 → 在原图点同一十字的顶面中心。不要点槽口内角、竖壁或管帽。').pack(anchor='w')
    controls = ttk.Frame(top)
    controls.pack(fill='x')
    ttk.Label(controls, text='图片').pack(side='left')
    view_menu = ttk.Combobox(controls, textvariable=view, values=['observation', 'coarse'],
                            state='readonly', width=14)
    view_menu.pack(side='left')
    ttk.Label(controls, text='盒号').pack(side='left', padx=(12, 0))
    box_menu = ttk.Combobox(controls, textvariable=box, values=[1, 2], state='readonly', width=3)
    box_menu.pack(side='left')
    ttk.Label(controls, text='缩放').pack(side='left', padx=(12, 0))
    zoom_menu = ttk.Combobox(controls, textvariable=zoom, values=[1, 1.5, 2, 3, 4],
                            state='readonly', width=4)
    zoom_menu.pack(side='left')
    ttk.Label(top, textvariable=identity).pack(anchor='w')
    body = ttk.Frame(root)
    body.pack(fill='both', expand=True)
    left = ttk.Frame(body)
    left.pack(side='left', fill='both', expand=True)
    canvas = tk.Canvas(left, width=850, height=600, background='#222222')
    xs = ttk.Scrollbar(left, orient='horizontal', command=canvas.xview)
    ys = ttk.Scrollbar(left, orient='vertical', command=canvas.yview)
    canvas.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
    canvas.grid(row=0, column=0, sticky='nsew')
    ys.grid(row=0, column=1, sticky='ns')
    xs.grid(row=1, column=0, sticky='ew')
    left.rowconfigure(0, weight=1)
    left.columnconfigure(0, weight=1)
    right = ttk.Frame(body, padding=8)
    right.pack(side='right', fill='y')
    ttk.Label(right, text='CAD 顶视图（按实体行/列，不按图像上下）').pack()
    schematic = tk.Canvas(right, width=270, height=270, background='white')
    schematic.pack()
    ttk.Label(right, text='A → K 沿行向下；1 → 10 沿列向右\n示意图仅确定身份，不提供预测像素。').pack()
    magnifier = tk.Label(right)
    magnifier.pack(pady=6)
    ttk.Label(right, text='鼠标附近 6 倍原图（中心红十字）').pack()
    items = tk.Listbox(right, width=38, height=9, exportselection=False)
    items.pack(fill='both', expand=True)
    ttk.Label(root, textvariable=status, padding=5).pack(fill='x')
    bottom = ttk.Frame(root, padding=5)
    bottom.pack(fill='x')

    def save():
        atomic_json(Path(output) / 'annotations.json', annotations)

    def points():
        return annotations['views'][view.get()]['points']

    def selected_id():
        return box.get(), row.get(), column.get()

    def redraw(*_):
        nonlocal photo
        source = run['contexts'][view.get()]['image']
        image = Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
        scale = zoom.get()
        photo = ImageTk.PhotoImage(image.resize((round(image.width * scale),
                                                 round(image.height * scale)), getattr(Image, 'Resampling', Image).LANCZOS))
        canvas.delete('all')
        canvas.create_image(0, 0, image=photo, anchor='nw')
        canvas.configure(scrollregion=(0, 0, photo.width(), photo.height()))
        items.delete(0, 'end')
        for i, p in enumerate(points()):
            x, y = (v * scale for v in p['uv'])
            active = (p['box'], p['row'], p['column']) == selected_id()
            color = '#ff5555' if active else '#00ff00'
            canvas.create_line(x-7, y, x+7, y, fill=color, width=2)
            canvas.create_line(x, y-7, x, y+7, fill=color, width=2)
            canvas.create_text(x+7, y-9, text=str(i+1), fill=color, anchor='w')
            items.insert('end', f'{i+1}: box{p["box"]} {ROWS[p["row"]-1]}/{ROWS[p["row"]]} '
                         f'× {p["column"]}/{p["column"]+1}  {p["uv"][0]:.1f},{p["uv"][1]:.1f}')
        schematic.delete('all')
        for k in range(11):
            pos = 30 + 22*k
            schematic.create_line(30, pos, 250, pos, fill='#bbb')
            schematic.create_line(pos, 30, pos, 250, fill='#bbb')
        for k in range(10):
            schematic.create_text(17, 41+22*k, text=ROWS[k])
            schematic.create_text(41+22*k, 15, text=str(k+1))
        for p in points():
            if p['box'] == box.get():
                x, y = 30+22*p['column'], 30+22*p['row']
                schematic.create_oval(x-3, y-3, x+3, y+3, fill='#00aa00')
        x, y = 30+22*column.get(), 30+22*row.get()
        schematic.create_oval(x-6, y-6, x+6, y+6, outline='red', width=2)
        xyz = grid_point(run['geometry'], *selected_id()) * 1000
        identity.set(f'当前点：盒{box.get()}  {ROWS[row.get()-1]}/{ROWS[row.get()]} × '
                     f'{column.get()}/{column.get()+1}；CAD XYZ = '
                     f'[{xyz[0]:.3f}, {xyz[1]:.3f}, 0] mm')
        counts = ', '.join(f'{name}: {len(v["points"])} 点' for name, v in annotations['views'].items())
        status.set(f'{counts}。每次点击自动保存；建议每张图 8–12 点，覆盖四角和中部。')

    def select_cross(event):
        r, c = round((event.y-30)/22), round((event.x-30)/22)
        if 1 <= r <= 9 and 1 <= c <= 9:
            row.set(r)
            column.set(c)
            redraw()

    def label(event):
        u, v = canvas.canvasx(event.x)/zoom.get(), canvas.canvasy(event.y)/zoom.get()
        h, w = run['contexts'][view.get()]['image'].shape[:2]
        if not (0 <= u < w and 0 <= v < h):
            return
        new = dict(box=box.get(), row=row.get(), column=column.get(), uv=[u, v])
        for i, p in enumerate(points()):
            if (p['box'], p['row'], p['column']) == selected_id():
                points()[i] = new
                break
        else:
            points().append(new)
        save()
        redraw()

    def magnify(event):
        nonlocal magnifier_photo
        u, v = canvas.canvasx(event.x)/zoom.get(), canvas.canvasy(event.y)/zoom.get()
        image = run['contexts'][view.get()]['image']
        h, w = image.shape[:2]
        if not (0 <= u < w and 0 <= v < h):
            return
        patch = cv2.getRectSubPix(image, (31, 31), (float(u), float(v)))
        patch = cv2.resize(patch, (186, 186), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(patch, (93, 93), (0, 0, 255), cv2.MARKER_CROSS, 15, 1)
        magnifier_photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)))
        magnifier.configure(image=magnifier_photo)

    def delete():
        selected = items.curselection()
        if selected:
            del points()[selected[0]]
            save()
            redraw()

    def select_label(_):
        selected = items.curselection()
        if selected:
            p = points()[selected[0]]
            box.set(p['box'])
            row.set(p['row'])
            column.set(p['column'])
            redraw()
            items.selection_set(selected[0])

    def evaluate():
        nonlocal counter
        save()
        if not any(v['points'] for v in annotations['views'].values()):
            messagebox.showinfo('没有标注', '请先标注已确认身份的格栅十字。')
            return
        counter += 1
        destination = Path(output) / f'comparison_{counter:03d}'
        try:
            compare(run, annotations, destination)
        except Exception as exc:
            messagebox.showerror('对照失败', str(exc))
            return
        messagebox.showinfo('已保存对照', f'{destination}\n查看 report.md、comparison.png 和 summary.json。')
        print(f'Comparison saved: {destination}', flush=True)

    view_menu.bind('<<ComboboxSelected>>', redraw)
    box_menu.bind('<<ComboboxSelected>>', redraw)
    zoom_menu.bind('<<ComboboxSelected>>', redraw)
    schematic.bind('<Button-1>', select_cross)
    canvas.bind('<Button-1>', label)
    canvas.bind('<Motion>', magnify)
    items.bind('<<ListboxSelect>>', select_label)
    ttk.Button(bottom, text='删除列表选中点', command=delete).pack(side='left')
    ttk.Button(bottom, text='保存并生成三种 PnP 对照', command=evaluate).pack(side='left', padx=12)
    ttk.Button(bottom, text='保存并退出', command=lambda: (save(), root.destroy())).pack(side='right')
    root.protocol('WM_DELETE_WINDOW', lambda: (save(), root.destroy()))
    redraw()
    root.mainloop()
