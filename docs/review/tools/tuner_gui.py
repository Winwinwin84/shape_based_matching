"""tuner_gui.py - graphical front end for the setup tuner (tuner.py engine).

    python tuner_gui.py [workdir]

One window replaces the whole CLI flow:
  * Add images, drag thumbnails between All / Positives / Negatives
    (or right-click a thumbnail for move/crop/preview actions)
  * double-click a thumbnail to preview it full-size and crop the template
    from it (drag a rectangle; the crop also stores source.png + roi.txt so
    the context recipe is evaluated)
  * Tune: runs the exact same sweep as `tuner.py <workdir>` in a background
    thread, streams the report to the log pane, shows the config table with
    the safest / fastest / best picks highlighted, and writes the setup_*.yml
    files into the workdir (shm_setup format).

The grouping is written to <workdir>\\images\\pos|neg before each run, so the
workdir stays fully compatible with the CLI tool.
"""
import base64
import os
import queue
import shutil
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tuner

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
THUMB = 96          # thumbnail max dimension
CELL_W, CELL_H = 116, 132


def png_photo(mat, maxdim):
    """cv2 grayscale mat -> tk.PhotoImage (PNG via base64, no PIL needed)."""
    m = mat
    h, w = mat.shape[:2]
    if maxdim and max(h, w) > maxdim:
        s = maxdim / max(h, w)
        m = cv2.resize(mat, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.png', m)
    if not ok:
        raise RuntimeError('png encode failed')
    return tk.PhotoImage(data=base64.encodebytes(buf.tobytes()).decode('ascii'))


class GroupPanel(ttk.LabelFrame):
    """Scrollable thumbnail grid; a drop target for drags started anywhere."""

    def __init__(self, master, title, app):
        super().__init__(master, text=title)
        self.app = app
        self.items = {}          # path -> {'photo':.., 'tags': (img_tag, txt_tag)}
        self.canvas = tk.Canvas(self, width=3 * CELL_W + 8, height=3 * CELL_H + 8,
                                highlightthickness=0, bg='#fbfbfb')
        sb = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        sb.grid(row=0, column=1, sticky='ns')
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.canvas.bind('<ButtonPress-1>', self._on_press)
        self.canvas.bind('<Double-1>', self._on_double)
        self.canvas.bind('<Button-3>', self._on_right)

    def _on_press(self, ev):
        p = self.path_at(ev.x, ev.y)
        if p:
            self.app._drag_start(self, p, ev)

    def add(self, path, mat):
        if path in self.items:
            return
        photo = png_photo(mat, THUMB)
        tag = 'p%d' % len(self.items)
        t = self.canvas.create_image(0, 0, image=photo, anchor='nw', tags=('thumb', tag))
        txt = self.canvas.create_text(CELL_W // 2, THUMB + 16, width=CELL_W - 8,
                                      text=os.path.basename(path), anchor='n',
                                      font=('Segoe UI', 8), tags=('thumb', tag))
        self.items[path] = {'photo': photo, 'tags': (t, txt)}
        self._layout()

    def remove(self, path):
        it = self.items.pop(path, None)
        if it:
            for t in it['tags']:
                self.canvas.delete(t)
            self._layout()

    def paths(self):
        return list(self.items.keys())

    def path_at(self, x, y):
        for item in self.canvas.find_overlapping(x, y, x, y):
            tags = self.canvas.gettags(item)
            if 'thumb' in tags:
                tag = [t for t in tags if t.startswith('p') and t != 'thumb'][0]
                for p, it in self.items.items():
                    if tag in it['tags']:
                        return p
        return None

    def _layout(self):
        for i, it in enumerate(self.items.values()):
            r, c = divmod(i, 3)
            x, y = c * CELL_W + 4, r * CELL_H + 4
            self.canvas.coords(it['tags'][0], x, y)
            self.canvas.coords(it['tags'][1], x + CELL_W // 2, y + THUMB + 4)
        rows = max(1, -(-len(self.items) // 3))
        self.canvas.configure(scrollregion=(0, 0, 3 * CELL_W + 8, rows * CELL_H + 8))

    def _on_double(self, ev):
        p = self.path_at(ev.x, ev.y)
        if p:
            self.app.preview(p)

    def _on_right(self, ev):
        p = self.path_at(ev.x, ev.y)
        if not p:
            return
        m = tk.Menu(self, tearoff=0)
        for name, panel in (('All', self.app.all), ('Positives', self.app.pos), ('Negatives', self.app.neg)):
            if panel is not self:
                m.add_command(label=f'Move to {name}', command=lambda pn=panel: self.app.move(p, self, pn))
        m.add_command(label='Preview / crop template', command=lambda: self.app.preview(p))
        m.add_command(label='Remove from list', command=lambda: self.remove(p))
        m.tk_popup(ev.x_root, ev.y_root)


class CropDialog(tk.Toplevel):
    """Rubber-band template crop on a full image; returns original-pixel rect."""

    def __init__(self, master, mat, title):
        super().__init__(master)
        self.title(title)
        self.mat = mat
        h, w = mat.shape[:2]
        self.scale = min(1.0, 900.0 / max(h, w))
        disp = png_photo(mat, 900)
        self.disp = disp
        self.canvas = tk.Canvas(self, width=disp.width(), height=disp.height())
        self.canvas.pack()
        self.canvas.create_image(0, 0, image=disp, anchor='nw')
        self.rect = None
        self.x0 = self.y0 = None
        self.result = None
        self.canvas.bind('<ButtonPress-1>', self._press)
        self.canvas.bind('<B1-Motion>', self._motion)
        self.canvas.bind('<ButtonRelease-1>', self._release)
        bar = ttk.Frame(self)
        bar.pack(fill='x')
        ttk.Button(bar, text='Use this crop', command=self._ok).pack(side='right', padx=6, pady=6)
        ttk.Button(bar, text='Cancel', command=self.destroy).pack(side='right')
        ttk.Label(bar, text='drag a rectangle around the object').pack(side='left', padx=8)
        self.transient(master)
        self.grab_set()

    def _press(self, ev):
        self.x0, self.y0 = ev.x, ev.y
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(ev.x, ev.y, ev.x, ev.y, outline='red', width=2, dash=(4, 2))

    def _motion(self, ev):
        if self.rect:
            self.canvas.coords(self.rect, self.x0, self.y0, ev.x, ev.y)

    def _release(self, ev):
        if self.rect:
            self.canvas.coords(self.rect, self.x0, self.y0, ev.x, ev.y)
            self.x1, self.y1 = ev.x, ev.y

    def _ok(self):
        if self.rect is None or self.x0 is None:
            messagebox.showwarning('Crop', 'drag a rectangle first', parent=self)
            return
        s = self.scale
        x0, x1 = sorted((self.x0, getattr(self, 'x1', self.x0)))
        y0, y1 = sorted((self.y0, getattr(self, 'y1', self.y0)))
        x, y = int(x0 / s), int(y0 / s)
        w, h = int((x1 - x0) / s), int((y1 - y0) / s)
        w = min(w, self.mat.shape[1] - x)
        h = min(h, self.mat.shape[0] - y)
        if w < 16 or h < 16:
            messagebox.showwarning('Crop', 'crop too small (min 16x16)', parent=self)
            return
        self.result = (x, y, w, h)
        self.destroy()


class TunerApp:
    def __init__(self, root, workdir=None):
        self.root = root
        self.q = queue.Queue()
        self.mats = {}            # path -> grayscale cv2.Mat
        self.drag = None          # (source_panel, path, ghost)
        self.running = False
        root.title('shm.dll setup tuner')
        root.columnconfigure(0, weight=1)

        top = ttk.Frame(root)
        top.grid(row=0, column=0, sticky='ew', padx=6, pady=4)
        ttk.Label(top, text='Workdir:').grid(row=0, column=0)
        self.wd_var = tk.StringVar(value=workdir or '')
        ttk.Entry(top, textvariable=self.wd_var, width=52).grid(row=0, column=1, sticky='ew')
        ttk.Button(top, text='Browse...', command=self.browse_wd).grid(row=0, column=2, padx=2)
        ttk.Button(top, text='New...', command=self.new_wd).grid(row=0, column=3)
        ttk.Label(top, text='class:').grid(row=1, column=0, pady=(4, 0))
        self.cls_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.cls_var, width=20).grid(row=1, column=1, sticky='w', pady=(4, 0))
        self.grid_var = tk.StringVar(value='quick')
        ttk.Radiobutton(top, text='quick grid', variable=self.grid_var, value='quick').grid(row=1, column=2, pady=(4, 0))
        ttk.Radiobutton(top, text='full grid', variable=self.grid_var, value='full').grid(row=1, column=3, pady=(4, 0))
        ttk.Button(top, text='Add images...', command=self.add_images).grid(row=1, column=4, padx=2, pady=(4, 0))

        self.tpl_label = ttk.Label(root, text='template: none - double-click an image to crop one')
        self.tpl_label.grid(row=1, column=0, sticky='w', padx=8)

        panels = ttk.Frame(root)
        panels.grid(row=2, column=0, sticky='nsew', padx=6)
        self.all = GroupPanel(panels, 'All images (drag to a group)', self)
        self.pos = GroupPanel(panels, 'Positives - part present', self)
        self.neg = GroupPanel(panels, 'Negatives - no part', self)
        for i, p in enumerate((self.all, self.pos, self.neg)):
            p.grid(row=0, column=i, sticky='nsew', padx=4)
            panels.columnconfigure(i, weight=1)

        actions = ttk.Frame(root)
        actions.grid(row=3, column=0, sticky='ew', padx=6, pady=4)
        self.tune_btn = ttk.Button(actions, text='Tune', command=self.start_tune)
        self.tune_btn.pack(side='left')
        ttk.Button(actions, text='Open workdir', command=self.open_wd).pack(side='left', padx=4)
        ttk.Button(actions, text='Open gt.json', command=self.open_gt).pack(side='left')
        self.status = ttk.Label(actions, text='')
        self.status.pack(side='right')

        bottom = ttk.PanedWindow(root, orient='vertical')
        bottom.grid(row=4, column=0, sticky='nsew', padx=6, pady=(0, 6))
        root.rowconfigure(4, weight=1)
        tree_frame = ttk.Frame(bottom)
        cols = ('recipe', 'step', 'depth', 'feat', 'recall', 'min_pos', 'confuser', 'margin', 'gate', 'ms', 'pick')
        self.tree = ttk.Treeview(tree_frame, columns=cols, show='headings', height=7)
        widths = (70, 40, 50, 45, 60, 65, 70, 60, 55, 60, 130)
        for c, w in zip(cols, widths):
            self.tree.heading(c, text={'recipe': 'recipe', 'step': 'angle step', 'depth': 'pyr depth',
                                        'feat': 'features', 'recall': 'recall %', 'min_pos': 'min true',
                                        'confuser': 'max confuser', 'margin': 'margin', 'gate': 'gate',
                                        'ms': 'ms', 'pick': 'suggestion'}[c])
            self.tree.column(c, width=w, anchor='center')
        self.tree.tag_configure('pick', background='#d8f0d0')
        self.tree.pack(fill='both', expand=True)
        bottom.add(tree_frame, weight=1)
        self.log = tk.Text(bottom, height=8, state='disabled', font=('Consolas', 9))
        bottom.add(self.log, weight=1)

        root.bind('<B1-Motion>', self._drag_motion)
        root.bind('<ButtonRelease-1>', self._drag_release)
        root.minsize(1000, 760)
        if workdir:
            self.load_workdir_state()
        root.after(120, self.poll)

    # ------------------------------------------------------------------ workdir
    def wd(self):
        return self.wd_var.get().strip()

    def browse_wd(self):
        d = filedialog.askdirectory(title='tuner workdir')
        if d:
            self.wd_var.set(d)
            self.load_workdir_state()

    def new_wd(self):
        d = filedialog.askdirectory(title='choose parent folder for a new workdir')
        if not d:
            return
        wd = os.path.join(d, 'tuner_job')
        os.makedirs(os.path.join(wd, 'images', 'pos'), exist_ok=True)
        os.makedirs(os.path.join(wd, 'images', 'neg'), exist_ok=True)
        self.wd_var.set(wd)
        self.log_line(f'created workdir {wd}')

    def load_workdir_state(self):
        wd = self.wd()
        if not wd or not os.path.isdir(wd):
            return
        if not self.cls_var.get():
            self.cls_var.set(os.path.basename(wd))
        for sub, panel in (('pos', self.pos), ('neg', self.neg)):
            for p in tuner.glob_images(os.path.join(wd, 'images', sub)):
                self.add_image(p, panel)
        self.update_tpl_label()

    def update_tpl_label(self):
        wd = self.wd()
        tp = os.path.join(wd, 'template.png') if wd else ''
        if tp and os.path.exists(tp):
            t = cv2.imread(tp, cv2.IMREAD_GRAYSCALE)
            ctx = 'yes' if (os.path.exists(os.path.join(wd, 'source.png'))
                            and os.path.exists(os.path.join(wd, 'roi.txt'))) else 'no'
            self.tpl_label.config(text=f'template: {t.shape[1]}x{t.shape[0]} | context recipe: {ctx}')
        else:
            self.tpl_label.config(text='template: none - double-click an image to crop one')

    # ------------------------------------------------------------------ images
    def add_images(self):
        files = filedialog.askopenfilenames(
            title='example images', filetypes=[('images', ' '.join('*' + e for e in IMG_EXT)), ('all', '*.*')])
        for f in files:
            self.add_image(f, self.all)

    def add_image(self, path, panel):
        path = os.path.normpath(path)
        if path in self.mats:
            return
        mat = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mat is None:
            self.log_line(f'cannot read {path}')
            return
        self.mats[path] = mat
        panel.add(path, mat)

    def move(self, path, src, dst):
        src.remove(path)
        mat = self.mats[path]
        dst.add(path, mat)

    def panel_of(self, path):
        for p in (self.all, self.pos, self.neg):
            if path in p.items:
                return p
        return None

    # ------------------------------------------------------------------ drag
    def _drag_start(self, panel, path, ev):
        ghost = tk.Toplevel(self.root)
        ghost.overrideredirect(True)
        ghost.attributes('-topmost', True)
        tk.Label(ghost, text=os.path.basename(path), bg='#ffe9a8', relief='raised').pack()
        ghost.geometry(f'+{ev.x_root + 12}+{ev.y_root + 12}')
        self.drag = (panel, path, ghost)

    def _drag_motion(self, ev):
        if self.drag:
            self.drag[2].geometry(f'+{ev.x_root + 12}+{ev.y_root + 12}')

    def _drag_release(self, ev):
        if not self.drag:
            return
        panel, path, ghost = self.drag
        self.drag = None
        ghost.destroy()
        target = self.panel_at(ev.x_root, ev.y_root)
        if target and target is not panel:
            self.move(path, panel, target)

    def panel_at(self, x, y):
        try:
            w = self.root.winfo_containing(x, y)
        except (KeyError, tk.TclError):
            return None
        while w is not None:
            for p in (self.all, self.pos, self.neg):
                if w is p or w is p.canvas:
                    return p
            w = getattr(w, 'master', None)
        return None

    # ------------------------------------------------------------------ preview/crop
    def preview(self, path):
        win = tk.Toplevel(self.root)
        win.title(os.path.basename(path))
        photo = png_photo(self.mats[path], 1000)
        cv_ = tk.Canvas(win, width=photo.width(), height=photo.height())
        cv_.pack()
        cv_.create_image(0, 0, image=photo, anchor='nw')
        cv_.image = photo
        ttk.Button(win, text='Crop template from this image...',
                   command=lambda: self.crop_from(path)).pack(pady=4)

    def crop_from(self, path):
        wd = self.wd()
        if not wd or not os.path.isdir(wd):
            messagebox.showwarning('Tuner', 'choose a workdir first')
            return
        dlg = CropDialog(self.root, self.mats[path], f'crop template - {os.path.basename(path)}')
        self.root.wait_window(dlg)
        if dlg.result:
            x, y, w, h = dlg.result
            tuner.save_crop(wd, self.mats[path], x, y, w, h, os.path.basename(path))
            self.update_tpl_label()
            self.log_line(f'crop saved: template.png {w}x{h} from {os.path.basename(path)} (source.png + roi.txt written)')

    # ------------------------------------------------------------------ tune
    def start_tune(self):
        if self.running:
            return
        wd = self.wd()
        if not wd or not os.path.isdir(wd):
            messagebox.showwarning('Tuner', 'choose a workdir first')
            return
        if not os.path.exists(os.path.join(wd, 'template.png')):
            messagebox.showwarning('Tuner', 'crop the template first (double-click an image)')
            return
        if not self.pos.paths():
            messagebox.showwarning('Tuner', 'drag at least one image into Positives')
            return
        # sync grouping to the workdir (CLI-compatible layout). Files already
        # in place (e.g. loaded from this workdir) are kept, not re-copied.
        for sub, panel in (('pos', self.pos), ('neg', self.neg)):
            d = os.path.join(wd, 'images', sub)
            os.makedirs(d, exist_ok=True)
            want = {os.path.basename(p): p for p in panel.paths()}
            for f in os.listdir(d):
                fp = os.path.join(d, f)
                if os.path.isfile(fp) and f not in want:
                    os.remove(fp)
            for name, src in want.items():
                dst = os.path.join(d, name)
                if os.path.normpath(src) != os.path.normpath(dst):
                    shutil.copyfile(src, dst)
        self.running = True
        self.tune_btn.config(state='disabled')
        self.status.config(text='tuning...')
        cls = self.cls_var.get().strip() or None
        grid = self.grid_var.get()
        threading.Thread(target=self._worker, args=(wd, grid, cls), daemon=True).start()

    def _worker(self, wd, grid, cls):
        try:
            rows, picks = tuner.run_tuning(wd, grid, cls, log=lambda s: self.q.put(('log', s)))
            self.q.put(('done', (rows, picks)))
        except Exception as e:  # SetupError / DLL errors -> show, never crash the UI
            self.q.put(('error', str(e)))

    def poll(self):
        try:
            while True:
                try:
                    msg = self.q.get_nowait()
                except queue.Empty:
                    break
                if not (isinstance(msg, tuple) and len(msg) == 2):
                    self.log_line('(discarded malformed queue message)')
                    continue
                kind, payload = msg
                if kind == 'log':
                    self.log_line(payload)
                elif kind == 'error':
                    self.finish_tune()
                    self.log_line(f'ERROR: {payload}')
                    messagebox.showerror('Tuner', payload)
                elif kind == 'done':
                    rows, picks = payload
                    self.fill_tree(rows, picks)
                    self.finish_tune()
                    self.status.config(text='done - setup files written to the workdir' if picks else 'done - no qualifying config')
        except queue.Empty:
            pass
        self.root.after(120, self.poll)

    def finish_tune(self):
        self.running = False
        self.tune_btn.config(state='normal')

    def fill_tree(self, rows, picks):
        self.tree.delete(*self.tree.get_children())
        pick_labels = {}
        if picks:
            for tag, r in picks.items():
                key = (r['recipe'], r['step'], r['depth'], r['features'])
                pick_labels.setdefault(key, []).append(tag)
        for r in rows:
            key = (r['recipe'], r['step'], r['depth'], r['features'])
            label = ', '.join(pick_labels.get(key, []))
            self.tree.insert('', 'end', values=(r['recipe'], r['step'], r['depth'], r['features'], r['recall'],
                                                r['min_pos'], r['max_confuser'], r['margin'], r['gate'],
                                                r['time_ms_med'], label),
                             tags=('pick',) if label else ())

    # ------------------------------------------------------------------ misc
    def log_line(self, s):
        self.log.config(state='normal')
        self.log.insert('end', s + '\n')
        self.log.see('end')
        self.log.config(state='disabled')

    def open_wd(self):
        if self.wd() and os.path.isdir(self.wd()):
            os.startfile(self.wd())

    def open_gt(self):
        p = os.path.join(self.wd(), 'gt.json') if self.wd() else ''
        if os.path.exists(p):
            os.startfile(p)
        else:
            messagebox.showinfo('Tuner', 'gt.json appears after the first Tune run')


def main():
    root = tk.Tk()
    try:
        style = ttk.Style(root)
        if 'vista' in style.theme_names():
            style.theme_use('vista')
    except tk.TclError:
        pass
    TunerApp(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()


if __name__ == '__main__':
    main()
