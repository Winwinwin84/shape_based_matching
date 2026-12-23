"""tuner_gui.py — Bitmap Pattern Matching / Sweep Tuner: graphical setup tuner for shm.dll.

    python tuner_gui.py [workdir]

Rebuilt from scratch as a guided, dark-themed workstation tool on top of the
same tuner.py engine (one sweep implementation, CLI unchanged).

Workflow
  1. pick a workdir, class name, grid
  2. Add images, drag thumbnails between All / Positives / Negatives
  3. double-click a positive -> rubber-band crop with move / resize / rotate
     handles (a rotated crop is de-rotated into an upright template)
  4. Tune -> the sweep runs in a worker thread; the results page shows the
     config table with margin bars and the SAFEST / FASTEST / BEST cards
  5. the best config is verified automatically on every example image:
     per-image score, position/angle error vs GT, extra detections, and an
     overlay viewer with the matched boxes drawn on the frames
  6. setup_*.yml + report.csv land in the workdir (shm_setup format);
     "Save config as..." exports the selected pick under your own name,
     with the pngs it references copied next to it (self-contained folder)

No dependencies beyond Python + OpenCV (thumbnails/overlays go cv2 -> PNG ->
tk.PhotoImage; no PIL). Grouping is synced to <workdir>\\images\\pos|neg before
each run, so workdirs stay fully CLI-compatible.
"""
import base64
import filecmp
import json
import math
import os
import queue
import shutil
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tuner

# --------------------------------------------------------------------------- theme
# Palettes are plain dicts; apply_theme() copies one into the module globals, so
# every widget built afterwards picks up the new colors. toggle_theme() rebuilds
# the whole UI to make the switch take effect everywhere at once.
DARK = dict(BG='#0f141a', PANEL='#151c25', CARD='#1b2431', CARD2='#222e3d',
            BORDER='#2b3849', TEXT='#e8eef5', MUTED='#8fa0b3', DIM='#5d6b7c',
            ACCENT='#4da3ff', ACCENT2='#2f7fe0', OK='#39d98a', WARN='#ffb454',
            ERR='#ff6b6b', POS='#39d98a', NEG='#ff8a5c', GOLD='#ffd166',
            FIELD='#0b1016', ACCENT_FG='#06121f', ACCENT_HOVER='#77b9ff')
LIGHT = dict(BG='#eef1f5', PANEL='#e3e9f0', CARD='#ffffff', CARD2='#e7edf4',
             BORDER='#c0cad6', TEXT='#17212d', MUTED='#54677c', DIM='#8394a6',
             ACCENT='#1d6fd0', ACCENT2='#1558a8', OK='#0c8a54', WARN='#9c5f00',
             ERR='#c23131', POS='#0c8a54', NEG='#b04e00', GOLD='#6b5200',
             FIELD='#ffffff', ACCENT_FG='#ffffff', ACCENT_HOVER='#3d8ce8')

THEME_FILE = os.path.join(os.path.expandvars('%LOCALAPPDATA%'), 'shm_tuner', 'theme.txt')


def load_theme():
    try:
        with open(THEME_FILE) as f:
            t = f.read().strip()
        return t if t in ('dark', 'light') else 'dark'
    except OSError:
        return 'dark'


def save_theme(name):
    try:
        os.makedirs(os.path.dirname(THEME_FILE), exist_ok=True)
        with open(THEME_FILE, 'w') as f:
            f.write(name)
    except OSError:
        pass


def apply_theme(name):
    globals().update(DARK if name == 'dark' else LIGHT)


apply_theme('dark')

FONT      = ('Segoe UI', 10)
FONT_SM   = ('Segoe UI', 9)
FONT_BOLD = ('Segoe UI Semibold', 10)
FONT_H2   = ('Segoe UI Semibold', 12)
FONT_TITLE= ('Segoe UI Semibold', 15)
FONT_BIG  = ('Segoe UI Semibold', 20)
FONT_MONO = ('Consolas', 9)

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
THUMB = 104
CELL_W, CELL_H = 120, 150

# Sidebar brand lines: per font size, (distance from the label's own y to the
# ink top, ink height from cap top to descender bottom), in px. Measured from
# the rendered app; Tk is not DPI-aware so these 96 dpi metrics hold at any
# Windows display scaling. Used to align the text block to the logo mark.
BRAND_INK = {16: (8.8, 21.2), 11: (5.6, 14.4), 10: (5.6, 11.4)}
BRAND_GAP_MIN = 4.0   # minimum equal gap between two brand lines, px


def png_photo(mat, maxdim=0):
    m = mat
    h, w = mat.shape[:2]
    if maxdim and max(h, w) > maxdim:
        s = maxdim / max(h, w)
        m = cv2.resize(mat, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.png', m)
    if not ok:
        raise RuntimeError('png encode failed')
    return tk.PhotoImage(data=base64.encodebytes(buf.tobytes()).decode('ascii'))


def thumb_photo(mat, gt=None, maxdim=THUMB):
    """Thumbnail with an optional GT crosshair burned in."""
    h, w = mat.shape[:2]
    s = min(1.0, maxdim / max(h, w))
    m = cv2.resize(mat, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else mat.copy()
    m = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    if gt:
        c = (int(round(gt[0] * s)), int(round(gt[1] * s)))
        cv2.drawMarker(m, c, (0, 0, 0), cv2.MARKER_CROSS, 13, 3)
        cv2.drawMarker(m, c, (130, 225, 90), cv2.MARKER_CROSS, 11, 1)
        cv2.circle(m, c, 8, (130, 225, 90), 1, cv2.LINE_AA)
    return png_photo(m)


LOGO_FILE = 'bitmap_logo.png'


def logo_file():
    """Locate the company logo: bundled in the frozen exe, else next to the script."""
    cands = []
    if getattr(sys, 'frozen', False):
        cands += [os.path.join(getattr(sys, '_MEIPASS', ''), LOGO_FILE),
                  os.path.join(os.path.dirname(sys.executable), LOGO_FILE)]
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), LOGO_FILE))
    for p in cands:
        if p and os.path.exists(p):
            return p
    return None


def logo_photo(width=0):
    """Company logo as a PhotoImage (alpha preserved). The resize goes through
    cv2 INTER_AREA because Tk's own subsample would alias the wordmark away.
    Returns None when the file is missing (text branding still shows)."""
    p = logo_file()
    if not p:
        return None
    try:
        m = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if m is None:
            return None
        if m.ndim == 2:
            m = cv2.cvtColor(m, cv2.COLOR_GRAY2BGRA)
        elif m.shape[2] == 3:
            m = cv2.cvtColor(m, cv2.COLOR_BGR2BGRA)
        if width and m.shape[1] != width:
            h = max(1, int(round(m.shape[0] * width / m.shape[1])))
            m = cv2.resize(m, (width, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.png', m)
        if not ok:
            return None
        return tk.PhotoImage(data=base64.encodebytes(buf.tobytes()).decode('ascii'))
    except Exception:
        return None


def logo_inset():
    """Fraction of the logo image that is transparent border on each side, as
    (left, top, right, bottom). The grid mark is drawn inside a square canvas
    with transparent padding, so the visible mark is smaller than the label
    that shows it; the brand text has to line up with the mark, not the canvas.
    Returns None when the file is missing."""
    p = logo_file()
    if not p:
        return None
    try:
        m = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if m is None:
            return None
        alpha = (m if m.ndim == 2 else m[:, :, 3])
        solid = (alpha > 200).astype('uint8')
        ys, xs = np.nonzero(solid)
        if not len(xs):
            return None
        h, w = alpha.shape
        return (xs.min() / w, ys.min() / h, (w - 1 - xs.max()) / w, (h - 1 - ys.max()) / h)
    except Exception:
        return None


def round_rect(cv, x0, y0, x1, y1, r, **kw):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0),
                       (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for i in range(9):
            a = math.radians(a0 + i * 90 / 8)
            pts.extend((cx + r * math.cos(a), cy + r * math.sin(a)))
    return cv.create_polygon(pts, **kw)


def draw_pose(img, x, y, ang, tw, th, color, label=None, arrow_len=0.0, thickness=2):
    """Rotated template box + optional orientation arrow. Same convention as
    the dataset overlays: RotatedRect(..., -ang), arrow along edge d1-d0."""
    ov = cv2.RotatedRect((float(x), float(y)), (float(tw), float(th)), float(-ang))
    v = cv2.boxPoints(ov).astype(np.int32)
    cv2.polylines(img, [v], True, color, thickness + 2)
    cv2.polylines(img, [v], True, (0, 0, 0), 1)
    if arrow_len > 0:
        d = ov.points()
        e = d[1] - d[0]
        n = math.hypot(e[0], e[1]) or 1.0
        tip = (int(x + e[0] / n * arrow_len), int(y + e[1] / n * arrow_len))
        cv2.arrowedLine(img, (int(x), int(y)), tip, color, 2, tipLength=0.25)
    if label:
        cv2.putText(img, label, (int(x) - 40, int(y) - int(th) // 2 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- engine: verify
def verify_config(cfg, gate, tpl, src, roi, pos, neg, gt):
    """Train cfg, score every example image at the calibrated gate.
    cfg carries the sweep constraints: angle_start/angle_extent are trained
    into the model; target_qty (default 1) is the number of matches expected
    above the gate on every positive image (negatives expect 0).
    Returns (pos_rows, neg_rows, overlays)."""
    qty = int(cfg.get('target_qty', 1))
    h = tuner.shm.shm_create()
    try:
        tuner.train(h, cfg, tpl, src, roi)
        tw, th = tpl.shape[1], tpl.shape[0]
        pos_rows, overlays = [], []
        for name, gray in pos:
            dets, dt = tuner.find(h, gray, b'C')          # all candidates
            above = [d for d in dets if d[3] >= gate]
            top = above[0] if above else (dets[0] if dets else None)
            g = gt.get(name)
            if above and g:
                cand = min(above, key=lambda d: math.hypot(d[0] - g[0], d[1] - g[1]))
            else:
                cand = top if g else None
            dxy = math.hypot(cand[0] - g[0], cand[1] - g[1]) if cand else None
            dang = tuner.candiff(cand[2] - g[2]) if cand else None
            gt_ok = bool(above and cand and dxy <= tuner.POS_TOL and dang <= tuner.ANG_TOL)
            n_above = len(above)
            qty_ok = n_above == qty
            pos_rows.append({'name': name, 'score': top[3] if top else 0.0, 'dxy': dxy,
                             'dang': dang, 'n_above': n_above, 'qty': qty, 'gt_ok': gt_ok,
                             'qty_ok': qty_ok, 'ok': gt_ok and qty_ok, 'ms': dt})
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for d in above:
                draw_pose(bgr, d[0], d[1], d[2], tw, th, (255, 170, 60), f'{d[3]:.1f}')
            if g:
                draw_pose(bgr, g[0], g[1], g[2], tw, th, (80, 220, 130), 'GT',
                          arrow_len=min(90.0, 0.55 * max(tw, th)))
            hdr = f'gate {gate:.1f} | {n_above}/{qty} above'
            if above:
                hdr += f' | top {top[3]:.1f}'
            cv2.putText(bgr, hdr, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 238, 245), 1, cv2.LINE_AA)
            sub = (f'{top[3]:.1f} pts' if top else 'no match') + f' | matches {n_above}/{qty}' + \
                  (f' | dpos {dxy:.2f} px | dang {dang:.2f} deg' if dxy is not None else '')
            overlays.append((name, bgr, sub))
        neg_rows = []
        for name, gray in neg:
            dets, dt = tuner.find(h, gray, b'C')
            above = [d for d in dets if d[3] >= gate]
            neg_rows.append({'name': name, 'score': max((d[3] for d in dets), default=0.0),
                             'n_above': len(above), 'ms': dt})
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for d in above:
                draw_pose(bgr, d[0], d[1], d[2], tw, th, (255, 107, 107), f'{d[3]:.1f}')
            cv2.putText(bgr, f'negative frame | gate {gate:.1f} | {len(above)} above (target 0)', (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 238, 245), 1, cv2.LINE_AA)
            overlays.append((name, bgr, f'max {max((d[3] for d in dets), default=0.0):.1f} | '
                                        f'{len(above)} above gate'))
        return pos_rows, neg_rows, overlays
    finally:
        tuner.shm.shm_destroy(h)


# --------------------------------------------------------------------------- widgets
class ThemeSwitch(tk.Canvas):
    """Slider toggle for the dark theme: knob right = dark, knob left = light.
    Click anywhere on it to flip. Track and knob follow the active theme, and
    the whole UI is rebuilt on a flip anyway (see TunerApp.toggle_theme)."""
    W, H = 38, 18

    def __init__(self, master, on, command=None):
        super().__init__(master, width=self.W, height=self.H, bg=PANEL,
                         highlightthickness=0, bd=0, cursor='hand2')
        self.command = command
        self.on = on
        self.bind('<Button-1>', self.flip)
        self.redraw()

    def flip(self, _=None):
        self.on = not self.on
        self.redraw()
        if self.command:
            self.command()

    def redraw(self):
        self.delete('all')
        round_rect(self, 0, 0, self.W - 1, self.H - 1, (self.H - 1) / 2.0,
                   fill=ACCENT if self.on else BORDER, outline='')
        r = (self.H - 8) / 2.0
        cx = (self.W - 1 - r - 2) if self.on else (2 + r)
        self.create_oval(cx - r, (self.H - 1) / 2.0 - r, cx + r, (self.H - 1) / 2.0 + r,
                         fill='#ffffff' if self.on else MUTED, outline='')


class ScrollFrame(tk.Frame):
    """Vertical scrollable frame (dark)."""

    def __init__(self, master, bg=BG):
        super().__init__(master, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        sb = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.sb = sb
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor='nw')
        self.inner.bind('<Configure>', lambda e: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.bind('<Enter>', lambda e: self.canvas.bind_all('<MouseWheel>', self._wheel))
        self.canvas.bind('<Leave>', lambda e: self.canvas.unbind_all('<MouseWheel>'))

    def _wheel(self, ev):
        self.canvas.yview_scroll(int(-ev.delta / 120), 'units')


class ThumbGrid(tk.Frame):
    """Thumbnail grid with drag-and-drop between grids, hover, GT badges."""

    def __init__(self, master, title, accent, app, cols=2):
        super().__init__(master, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        self.app = app
        self.accent = accent
        self.cols = cols          # column count, recomputed from the width below
        self._cw = 0              # canvas width the current layout was built for
        self.items = {}          # path -> {'photo', 'tag', 'items', 'badge'}
        self.tagmap = {}         # tag -> path
        self._seq = 0
        self.hover = None        # path under the cursor (for Delete key)
        head = tk.Frame(self, bg=CARD)
        head.pack(fill='x', padx=10, pady=(8, 4))
        self.dot = tk.Canvas(head, width=10, height=10, bg=CARD, highlightthickness=0)
        self.dot.create_oval(1, 1, 9, 9, fill=accent, outline='')
        self.dot.pack(side='left')
        self.title_lbl = tk.Label(head, text=title, bg=CARD, fg=TEXT, font=FONT_BOLD)
        self.title_lbl.pack(side='left', padx=6)
        self.count = tk.Label(head, text='0', bg=CARD2, fg=MUTED, font=FONT_SM, padx=6)
        self.count.pack(side='right')
        self.canvas = tk.Canvas(self, bg=CARD, highlightthickness=0, bd=0)
        sb = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side='left', fill='both', expand=True, padx=(6, 0), pady=(0, 8))
        sb.pack(side='right', fill='y', pady=(0, 8))
        self.canvas.bind('<ButtonPress-1>', self._press)
        self.canvas.bind('<Double-1>', self._double)
        self.canvas.bind('<Button-3>', self._right)
        self.canvas.bind('<Motion>', self._hover)
        self.canvas.bind('<Enter>', lambda e: self.canvas.bind_all('<MouseWheel>', self._wheel))
        self.canvas.bind('<Leave>', self._leave)
        self.canvas.bind('<Configure>', self._reflow)
        self._hover_tag = None

    # -- content ------------------------------------------------------------
    def add(self, path, mat, gt=None):
        if path in self.items:
            return
        photo = thumb_photo(mat, gt)
        self._seq += 1
        tag = f'p{self._seq}'
        self.tagmap[tag] = path
        it = {'photo': photo, 'tag': tag, 'items': [], 'badge': None}
        # image, hover frame, name, optional GT badge (background rect + text)
        it['items'].append(self.canvas.create_image(0, 0, image=photo, anchor='nw', tags=('thumb', tag)))
        it['items'].append(self.canvas.create_rectangle(0, 0, 0, 0, outline='', width=2,
                                                        state='hidden', tags=('thumb', tag, 'frame')))
        name = os.path.basename(path)
        it['items'].append(self.canvas.create_text(CELL_W // 2, THUMB + 12, width=CELL_W - 10, text=name,
                                                   anchor='n', font=FONT_SM, fill=TEXT, tags=('thumb', tag, 'name')))
        if gt:
            bg = self.canvas.create_rectangle(0, 0, 0, 0, fill=FIELD, outline='', tags=('thumb', tag, 'badge'))
            tx = self.canvas.create_text(0, 0, anchor='ne', text=f'GT {gt[3]:.0f}',
                                         font=('Segoe UI', 8), fill=OK, tags=('thumb', tag, 'badge'))
            it['badge'] = (bg, tx)
        self.items[path] = it
        self._layout()

    def remove(self, path):
        it = self.items.pop(path, None)
        if it:
            self.tagmap.pop(it['tag'], None)
            for t in it['items'] + (list(it['badge']) if it['badge'] else []):
                self.canvas.delete(t)
            if self.hover == path:
                self.hover = None
            self._layout()

    def paths(self):
        return list(self.items.keys())

    def refresh_badges(self, gt):
        """Rebuild thumbnails so GT crosshairs/scores appear or disappear."""
        for path in list(self.items):
            mat = self.app.mats.get(path)
            if mat is None:
                continue
            self.remove(path)
            self.add(path, mat, gt.get(os.path.basename(path)))

    def _reflow(self, ev=None):
        """How many thumbnails fit per row follows the panel width, so resizing
        the window re-arranges the grid instead of leaving the columns fixed.
        Only relayouts when the count actually changes."""
        w = ev.width if ev is not None else self.canvas.winfo_width()
        if w < 2 * CELL_W:          # not mapped yet (or a 1 px configure)
            return
        cols = max(1, (w - 16) // CELL_W)
        if w == self._cw and cols == self.cols:
            return
        self._cw, self.cols = w, cols
        self._layout()

    def _layout(self):
        # the block is centred in the panel when the width leaves spare room
        x0 = max(8, (self._cw - self.cols * CELL_W) // 2 + 4) if self._cw else 8
        for i, it in enumerate(self.items.values()):
            r, c = divmod(i, self.cols)
            x, y = x0 + c * CELL_W, r * CELL_H + 8
            pw, ph = it['photo'].width(), it['photo'].height()
            self.canvas.coords(it['items'][0], x, y)                          # image
            self.canvas.coords(it['items'][1], x - 3, y - 3, x + pw + 3, y + ph + 3)   # hover frame
            self.canvas.coords(it['items'][2], x + pw // 2, y + ph + 8)       # name
            self.canvas.itemconfigure(it['items'][2], width=THUMB + 6)
            if it['badge']:
                bg, tx = it['badge']
                self.canvas.coords(tx, x + pw - 4, y + 4)
                bb = self.canvas.bbox(tx)
                if bb:
                    self.canvas.coords(bg, bb[0] - 3, bb[1] - 1, bb[2] + 3, bb[3] + 1)
        rows = max(1, -(-len(self.items) // self.cols))
        self.canvas.configure(scrollregion=(0, 0, max(self.cols * CELL_W + 12, self._cw),
                                            rows * CELL_H + 4))
        self.count.config(text=str(len(self.items)))

    # -- interaction --------------------------------------------------------
    def path_at(self, x, y):
        # event coordinates are viewport-relative; items live in canvas coords
        x = self.canvas.canvasx(x)
        y = self.canvas.canvasy(y)
        for item in self.canvas.find_overlapping(x, y, x, y):
            for t in self.canvas.gettags(item):
                p = self.tagmap.get(t)
                if p is not None:
                    return p
        return None

    def _press(self, ev):
        self.canvas.focus_set()
        p = self.path_at(ev.x, ev.y)
        if p:
            self.app.drag_start(self, p, ev)

    def _double(self, ev):
        p = self.path_at(ev.x, ev.y)
        if p:
            self.app.drag_cancel()
            self.app.crop_from(p)

    def _right(self, ev):
        p = self.path_at(ev.x, ev.y)
        if not p:
            return
        m = tk.Menu(self, tearoff=0, bg=CARD2, fg=TEXT, activebackground=ACCENT2,
                    activeforeground=ACCENT_FG, bd=0)
        for name, panel in (('All', self.app.g_all), ('Positives', self.app.g_pos), ('Negatives', self.app.g_neg)):
            if panel is not self:
                m.add_command(label=f'Move to {name}', command=lambda pn=panel: self.app.move(p, self, pn))
        m.add_command(label='Crop template from this image', command=lambda: self.app.crop_from(p))
        m.add_command(label='Preview', command=lambda: self.app.preview(p))
        m.add_separator()
        m.add_command(label='Remove from list', command=lambda: self.app.drop(p))
        m.tk_popup(ev.x_root, ev.y_root)

    def _hover(self, ev):
        p = self.path_at(ev.x, ev.y)
        self.hover = p
        tag = self.items[p]['tag'] if p else None
        if tag != self._hover_tag:
            if self._hover_tag:
                for t in self.items:
                    if self.items[t]['tag'] == self._hover_tag:
                        self.canvas.itemconfigure(self.items[t]['items'][1], state='hidden')
                        self.canvas.itemconfigure(self.items[t]['items'][2], fill=TEXT)
                        break
            if tag:
                self.canvas.itemconfigure(self.items[p]['items'][1], state='normal',
                                          outline=ACCENT, width=2)
                self.canvas.itemconfigure(self.items[p]['items'][2], fill=ACCENT)
            self._hover_tag = tag

    def _leave(self, ev):
        self.canvas.unbind_all('<MouseWheel>')
        self.hover = None
        if self._hover_tag:
            for it in self.items.values():
                if it['tag'] == self._hover_tag:
                    self.canvas.itemconfigure(it['items'][1], state='hidden')
                    self.canvas.itemconfigure(it['items'][2], fill=TEXT)
                    break
            self._hover_tag = None

    def _wheel(self, ev):
        self.canvas.yview_scroll(int(-ev.delta / 120), 'units')


def _wrap180(a):
    a = ((a + 180.0) % 360.0) - 180.0
    return 180.0 if a == -180.0 else a


class CropDialog(tk.Toplevel):
    """Template crop: rubber-band, then move / resize / rotate the rectangle.

    The rectangle is stored in display pixels as centre + size + angle
    (degrees, counter-clockwise on screen). The outside shading is drawn as
    four vector stipple half-planes, so dragging stays fluid at any size and
    angle. The caller receives the rectangle in source pixels and
    tuner.save_rotated_crop() de-rotates the frame into an upright template."""

    PAD = 42          # canvas margin around the photo (room for handles/knob)
    KNOB_OFF = 28     # rotation knob distance above the top edge
    MIN_SRC = 16      # smallest crop side in source pixels

    def __init__(self, master, mat, title):
        super().__init__(master)
        self.configure(bg=BG)
        self.title(title)
        self.mat = mat
        h, w = mat.shape[:2]
        maxdim = int(min(1040, max(360, self.winfo_screenheight() * 0.80 - 2 * self.PAD)))
        self.photo = png_photo(mat, maxdim)
        self.cw, self.ch = self.photo.width(), self.photo.height()
        self.scale = self.cw / float(w)
        self.minw = self.minh = self.MIN_SRC * self.scale
        pad = self.PAD
        self.canvas = tk.Canvas(self, width=self.cw + 2 * pad, height=self.ch + 2 * pad,
                                bg=FIELD, highlightthickness=0, cursor='crosshair')
        self.canvas.pack(padx=12, pady=(12, 6))
        self.canvas.create_image(pad, pad, image=self.photo, anchor='nw')
        self.canvas.image = self.photo
        self.cx = self.cy = None       # rectangle centre (display px, image coords)
        self.rw = self.rh = 0.0        # size along its own axes
        self.ang = 0.0                 # degrees, counter-clockwise on screen
        self.drag = None
        self._pend = None              # newest queued drag position (coalesced)
        self._pend_job = None
        self.preview = None            # rubber-band rect while creating a new one
        self.hover_hit = None
        self.ov_ids = {}
        self.canvas.bind('<ButtonPress-1>', self._press)
        self.canvas.bind('<B1-Motion>', self._motion)
        self.canvas.bind('<ButtonRelease-1>', self._release)
        self.canvas.bind('<Motion>', self._hover)
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill='x', padx=12, pady=(0, 12))
        info = tk.Frame(bar, bg=BG)
        info.pack(side='left')
        self.size_lbl = tk.Label(info, text='drag a rectangle around the object', bg=BG, fg=MUTED,
                                 font=FONT_SM)
        self.size_lbl.pack(anchor='w')
        tk.Label(info, text='drag outside = new crop  ·  inside = move  ·  handles = resize  ·  '
                            'knob / ← → = rotate (Shift snaps 15°)',
                 bg=BG, fg=DIM, font=('Segoe UI', 8)).pack(anchor='w', pady=(2, 0))
        ttk.Button(bar, text='Use this crop', style='Accent.TButton', command=self._ok).pack(side='right')
        ttk.Button(bar, text='Cancel', command=self.destroy).pack(side='right', padx=8)
        self.result = None
        self.bind('<Escape>', lambda e: self.destroy())
        self.bind('<Return>', lambda e: self._ok())
        self.bind('<Left>', lambda e: self._key_rotate(1.0, e))
        self.bind('<Right>', lambda e: self._key_rotate(-1.0, e))
        self.transient(master)
        self.grab_set()
        self.canvas.focus_set()

    # -- geometry -------------------------------------------------------------
    @staticmethod
    def _handle_defs():
        return (('nw', -1, -1), ('ne', 1, -1), ('se', 1, 1), ('sw', -1, 1),
                ('n', 0, -1), ('e', 1, 0), ('s', 0, 1), ('w', -1, 0))

    @staticmethod
    def _pt(cx, cy, ang, lx, ly):
        """Local -> world: rotate (lx, ly) counter-clockwise on screen."""
        r = math.radians(ang)
        c, s = math.cos(r), math.sin(r)
        return (cx + lx * c + ly * s, cy - lx * s + ly * c)

    def _rect(self):
        if self.preview is not None:
            return self.preview
        if self.cx is None:
            return None
        return (self.cx, self.cy, self.rw, self.rh, self.ang)

    def _corners(self, rect):
        cx, cy, w, h, ang = rect
        return [self._pt(cx, cy, ang, sx * w / 2.0, sy * h / 2.0)
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    def _handle_pts(self, rect):
        cx, cy, w, h, ang = rect
        return [(name,) + self._pt(cx, cy, ang, sx * w / 2.0, sy * h / 2.0)
                for name, sx, sy in self._handle_defs()]

    def _knob_pt(self, rect):
        cx, cy, w, h, ang = rect
        return self._pt(cx, cy, ang, 0.0, -(h / 2.0 + self.KNOB_OFF))

    def _top_mid(self, rect):
        cx, cy, w, h, ang = rect
        return self._pt(cx, cy, ang, 0.0, -h / 2.0)

    def _canvas_pt(self, p):
        return (p[0] + self.PAD, p[1] + self.PAD)

    def _coord(self, ev):
        return ev.x - self.PAD, ev.y - self.PAD

    def _clamp_img(self, x, y):
        return min(max(x, 0.0), float(self.cw)), min(max(y, 0.0), float(self.ch))

    def _hit(self, x, y):
        rect = self._rect()
        if rect is None or self.preview is not None:
            return None
        cx, cy, w, h, ang = rect
        kx, ky = self._knob_pt(rect)
        if math.hypot(x - kx, y - ky) <= 12:
            return ('rotate', None)
        tx, ty = self._top_mid(rect)                 # the stick grabs too
        vx, vy = kx - tx, ky - ty
        L2 = vx * vx + vy * vy
        if L2 > 0:
            t = max(0.0, min(1.0, ((x - tx) * vx + (y - ty) * vy) / L2))
            if math.hypot(x - (tx + t * vx), y - (ty + t * vy)) <= 6:
                return ('rotate', None)
        for name, hx, hy in self._handle_pts(rect):
            if abs(x - hx) <= 8 and abs(y - hy) <= 8:
                return ('resize', name)
        r = math.radians(ang)
        c, s = math.cos(r), math.sin(r)
        dx, dy = x - cx, y - cy
        lx, ly = dx * c - dy * s, dx * s + dy * c
        if abs(lx) <= w / 2.0 and abs(ly) <= h / 2.0:
            return ('move', None)
        return None

    # -- drawing --------------------------------------------------------------
    @staticmethod
    def _clip_halfplane(poly, p0, n):
        """Sutherland-Hodgman: keep the part of `poly` on the side of the line
        through p0 with normal n where dot(q - p0, n) >= 0."""
        ax, ay = p0
        nx, ny = n
        out = []
        for i in range(len(poly)):
            cx, cy = poly[i]
            dx, dy = poly[(i + 1) % len(poly)]
            fc = (cx - ax) * nx + (cy - ay) * ny
            fd = (dx - ax) * nx + (dy - ay) * ny
            if fc >= 0:
                out.append((cx, cy))
            if (fc >= 0) != (fd >= 0):
                t = fc / (fc - fd)
                out.append((cx + t * (dx - cx), cy + t * (dy - cy)))
        return out

    def _draw_shade(self, corners):
        """Dim outside the (rotated) rectangle: one stipple polygon per edge,
        each clipped to the canvas.

        The stipple is window-aligned, so the overlapping regions never darken
        each other - visible darkening is exactly one gray50 layer. Clipping is
        not cosmetic: Tk fills a stippled polygon across the item's bounding
        box, so unclipped half-planes (bbox ~3x the canvas) cost ~480 ms per
        repaint where the clipped ones cost ~0.1 ms - that difference is what
        made dragging the handles feel laggy."""
        cv = self.canvas
        cc = [self._canvas_pt(p) for p in corners]
        cmx = sum(p[0] for p in cc) / 4.0
        cmy = sum(p[1] for p in cc) / 4.0
        W = float(self.cw + 2 * self.PAD)
        H = float(self.ch + 2 * self.PAD)
        frame = [(0.0, 0.0), (W, 0.0), (W, H), (0.0, H)]
        for i in range(4):
            ax, ay = cc[i]
            bx, by = cc[(i + 1) % 4]
            ex, ey = bx - ax, by - ay
            L = math.hypot(ex, ey)
            if L < 1e-6:
                continue
            dx, dy = ex / L, ey / L
            nx, ny = -dy, dx
            if nx * ((ax + bx) / 2.0 - cmx) + ny * ((ay + by) / 2.0 - cmy) < 0:
                nx, ny = -nx, -ny
            poly = self._clip_halfplane(frame, (ax, ay), (nx, ny))
            if len(poly) >= 3:
                cv.create_polygon([v for p in poly for v in p], fill='#000',
                                  stipple='gray50', outline='', tags='shade')

    def _apply_highlight(self):
        if not self.ov_ids:
            return
        key = None
        d = self.drag
        if d and d['kind'] == 'rotate':
            key = ('rotate', None)
        elif d and d['kind'] == 'resize':
            key = ('resize', d['name'])
        elif self.hover_hit:
            key = self.hover_hit
        for name, item in self.ov_ids.items():
            on = (key == ('rotate', None)) if name == 'knob' else (key == ('resize', name))
            self.canvas.itemconfigure(item, fill=ACCENT if on else '#f2f7ff')

    def _redraw(self):
        cv = self.canvas
        cv.delete('shade')
        cv.delete('ov')
        self.ov_ids = {}
        rect = self._rect()
        if rect is None:
            self._label()
            return
        corners = self._corners(rect)
        self._draw_shade(corners)
        pts = [v for p in corners for v in self._canvas_pt(p)]
        if self.preview is not None:
            cv.create_polygon(pts, fill='', outline=ACCENT, width=2, dash=(5, 3), tags='ov')
            self._label()
            return
        cv.create_polygon(pts, fill='', outline='#05080c', width=4, tags='ov')
        cv.create_polygon(pts, fill='', outline=ACCENT, width=2, tags='ov')
        cxy = self._canvas_pt((rect[0], rect[1]))
        cv.create_line(cxy[0] - 6, cxy[1], cxy[0] + 6, cxy[1], fill=ACCENT, width=1, tags='ov')
        cv.create_line(cxy[0], cxy[1] - 6, cxy[0], cxy[1] + 6, fill=ACCENT, width=1, tags='ov')
        T = self._canvas_pt(self._top_mid(rect))
        K = self._canvas_pt(self._knob_pt(rect))
        cv.create_line(T[0], T[1], K[0], K[1], fill=ACCENT, width=2, tags='ov')
        self.ov_ids['knob'] = cv.create_oval(K[0] - 7, K[1] - 7, K[0] + 7, K[1] + 7,
                                             fill='#f2f7ff', outline=ACCENT, width=3,
                                             tags=('ov', 'knob'))
        for name, hx, hy in self._handle_pts(rect):
            X, Y = self._canvas_pt((hx, hy))
            self.ov_ids[name] = cv.create_rectangle(X - 5, Y - 5, X + 5, Y + 5,
                                                    fill='#f2f7ff', outline='#05080c', width=1,
                                                    tags=('ov', 'h_' + name))
        self._apply_highlight()
        self._label()

    def _label(self):
        rect = self._rect()
        if rect is None:
            self.size_lbl.config(text='drag a rectangle around the object', fg=MUTED)
            return
        _, _, w, h, ang = rect
        s = self.scale
        txt = f'{int(round(w / s))} x {int(round(h / s))} px'
        if self.preview is None:
            txt += '  ·  rotation 0.0°' if abs(ang) < 0.05 else f'  ·  rotation {ang:+.1f}°'
        txt += '  (in the source image)'
        self.size_lbl.config(text=txt, fg=TEXT)

    # -- interaction ----------------------------------------------------------
    def _set_hover(self, hit):
        self.hover_hit = hit
        kind = hit[0] if hit else None
        self.canvas.config(cursor={'rotate': 'exchange', 'move': 'fleur',
                                   'resize': 'sizing'}.get(kind, 'crosshair'))
        self._apply_highlight()

    def _hover(self, ev):
        if self.drag is not None:
            return
        self._set_hover(self._hit(*self._coord(ev)))

    def _press(self, ev):
        if self._pend_job is not None:
            self.after_cancel(self._pend_job)
            self._pend_job = None
        self._pend = None
        x, y = self._coord(ev)
        hit = self._hit(x, y)
        if hit is None:
            self.drag = {'kind': 'new', 'x0': x, 'y0': y,
                         'old': (self.cx, self.cy, self.rw, self.rh, self.ang)}
            self.preview = None
            self._set_hover(None)
            self._redraw()
            return
        kind, arg = hit
        if kind == 'rotate':
            self.drag = {'kind': 'rotate', 'name': None, 'ang0': self.ang,
                         'phi0': math.atan2(y - self.cy, x - self.cx)}
        elif kind == 'move':
            self.drag = {'kind': 'move', 'name': None,
                         'dx': x - self.cx, 'dy': y - self.cy}
        else:
            sx, sy = next((a, b) for n, a, b in self._handle_defs() if n == arg)
            ax, ay = self._pt(self.cx, self.cy, self.ang,
                              -sx * self.rw / 2.0, -sy * self.rh / 2.0)
            self.drag = {'kind': 'resize', 'name': arg, 'sx': sx, 'sy': sy,
                         'ax': ax, 'ay': ay}
        self._apply_highlight()

    def _motion(self, ev):
        if self.drag is None:
            return
        # a fast mouse queues hundreds of events per second: keep only the
        # newest position and apply one drag step per frame
        x, y = self._coord(ev)
        self._pend = (x, y, getattr(ev, 'state', 0))
        if self._pend_job is None:
            self._pend_job = self.after(8, self._apply_drag)

    def _apply_drag(self):
        self._pend_job = None
        if self.drag is None or self._pend is None:
            return
        x, y, state = self._pend
        self._pend = None
        self._drag_step(x, y, state)

    def _flush(self):
        """Apply the newest queued motion position right now."""
        if self._pend_job is not None:
            self.after_cancel(self._pend_job)
            self._pend_job = None
        if self.drag is not None and self._pend is not None:
            x, y, state = self._pend
            self._pend = None
            self._drag_step(x, y, state)

    def _drag_step(self, x, y, state):
        d = self.drag
        if not d:
            return
        if d['kind'] == 'new':
            x, y = self._clamp_img(x, y)
            xa, xb = sorted((d['x0'], x))
            ya, yb = sorted((d['y0'], y))
            self.preview = ((xa + xb) / 2.0, (ya + yb) / 2.0, xb - xa, yb - ya, 0.0)
            self._redraw()
        elif d['kind'] == 'move':
            self.cx = min(max(x - d['dx'], 0.0), float(self.cw))
            self.cy = min(max(y - d['dy'], 0.0), float(self.ch))
            self._redraw()
        elif d['kind'] == 'rotate':
            phi = math.atan2(y - self.cy, x - self.cx)
            dphi = phi - d['phi0']
            while dphi > math.pi:
                dphi -= 2.0 * math.pi
            while dphi < -math.pi:
                dphi += 2.0 * math.pi
            ang = d['ang0'] - math.degrees(dphi)
            if state & 0x0001:
                ang = round(ang / 15.0) * 15.0
            self.ang = _wrap180(ang)
            self._redraw()
        elif d['kind'] == 'resize':
            x, y = self._clamp_img(x, y)
            r = math.radians(self.ang)
            c, s = math.cos(r), math.sin(r)
            vx, vy = x - d['ax'], y - d['ay']
            lx, ly = vx * c - vy * s, vx * s + vy * c
            sx, sy = d['sx'], d['sy']
            nw = self.rw if sx == 0 else max(self.minw, sx * lx)
            nh = self.rh if sy == 0 else max(self.minh, sy * ly)
            ox, oy = sx * nw / 2.0, sy * nh / 2.0
            self.cx = d['ax'] + ox * c + oy * s
            self.cy = d['ay'] - ox * s + oy * c
            self.rw, self.rh = nw, nh
            self._redraw()

    def _release(self, ev):
        d = self.drag
        if not d:
            return
        if d['kind'] != 'new':
            rx, ry = self._coord(ev)
            self._pend = (rx, ry, getattr(ev, 'state', 0))
            self._flush()
            self.drag = None
            self._set_hover(self._hit(*self._coord(ev)))
            return
        if self._pend_job is not None:
            self.after_cancel(self._pend_job)
            self._pend_job = None
        self._pend = None
        self.drag = None
        x, y = self._clamp_img(*self._coord(ev))
        w, h = abs(x - d['x0']), abs(y - d['y0'])
        self.preview = None
        if w >= 6.0 and h >= 6.0:
            self.cx, self.cy = (d['x0'] + x) / 2.0, (d['y0'] + y) / 2.0
            self.rw, self.rh, self.ang = max(w, self.minw), max(h, self.minh), 0.0
        else:
            self.cx, self.cy, self.rw, self.rh, self.ang = d['old']
        self._redraw()
        self._set_hover(self._hit(*self._coord(ev)))

    def _key_rotate(self, d, ev):
        if self.cx is None or self.preview is not None:
            return
        step = 15.0 if (getattr(ev, 'state', 0) & 0x0001) else 1.0
        self.ang = _wrap180(self.ang + d * step)
        self._redraw()

    def _ok(self):
        rect = self._rect()
        if rect is None or self.preview is not None:
            messagebox.showwarning('Crop', 'drag a rectangle first', parent=self)
            return
        cx, cy, w, h, ang = rect
        s = self.scale
        ws, hs = w / s, h / s
        if int(round(ws)) < self.MIN_SRC or int(round(hs)) < self.MIN_SRC:
            messagebox.showwarning('Crop', 'crop too small (min 16x16)', parent=self)
            return
        if abs(ang) < 0.05:
            ang = 0.0
        self.result = (cx / s, cy / s, ws, hs, ang)
        self.destroy()


class PickCard(tk.Canvas):
    """Rounded suggestion card (safest / fastest / best), clickable to verify."""

    def __init__(self, master, app, tag, color):
        super().__init__(master, width=308, height=150, bg=BG, highlightthickness=0, cursor='hand2')
        self.app = app
        self.tag = tag
        self.color = color
        self.info = None
        self.selected = False
        self.bind('<Button-1>', lambda e: self.app.verify_pick(self.tag) if self.info else None)
        self.bind('<Enter>', lambda e: self.redraw(hover=True))
        self.bind('<Leave>', lambda e: self.redraw(hover=False))
        self.cw, self.ch = 308, 150          # actual size, updated by <Configure>
        self.bind('<Configure>', self._resized)
        self._draw_empty()

    def _resized(self, ev):
        if (ev.width, ev.height) == (self.cw, self.ch):
            return
        self.cw, self.ch = ev.width, ev.height
        self.redraw()

    def set_info(self, r):
        self.info = r
        self.redraw()

    def redraw(self, hover=False):
        self.delete('all')
        if not self.info:
            self._draw_empty()
            return
        r = self.info
        outline = self.color if (self.selected or hover) else BORDER
        round_rect(self, 1, 1, self.cw - 2, self.ch - 2, 14, fill=CARD, outline=outline, width=2)
        self.create_text(18, 18, anchor='nw', text=self.tag.upper(), fill=self.color, font=FONT_BOLD)
        self.create_text(18, 44, anchor='nw', text=f'{r["gate"]:.1f}', fill=TEXT, font=FONT_BIG)
        self.create_text(90, 52, anchor='nw', text='gate', fill=MUTED, font=FONT_SM)
        self.create_text(18, 84, anchor='nw', text=f'margin {r["margin"]:.1f}', fill=TEXT, font=FONT_SM)
        if r.get('time_ms_gate'):
            ms_txt = f'{r["time_ms_gate"]:.1f} ms @ gate ({r["time_ms_med"]:.1f} worst)'
        else:
            ms_txt = f'{r["time_ms_med"]:.1f} ms worst case'
        self.create_text(self.cw - 18, 84, anchor='ne', text=ms_txt, fill=TEXT, font=FONT_SM)
        self.create_text(18, 104, anchor='nw', fill=MUTED, font=FONT_SM,
                         text=f'{r["recipe"]} · step {r["step"]}° · depth {r["depth"]} · {r["features"]} feat')
        self.create_text(18, 124, anchor='nw', fill=DIM, font=('Segoe UI', 8),
                         text='click to verify this config')

    def _draw_empty(self):
        self.delete('all')
        round_rect(self, 1, 1, self.cw - 2, self.ch - 2, 14, fill=CARD, outline=BORDER, width=1)
        self.create_text(self.cw / 2, self.ch / 2, text='—', fill=DIM, font=FONT_BIG)


class OverlayViewer(tk.Toplevel):
    """Full-frame review: matched boxes + GT, prev/next."""

    def __init__(self, master, entries, start=0):
        super().__init__(master)
        self.configure(bg=BG)
        self.title('verification overlays')
        self.entries = entries
        self.idx = start
        maxdim = int(min(1000, max(360, self.winfo_screenheight() * 0.80)))
        self.photos = []
        for name, bgr, sub in entries:
            self.photos.append(png_photo(bgr, maxdim))
        self.canvas = tk.Canvas(self, bg='#000', highlightthickness=0)
        self.canvas.pack(padx=12, pady=(12, 6))
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill='x', padx=12, pady=(0, 12))
        ttk.Button(bar, text='◀  prev', command=lambda: self.step(-1)).pack(side='left')
        ttk.Button(bar, text='next  ▶', command=lambda: self.step(1)).pack(side='left', padx=6)
        self.lbl = tk.Label(bar, text='', bg=BG, fg=TEXT, font=FONT_SM)
        self.lbl.pack(side='left', padx=12)
        legend = tk.Frame(bar, bg=BG)
        legend.pack(side='right')
        for text, col in (('GT', '#50dc82'), ('match ≥ gate', '#ffaa3c'), ('FP in negatives', '#ff6b6b')):
            tk.Label(legend, text=text, bg=BG, fg=col, font=('Segoe UI', 8)).pack(side='left', padx=6)
        self.bind('<Left>', lambda e: self.step(-1))
        self.bind('<Right>', lambda e: self.step(1))
        self.bind('<Escape>', lambda e: self.destroy())
        self.canvas.bind('<Button-1>', lambda e: self.step(1))
        self.show()
        self.transient(master)
        self.focus_set()

    def step(self, d):
        self.idx = (self.idx + d) % len(self.entries)
        self.show()

    def show(self):
        name, bgr, sub = self.entries[self.idx]
        photo = self.photos[self.idx]
        self.canvas.config(width=photo.width(), height=photo.height())
        self.canvas.delete('all')
        self.canvas.create_image(0, 0, image=photo, anchor='nw')
        self.lbl.config(text=f'{self.idx + 1}/{len(self.entries)}  ·  {name}  ·  {sub}')


class ImagePicker(tk.Toplevel):
    """Choose which loaded image to crop the template from."""

    def __init__(self, master, app, paths):
        super().__init__(master)
        self.configure(bg=BG)
        self.title('crop template from image')
        self.app = app
        tk.Label(self, text='choose the frame to crop the template from', bg=BG, fg=TEXT,
                 font=FONT_BOLD).pack(anchor='w', padx=12, pady=(12, 4))
        self.lb = tk.Listbox(self, width=70, height=min(14, max(4, len(paths))), bg=CARD, fg=TEXT,
                             selectbackground=ACCENT2, selectforeground=ACCENT_FG, bd=0,
                             highlightthickness=1, highlightbackground=BORDER, font=FONT_SM)
        self.lb.pack(fill='both', expand=True, padx=12)
        for p in paths:
            self.lb.insert('end', os.path.basename(p))
        self.paths = paths
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill='x', padx=12, pady=10)
        ttk.Button(bar, text='Open file...', command=self._open).pack(side='left')
        ttk.Button(bar, text='Crop', style='Accent.TButton', command=self._go).pack(side='right')
        ttk.Button(bar, text='Cancel', command=self.destroy).pack(side='right', padx=8)
        self.lb.bind('<Double-1>', lambda e: self._go())
        if paths:
            self.lb.selection_set(0)
        self.transient(master)
        self.grab_set()

    def _open(self):
        f = filedialog.askopenfilename(filetypes=[('images', ' '.join('*' + e for e in IMG_EXT)), ('all', '*.*')])
        if f:
            self.app.add_image(f, self.app.g_all)
            self.paths.append(os.path.normpath(f))
            self.lb.insert('end', os.path.basename(f))
            self.lb.selection_clear(0, 'end')
            self.lb.selection_set('end')

    def _go(self):
        sel = self.lb.curselection()
        if not sel:
            return
        p = self.paths[sel[0]]
        self.destroy()
        self.app.crop_from(p)


# --------------------------------------------------------------------------- app
class TunerApp:
    def __init__(self, root):
        self.root = root
        self.q = queue.Queue()
        self.mats = {}            # path -> gray mat
        self.gt = {}
        self.tpl = None
        self.src = None
        self.roi = None
        self.src_name = None
        self.crop_angle = 0.0
        self.rows = []
        self.picks = None
        self.verify_pos = []
        self.verify_neg = []
        self.overlay_entries = []
        self.drag = None
        self.running = False
        self.verifying = False
        self.progress_total = 0
        self.progress_done = 0
        self.log_open = False
        self.page = 'images'
        self.theme = load_theme()
        apply_theme(self.theme)
        # template constraints (survive a theme rebuild; reloaded per workdir)
        self.min_angle_var = tk.StringVar(value='0')
        self.max_angle_var = tk.StringVar(value='360')
        self.qty_var = tk.StringVar(value='1')
        self.cons_current = dict(tuner.DEFAULT_CONSTRAINTS)

        root.title('Bitmap Pattern Matching — Sweep Tuner')
        root.configure(bg=BG)
        root.geometry('1360x860')
        root.minsize(1150, 720)
        self._icon_img = logo_photo(64)
        if self._icon_img is not None:
            root.iconphoto(True, self._icon_img)
        self._style()

        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self._topbar()
        self._body()
        self._statusbar()

        root.bind('<B1-Motion>', self._drag_motion)
        root.bind('<ButtonRelease-1>', self._drag_release)
        root.bind('<F5>', lambda e: self.start_tune())
        root.bind('<Control-o>', lambda e: self.add_images())
        root.bind('<Delete>', lambda e: self._delete_hovered())

        self.show_page('images')
        root.after(100, self._poll)

    # ------------------------------------------------------------------ chrome
    def _style(self):
        st = ttk.Style(self.root)
        st.theme_use('clam')
        st.configure('.', background=BG, foreground=TEXT, font=FONT, borderwidth=0, focuscolor=BG)
        st.configure('TFrame', background=BG)
        st.configure('TLabel', background=BG, foreground=TEXT)
        st.configure('Muted.TLabel', foreground=MUTED)
        st.configure('TButton', background=CARD2, foreground=TEXT, bordercolor=BORDER,
                     lightcolor=CARD2, darkcolor=CARD2, relief='flat', padding=(12, 7))
        st.map('TButton', background=[('active', BORDER)], bordercolor=[('active', ACCENT)])
        st.configure('Accent.TButton', background=ACCENT, foreground=ACCENT_FG,
                     lightcolor=ACCENT, darkcolor=ACCENT, font=FONT_BOLD)
        st.map('Accent.TButton', background=[('active', ACCENT_HOVER)])
        st.configure('TEntry', fieldbackground=FIELD, foreground=TEXT, bordercolor=BORDER,
                     lightcolor=BORDER, darkcolor=BORDER, insertcolor=TEXT, padding=6)
        st.configure('TRadiobutton', background=BG, foreground=TEXT, focuscolor=BG)
        st.map('TRadiobutton', background=[('active', BG)])
        st.configure('TCheckbutton', background=PANEL, foreground=TEXT, focuscolor=PANEL)
        st.map('TCheckbutton', background=[('active', PANEL)], foreground=[('active', TEXT)])
        st.configure('TScrollbar', background=CARD2, troughcolor=PANEL, bordercolor=PANEL,
                     lightcolor=CARD2, darkcolor=CARD2, arrowcolor=MUTED, gripcount=0)
        st.configure('TProgressbar', troughcolor=CARD, background=ACCENT, bordercolor=CARD,
                     lightcolor=ACCENT, darkcolor=ACCENT, thickness=6)

    def toggle_theme(self):
        """Switch dark <-> light and rebuild the whole UI (colors are baked into
        every widget at creation time); workdir, results and log are restored."""
        if self.running or self.verifying:
            self.set_status('wait for the run to finish before switching theme', 'warn')
            return
        self.theme = 'light' if self.theme == 'dark' else 'dark'
        apply_theme(self.theme)
        save_theme(self.theme)
        self.drag_cancel()
        page, wd = self.page, self.wd()
        log_txt = self.log_text.get('1.0', 'end').rstrip('\n')
        keep = (self.rows, self.picks, self.verify_pos, self.verify_neg,
                self.overlay_entries, getattr(self, 'ver_which', None))
        self.log_open = False
        for w in self.root.winfo_children():
            w.destroy()
        self._style()
        self.root.configure(bg=BG)
        self._topbar()
        self._body()
        self._statusbar()
        if log_txt:
            self.log_text.config(state='normal')
            self.log_text.insert('1.0', log_txt + '\n')
            self.log_text.config(state='disabled')
        if wd and os.path.isdir(wd):
            self.set_workdir(wd)
        (self.rows, self.picks, self.verify_pos, self.verify_neg,
         self.overlay_entries, self.ver_which) = keep
        self.fill_cfg_table()
        for tag, card in self.cards.items():
            card.set_info(self.picks[tag] if self.picks else None)
            card.selected = (tag == getattr(self, 'ver_which', None))
            card.redraw()
        if self.verify_pos or self.verify_neg:
            self.fill_ver_table()
            self.update_ver_summary()
        self.show_page(page)
        self.set_status(f'{self.theme} theme', 'info')

    def _topbar(self):
        bar = tk.Frame(self.root, bg=PANEL, height=54)
        bar.grid(row=0, column=0, sticky='ew')
        bar.pack_propagate(False)
        tk.Label(bar, text='WORKDIR', bg=PANEL, fg=MUTED, font=('Segoe UI', 8)).pack(side='left', padx=(14, 6))
        self.wd_var = tk.StringVar()
        ttk.Entry(bar, textvariable=self.wd_var, width=54).pack(side='left')
        ttk.Button(bar, text='Browse', command=self.browse_wd).pack(side='left', padx=4)
        ttk.Button(bar, text='New', command=self.new_wd).pack(side='left')
        ttk.Button(bar, text='Add images', command=self.add_images).pack(side='left', padx=(18, 0))
        ttk.Button(bar, text='Open folder', command=self.open_wd).pack(side='left', padx=4)
        tk.Label(bar, text='class', bg=PANEL, fg=MUTED, font=('Segoe UI', 8)).pack(side='left', padx=(18, 4))
        self.cls_var = tk.StringVar()
        ttk.Entry(bar, textvariable=self.cls_var, width=16).pack(side='left')
        self.grid_var = tk.StringVar(value='quick')
        ttk.Radiobutton(bar, text='quick', variable=self.grid_var, value='quick').pack(side='left', padx=(14, 0))
        ttk.Radiobutton(bar, text='full', variable=self.grid_var, value='full').pack(side='left')
        # Theme switch. Grid-placed in the root's top row instead of packed in
        # the topbar: the topbar's own widgets are wider than the window at the
        # default size, so a right-packed control lands past the panel edge
        # below. In the root cell its right edge follows the window edge and
        # lines up with the content panel (same 12 px inset).
        box = tk.Frame(self.root, bg=PANEL)
        box.grid(row=0, column=0, sticky='e', padx=(0, 12))
        self.theme_switch = ThemeSwitch(box, on=(self.theme == 'dark'), command=self.toggle_theme)
        self.theme_switch.pack(side='right')
        lbl = tk.Label(box, text='dark theme', bg=PANEL, fg=MUTED, font=('Segoe UI', 8),
                       cursor='hand2')
        lbl.pack(side='right', padx=(0, 6))
        lbl.bind('<Button-1>', self.theme_switch.flip)

    def _body(self):
        body = tk.Frame(self.root, bg=BG)
        body.grid(row=1, column=0, sticky='nsew')
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        self._sidebar(body)
        self.content = tk.Frame(body, bg=BG)
        self.content.grid(row=0, column=1, sticky='nsew', padx=(0, 12), pady=10)
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)
        self.pages = {}
        self._page_images()
        self._page_template()
        self._page_results()

    def _sidebar(self, body):
        side = tk.Frame(body, bg=PANEL, width=236)
        side.grid(row=0, column=0, sticky='nsew', padx=12, pady=10)
        side.pack_propagate(False)
        # Brand row: the grid mark and the three text lines share one height -
        # the cap top of "Bitmap" sits on the mark's top edge, the bottom of
        # "Sweep Tuner" on its bottom edge, and the two gaps between the lines
        # are equal. Three measured facts drive it:
        #  * the png has transparent padding (measured 11.6% per side), so the
        #    visible mark is only ~77% of the label showing it - the text has to
        #    line up with the mark, not the canvas;
        #  * Tk is not DPI-aware, so these fonts always report their 96 dpi
        #    metrics, which lets the ink geometry be calibrated once (see
        #    BRAND_INK);
        #  * the mark is then scaled to the text stack (not the other way round)
        #    so both ends meet with two equal gaps.
        # The lines are placed inside a mark-height frame with pack_propagate
        # off, so the frame cannot collapse (that made the lines vanish once).
        specs = (('Bitmap', 16, ACCENT), ('Pattern Matching', 11, ACCENT), ('Sweep Tuner', 10, TEXT))
        fonts = [tkfont.Font(family='Segoe UI Semibold', size=s) for _, s, _ in specs]
        self._brand_fonts = tuple(fonts)
        inset = logo_inset() or (0.0, 0.0, 0.0, 0.0)
        frac = 1.0 - inset[1] - inset[3]
        stack = sum(BRAND_INK[s][1] for _, s, _ in specs)
        logo_px = max(84, int(round((stack + 2 * BRAND_GAP_MIN) / frac)))
        gap = (logo_px * frac - stack) / 2.0
        head = tk.Frame(side, bg=PANEL)
        head.pack(anchor='w', padx=10, pady=(12, 16))
        self.logo_img = logo_photo(logo_px)
        if self.logo_img is not None:
            tk.Label(head, image=self.logo_img, bg=PANEL, bd=0,
                     highlightthickness=0).pack(side='left', padx=(0, 3))
        w = max(f.measure(t) for f, (t, _, _) in zip(fonts, specs))
        txt = tk.Frame(head, bg=PANEL, width=w, height=logo_px)
        txt.pack(side='left')
        txt.pack_propagate(False)
        base = logo_px * inset[1]  # frame y of the mark's top edge
        y = base
        for (t, _, col), f in zip(specs, fonts):
            off, h = BRAND_INK[f.cget('size')]
            tk.Label(txt, text=t, bg=PANEL, fg=col, font=f, bd=0, pady=0,
                     highlightthickness=0).place(x=0, y=y - off)
            y += h + gap

        self.steps = {}
        for key, num, title in (('images', '1', 'Images'), ('template', '2', 'Template'), ('results', '3', 'Tune & verify')):
            f = tk.Frame(side, bg=CARD, cursor='hand2')
            f.pack(fill='x', padx=12, pady=3)
            dot = tk.Canvas(f, width=26, height=26, bg=CARD, highlightthickness=0)
            dot.create_oval(3, 3, 23, 23, outline=BORDER, width=2, tags='ring')
            dot.create_text(13, 13, text=num, fill=MUTED, font=('Segoe UI Semibold', 9), tags='num')
            dot.pack(side='left', padx=(10, 8), pady=9)
            box = tk.Frame(f, bg=CARD)
            box.pack(side='left', fill='x', expand=True, pady=8)
            tl = tk.Label(box, text=title, bg=CARD, fg=TEXT, font=FONT_BOLD)
            tl.pack(anchor='w')
            sl = tk.Label(box, text='', bg=CARD, fg=MUTED, font=('Segoe UI', 8))
            sl.pack(anchor='w')
            for w in (f, box, tl, sl, dot):
                w.bind('<Button-1>', lambda e, k=key: self.show_page(k))
            self.steps[key] = {'frame': f, 'dot': dot, 'sub': sl, 'done': False}

        tk.Frame(side, bg=BORDER, height=1).pack(fill='x', padx=14, pady=14)
        self.tune_btn = ttk.Button(side, text='TUNE', style='Accent.TButton', command=self.start_tune)
        self.tune_btn.pack(fill='x', padx=14)
        tk.Label(side, text='F5', bg=PANEL, fg=DIM, font=('Segoe UI', 8)).pack(anchor='e', padx=18, pady=(2, 10))
        ttk.Button(side, text='Open gt.json', command=self.open_gt).pack(fill='x', padx=14, pady=2)
        ttk.Button(side, text='Console', command=self.toggle_log).pack(fill='x', padx=14, pady=2)

        tk.Label(side, text='', bg=PANEL).pack(fill='both', expand=True)
        tk.Label(side, text='engine: tuner.py · shm.dll', bg=PANEL, fg=DIM,
                 font=('Segoe UI', 8)).pack(anchor='w', padx=16, pady=12)

    def _statusbar(self):
        bar = tk.Frame(self.root, bg=PANEL, height=30)
        bar.grid(row=3, column=0, sticky='ew')
        bar.pack_propagate(False)
        self.status_dot = tk.Canvas(bar, width=10, height=10, bg=PANEL, highlightthickness=0)
        self.status_dot.create_oval(1, 1, 9, 9, fill=MUTED, outline='', tags='dot')
        self.status_dot.pack(side='left', padx=(14, 6))
        self.status_lbl = tk.Label(bar, text='ready', bg=PANEL, fg=MUTED, font=FONT_SM)
        self.status_lbl.pack(side='left')
        self.progress = ttk.Progressbar(bar, mode='determinate', length=180, style='TProgressbar')
        self.progress.pack(side='right', padx=12)

        self.log_frame = tk.Frame(self.root, bg=PANEL)
        self.log_text = tk.Text(self.log_frame, height=9, bg=FIELD, fg=TEXT, insertbackground=TEXT,
                                font=FONT_MONO, bd=0, highlightthickness=0, state='disabled')
        self.log_text.pack(fill='both', expand=True, padx=12, pady=(6, 10))

    def _page_images(self):
        page = tk.Frame(self.content, bg=BG)
        page.columnconfigure((0, 1, 2), weight=1)
        page.rowconfigure(0, weight=1)
        self.g_all = ThumbGrid(page, 'ALL IMAGES', MUTED, self)
        self.g_pos = ThumbGrid(page, 'POSITIVES · part present', POS, self)
        self.g_neg = ThumbGrid(page, 'NEGATIVES · no part', NEG, self)
        self.g_all.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        self.g_pos.grid(row=0, column=1, sticky='nsew', padx=4)
        self.g_neg.grid(row=0, column=2, sticky='nsew', padx=(8, 0))
        tk.Label(page, text='drag thumbnails between columns  ·  double-click a positive to crop the template  ·  '
                            'right-click for preview / remove  ·  Del removes the image under the cursor',
                 bg=BG, fg=DIM, font=('Segoe UI', 8)).grid(row=1, column=0, columnspan=3, sticky='w', pady=(8, 0))
        self.pages['images'] = page

    def _page_template(self):
        page = tk.Frame(self.content, bg=BG)
        page.columnconfigure(0, weight=3)
        page.columnconfigure(1, weight=2)
        page.rowconfigure(0, weight=1)
        left = tk.Frame(page, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        right = tk.Frame(page, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        right.grid(row=0, column=1, sticky='nsew')
        tk.Label(left, text='SOURCE FRAME · ROI + context band', bg=CARD, fg=TEXT,
                 font=FONT_BOLD).pack(anchor='w', padx=12, pady=(10, 4))
        self.src_canvas = tk.Canvas(left, bg=CARD, highlightthickness=0)
        self.src_canvas.pack(padx=12, anchor='nw')
        tk.Label(left, text='green = template ROI  ·  orange = context band trained into the model',
                 bg=CARD, fg=MUTED, font=('Segoe UI', 8)).pack(anchor='w', padx=12, pady=(6, 12))
        tk.Label(right, text='TEMPLATE', bg=CARD, fg=TEXT, font=FONT_BOLD).pack(anchor='w', padx=12, pady=(10, 4))
        self.tpl_canvas = tk.Canvas(right, bg=CARD, highlightthickness=0, height=300)
        self.tpl_canvas.pack(anchor='w', padx=12)
        self.tpl_info = tk.Label(right, text='no template yet', bg=CARD, fg=MUTED, font=FONT_SM,
                                 justify='left', anchor='w')
        self.tpl_info.pack(fill='x', padx=12, pady=8)
        btns = tk.Frame(right, bg=CARD)
        btns.pack(fill='x', padx=12, pady=(0, 8))
        ttk.Button(btns, text='Crop template...', style='Accent.TButton',
                   command=self.crop_picker).pack(fill='x')
        box = tk.Frame(right, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        box.pack(fill='x', padx=12, pady=(0, 12))
        tk.Label(box, text='CONSTRAINTS · sweep + validation', bg=CARD, fg=MUTED,
                 font=('Segoe UI', 8)).grid(row=0, column=0, columnspan=4, sticky='w',
                                            padx=10, pady=(8, 4))
        tk.Label(box, text='min angle °', bg=CARD, fg=TEXT, font=FONT_SM).grid(
            row=1, column=0, sticky='w', padx=(10, 6), pady=2)
        e = ttk.Entry(box, textvariable=self.min_angle_var, width=8)
        e.grid(row=1, column=1, sticky='w', padx=(0, 14), pady=2)
        e.bind('<FocusOut>', self._constraints_edited)
        e.bind('<Return>', self._constraints_edited)
        tk.Label(box, text='target qty', bg=CARD, fg=TEXT, font=FONT_SM).grid(
            row=1, column=2, sticky='w', padx=(0, 6), pady=2)
        e = ttk.Entry(box, textvariable=self.qty_var, width=6)
        e.grid(row=1, column=3, sticky='w', pady=2)
        e.bind('<FocusOut>', self._constraints_edited)
        e.bind('<Return>', self._constraints_edited)
        tk.Label(box, text='max angle °', bg=CARD, fg=TEXT, font=FONT_SM).grid(
            row=2, column=0, sticky='w', padx=(10, 6), pady=2)
        e = ttk.Entry(box, textvariable=self.max_angle_var, width=8)
        e.grid(row=2, column=1, sticky='w', padx=(0, 14), pady=2)
        e.bind('<FocusOut>', self._constraints_edited)
        e.bind('<Return>', self._constraints_edited)
        tk.Label(box, text='Angles in degrees (positive = CCW, inclusive): only this range\n'
                           'is trained and searched. Target qty = matches expected above\n'
                           'the gate per positive image; negatives expect 0.',
                 bg=CARD, fg=DIM, font=('Segoe UI', 8), justify='left', anchor='w').grid(
            row=3, column=0, columnspan=4, sticky='w', padx=10, pady=(6, 8))
        self.pages['template'] = page

    def _page_results(self):
        page = tk.Frame(self.content, bg=BG)
        sf = ScrollFrame(page, bg=BG)
        # fixed footer: Save button at the page's bottom right; the right pad is
        # the scrollbar width so it lines up with the cards' right edge
        footer = tk.Frame(page, bg=BG)
        footer.pack(side='bottom', fill='x')
        ttk.Button(footer, text='Save config as…',
                   command=self.save_config_as).pack(side='right', anchor='se',
                                                     padx=(0, sf.sb.winfo_reqwidth()), pady=(2, 0))
        sf.pack(side='top', fill='both', expand=True)
        page.canvas = sf.canvas          # keep the scroll accessor
        inner = sf.inner
        picks_row = tk.Frame(inner, bg=BG)
        picks_row.pack(fill='x', pady=(0, 10))
        self.cards = {}
        for i, (tag, color) in enumerate((('safest', OK), ('fastest', ACCENT), ('best', GOLD))):
            c = PickCard(picks_row, self, tag, color)
            c.pack(side='left', fill='both', expand=True, padx=(0, 10) if i < 2 else 0)
            self.cards[tag] = c

        tk.Label(inner, text='CONFIG TABLE', bg=BG, fg=MUTED,
                 font=('Segoe UI', 8)).pack(anchor='w', pady=(4, 4))
        self.cfg_table = tk.Frame(inner, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        self.cfg_table.pack(fill='x')
        self.cfg_rows = tk.Frame(self.cfg_table, bg=CARD)
        self.cfg_rows.pack(fill='x', padx=6, pady=6)

        tk.Label(inner, text='VERIFICATION · best config on your images', bg=BG, fg=MUTED,
                 font=('Segoe UI', 8)).pack(anchor='w', pady=(14, 4))
        self.ver_table = tk.Frame(inner, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        self.ver_table.pack(fill='x')
        self.ver_rows = tk.Frame(self.ver_table, bg=CARD)
        self.ver_rows.pack(fill='x', padx=6, pady=6)
        self.ver_summary = tk.Label(inner, text='run Tune to verify the suggested configs',
                                    bg=BG, fg=MUTED, font=FONT_SM, anchor='w')
        self.ver_summary.pack(fill='x', pady=(6, 2))
        ttk.Button(inner, text='View verification overlays', command=self.open_overlays).pack(anchor='w', pady=(4, 16))
        self.pages['results'] = page

    # ------------------------------------------------------------------ navigation
    def show_page(self, key):
        for k, p in self.pages.items():
            p.pack_forget()
        self.pages[key].pack(fill='both', expand=True)
        self.page = key
        for k, s in self.steps.items():
            s['frame'].config(bg=CARD2 if k == key else CARD)
            for child in s['frame'].winfo_children():
                if isinstance(child, tk.Frame):
                    child.config(bg=CARD2 if k == key else CARD)
                    for c2 in child.winfo_children():
                        c2.config(bg=CARD2 if k == key else CARD)
            s['dot'].config(bg=CARD2 if k == key else CARD)
        self.refresh_steps()

    def refresh_steps(self):
        pos_n, neg_n = len(self.g_pos.paths()), len(self.g_neg.paths())
        tpl_txt = f'{self.tpl.shape[1]}x{self.tpl.shape[0]} · context' if (self.tpl is not None and self.src is not None) else \
                  (f'{self.tpl.shape[1]}x{self.tpl.shape[0]} · tight' if self.tpl is not None else 'not cropped yet')
        gate_txt = f'gate {self.picks["best"]["gate"]:.1f}' if self.picks else 'no run yet'
        self._step_state('images', pos_n > 0, f'{pos_n} pos · {neg_n} neg')
        self._step_state('template', self.tpl is not None, tpl_txt)
        self._step_state('results', self.picks is not None, gate_txt)

    def _step_state(self, key, done, sub):
        s = self.steps[key]
        s['sub'].config(text=sub)
        color = OK if done else MUTED
        s['dot'].itemconfigure('ring', outline=color if done else BORDER)
        s['dot'].itemconfigure('num', fill=color if done else MUTED)

    # ------------------------------------------------------------------ status/log
    def set_status(self, text, kind='info'):
        color = {'info': MUTED, 'ok': OK, 'warn': WARN, 'err': ERR}[kind]
        self.status_dot.itemconfigure('dot', fill=color)
        self.status_lbl.config(text=text, fg=TEXT if kind != 'info' else MUTED)

    def log_line(self, s):
        self.log_text.config(state='normal')
        self.log_text.insert('end', s + '\n')
        self.log_text.see('end')
        self.log_text.config(state='disabled')

    def toggle_log(self):
        if self.log_open:
            self.log_frame.grid_forget()
        else:
            self.log_frame.grid(row=2, column=0, sticky='ew')
        self.log_open = not self.log_open

    # ------------------------------------------------------------------ workdir
    def wd(self):
        return self.wd_var.get().strip()

    def browse_wd(self):
        d = filedialog.askdirectory(title='tuner workdir')
        if d:
            self.set_workdir(d)

    def new_wd(self):
        if self.running or self.verifying:
            return
        d = filedialog.askdirectory(title='choose parent folder for a new workdir')
        if not d:
            return
        wd, n = os.path.join(d, 'tuner_job'), 1
        while os.path.exists(wd):
            n += 1
            wd = os.path.join(d, f'tuner_job_{n}')
        os.makedirs(os.path.join(wd, 'images', 'pos'), exist_ok=True)
        os.makedirs(os.path.join(wd, 'images', 'neg'), exist_ok=True)
        self.set_workdir(wd)
        self.set_status(f'created workdir {wd}', 'ok')

    def reset_results(self):
        self.picks = None
        self.rows = []
        self.verify_pos, self.verify_neg, self.overlay_entries = [], [], []
        self._vtoken = getattr(self, '_vtoken', 0) + 1
        for w in self.cfg_rows.winfo_children():
            w.destroy()
        for w in self.ver_rows.winfo_children():
            w.destroy()
        for card in self.cards.values():
            card.set_info(None)
            card.selected = False
        self.ver_summary.config(text='run Tune to verify the suggested configs', fg=MUTED)
        self.fill_cfg_table()

    def set_workdir(self, wd):
        if self.running or self.verifying:
            self.set_status('busy — wait for the current run to finish', 'warn')
            return
        wd = os.path.abspath(wd)
        self.wd_var.set(wd)
        self.drag_cancel()
        if not self.cls_var.get() or self.cls_var.get() == getattr(self, '_auto_cls', ''):
            self.cls_var.set(os.path.basename(wd))
            self._auto_cls = os.path.basename(wd)
        for panel in (self.g_all, self.g_pos, self.g_neg):
            for p in panel.paths():
                panel.remove(p)
        self.mats = {}
        self.reset_results()
        self.load_gt()
        self.load_constraints()
        for sub, panel in (('pos', self.g_pos), ('neg', self.g_neg)):
            for p in tuner.glob_images(os.path.join(wd, 'images', sub)):
                self.add_image(p, panel)
        self.load_template()
        self.set_status(f'workdir: {wd}', 'info')
        self.refresh_steps()

    def load_constraints(self):
        """Load <workdir>/constraints.json (angle range + target match qty)."""
        wd = self.wd()
        try:
            c = tuner.load_constraints(wd) if wd and os.path.isdir(wd) else \
                tuner.parse_constraints(0.0, 360.0, 1)
        except tuner.SetupError as e:
            c = tuner.parse_constraints(0.0, 360.0, 1)
            self.log_line(f'WARNING: {e} - using default constraints')
        self.cons_current = dict(c)
        self.min_angle_var.set(f'{c["min_angle"]:g}')
        self.max_angle_var.set(f'{c["max_angle"]:g}')
        self.qty_var.set(str(c['target_qty']))

    def _constraints_edited(self, ev=None):
        """Persist edited constraints; a change invalidates the last sweep."""
        wd = self.wd()
        if not wd or not os.path.isdir(wd) or self.running or self.verifying:
            return
        try:
            c = tuner.parse_constraints(self.min_angle_var.get(), self.max_angle_var.get(),
                                        self.qty_var.get())
        except tuner.SetupError as e:
            self.set_status(str(e), 'warn')
            return
        if c == self.cons_current:
            return
        try:
            tuner.save_constraints(wd, c)
        except OSError as e:
            self.set_status(f'could not save constraints: {e}', 'warn')
            return
        self.cons_current = dict(c)
        self.reset_results()
        self.refresh_template_page()
        self.set_status(f'constraints: angle {c["min_angle"]:g}..{c["max_angle"]:g}°, '
                        f'{c["target_qty"]} match(es)/positive — run Tune again', 'ok')

    def load_template(self):
        wd = self.wd()
        self.tpl = self.src = None
        self.roi = None
        self.src_name = None
        self.crop_angle = 0.0
        tp = os.path.join(wd, 'template.png') if wd else ''
        if tp and os.path.exists(tp):
            self.tpl = cv2.imread(tp, cv2.IMREAD_GRAYSCALE)
            if self.tpl is None:
                messagebox.showwarning('Tuner', f'cannot read {tp}')
            sp = os.path.join(wd, 'source.png')
            rp = os.path.join(wd, 'roi.txt')
            if os.path.exists(sp) and os.path.exists(rp):
                self.src = cv2.imread(sp, cv2.IMREAD_GRAYSCALE)
                try:
                    meta = json.load(open(rp))
                    self.roi = meta.get('roi')
                    self.src_name = meta.get('source')
                    self.crop_angle = float(meta.get('crop_angle') or 0.0)
                except Exception:
                    self.roi = None
                if self.roi is None:
                    self.src = None
        self.refresh_template_page()

    def load_gt(self):
        wd = self.wd()
        p = os.path.join(wd, 'gt.json') if wd else ''
        self.gt = {}
        if p and os.path.exists(p):
            try:
                self.gt = json.load(open(p))
            except Exception:
                self.gt = {}

    # ------------------------------------------------------------------ images
    def add_images(self):
        files = filedialog.askopenfilenames(title='example images',
                                            filetypes=[('images', ' '.join('*' + e for e in IMG_EXT)), ('all', '*.*')])
        for f in files:
            self.add_image(f, self.g_all)

    def add_image(self, path, panel):
        path = os.path.normpath(path)
        if path in self.mats:
            return
        mat = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mat is None:
            self.set_status(f'cannot read {os.path.basename(path)}', 'err')
            return
        self.mats[path] = mat
        panel.add(path, mat, self.gt.get(os.path.basename(path)))
        self.refresh_steps()

    def move(self, path, src, dst):
        if path not in src.items:
            return
        src.remove(path)
        dst.add(path, self.mats[path], self.gt.get(os.path.basename(path)))
        self.refresh_steps()

    def drop(self, path):
        for panel in (self.g_all, self.g_pos, self.g_neg):
            if path in panel.items:
                panel.remove(path)
        self.mats.pop(path, None)
        self.refresh_steps()

    def _delete_hovered(self):
        if self.page != 'images' or self.running or self.verifying:
            return
        if isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry, tk.Text, tk.Listbox)):
            return
        for panel in (self.g_all, self.g_pos, self.g_neg):
            if panel.hover:
                self.drop(panel.hover)
                return

    # -- drag ----------------------------------------------------------------
    def drag_start(self, panel, path, ev):
        self.drag_cancel()
        self.drag = {'panel': panel, 'path': path, 'x': ev.x_root, 'y': ev.y_root, 'ghost': None}

    def drag_cancel(self):
        if self.drag and self.drag.get('ghost'):
            self.drag['ghost'].destroy()
        self.drag = None

    def _drag_motion(self, ev):
        d = self.drag
        if not d:
            return
        if d['ghost'] is None:
            if abs(ev.x_root - d['x']) + abs(ev.y_root - d['y']) < 6:
                return                       # a click, not a drag
            ghost = tk.Toplevel(self.root)
            ghost.overrideredirect(True)
            ghost.attributes('-topmost', True)
            tk.Label(ghost, text=os.path.basename(d['path']), bg=CARD2, fg=TEXT, font=FONT_SM,
                     padx=8, pady=3, highlightbackground=ACCENT, highlightthickness=1).pack()
            d['ghost'] = ghost
        d['ghost'].geometry(f'+{ev.x_root + 14}+{ev.y_root + 14}')

    def _drag_release(self, ev):
        d = self.drag
        if not d:
            return
        self.drag = None
        if d['ghost'] is None:
            return                           # plain click
        d['ghost'].destroy()
        target = self.panel_at(ev.x_root, ev.y_root)
        if target and target is not d['panel']:
            self.move(d['path'], d['panel'], target)

    def panel_at(self, x, y):
        try:
            w = self.root.winfo_containing(x, y)
        except (KeyError, tk.TclError):
            return None
        while w is not None:
            for p in (self.g_all, self.g_pos, self.g_neg):
                if w is p or w is p.canvas:
                    return p
            w = getattr(w, 'master', None)
        return None

    def preview(self, path):
        win = tk.Toplevel(self.root)
        win.configure(bg=BG)
        win.title(os.path.basename(path))
        photo = png_photo(self.mats[path], 1100)
        cv_ = tk.Canvas(win, bg='#000', width=photo.width(), height=photo.height(), highlightthickness=0)
        cv_.pack(padx=10, pady=10)
        cv_.create_image(0, 0, image=photo, anchor='nw')
        cv_.image = photo

    # ------------------------------------------------------------------ template
    def crop_picker(self):
        paths = list(self.mats.keys())
        if not paths:
            self.set_status('add images first, then crop the template from one', 'warn')
            return
        ImagePicker(self.root, self, paths)

    def crop_from(self, path):
        self.drag_cancel()
        wd = self.wd()
        if not wd or not os.path.isdir(wd):
            messagebox.showwarning('Tuner', 'choose a workdir first')
            return
        if self.running or self.verifying:
            self.set_status('busy — wait for the current run to finish', 'warn')
            return
        if path not in self.mats:
            return
        dlg = CropDialog(self.root, self.mats[path], f'crop template — {os.path.basename(path)}')
        self.root.wait_window(dlg)
        if dlg.result:
            cx, cy, w, h, ang = dlg.result
            try:
                roi = tuner.save_rotated_crop(wd, self.mats[path], cx, cy, w, h, ang,
                                              os.path.basename(path))
            except Exception as e:
                messagebox.showerror('Tuner', f'could not save the crop: {e}')
                return
            # gt.json poses were measured with the previous template: drop them
            gt_cleared = False
            gp = os.path.join(wd, 'gt.json')
            if os.path.exists(gp):
                try:
                    os.remove(gp)
                    gt_cleared = True
                except OSError:
                    pass
            if gt_cleared:
                self.load_gt()
                for panel in (self.g_all, self.g_pos, self.g_neg):
                    panel.refresh_badges(self.gt)
            self.reset_results()
            self.load_template()
            msg = f'template {roi[2]}x{roi[3]} cropped from {os.path.basename(path)}'
            if abs(ang) >= 0.05:
                msg += f' · rotated {ang:+.1f}°'
            if gt_cleared:
                msg += ' · gt.json cleared (poses belonged to the previous template)'
            self.set_status(msg, 'ok')
            self.show_page('template')

    def refresh_template_page(self):
        for cv_ in (self.src_canvas, self.tpl_canvas):
            cv_.delete('all')
        if self.tpl is None:
            self.tpl_info.config(text='no template yet\n\ndouble-click a positive image\n(or use Crop template...)')
            self.src_canvas.config(width=420, height=90)
            self.src_canvas.create_text(16, 16, anchor='nw', text='no source frame yet', fill=DIM, font=FONT_SM)
            self.tpl_canvas.config(width=420, height=90)
            self.tpl_canvas.create_text(16, 16, anchor='nw', text='no template yet', fill=DIM, font=FONT_SM)
            return
        th, tw = self.tpl.shape
        src_txt = self.src_name or ('yes' if self.src is not None else 'no')
        info = [f'template {tw} x {th} px', f'source: {src_txt}']
        if abs(self.crop_angle) >= 0.05:
            info.append(f'crop rotation: {self.crop_angle:+g}°  (source frame de-rotated, ROI upright)')
        info += [f'roi: {self.roi if self.roi else "—"}',
                 f'context pad: {tuner.CTX_PAD} px',
                 f'recipe: {"context (recommended)" if self.src is not None else "tight only"}']
        c = self.cons_current
        info.append(f'constraints: angle {c["min_angle"]:g}..{c["max_angle"]:g}° · '
                    f'target {c["target_qty"]}/positive')
        self.tpl_info.config(text='\n'.join(info))
        # template preview
        ph = png_photo(self.tpl, 270)
        self.tpl_canvas.config(width=ph.width(), height=ph.height())
        self.tpl_canvas.create_image(0, 0, image=ph, anchor='nw')
        self.tpl_canvas.image = ph
        # source frame: everything outside the context band is dimmed, the ROI
        # is green, the band actually trained into the model is orange
        if self.src is not None and self.roi:
            x, y, w, h = self.roi
            pad = tuner.CTX_PAD
            H, W = self.src.shape[:2]
            s = min(1.0, 640.0 / max(H, W))
            Wd, Hd = max(1, int(round(W * s))), max(1, int(round(H * s)))
            disp = cv2.cvtColor(self.src, cv2.COLOR_GRAY2BGR)
            if s < 1.0:
                disp = cv2.resize(disp, (Wd, Hd), interpolation=cv2.INTER_AREA)
            dark = cv2.convertScaleAbs(disp, alpha=0.30)
            X0, Y0 = int(max(0, x - pad) * s), int(max(0, y - pad) * s)
            X1, Y1 = int(min(W, x + w + pad) * s), int(min(H, y + h + pad) * s)
            if X1 > X0 and Y1 > Y0:
                dark[Y0:Y1, X0:X1] = disp[Y0:Y1, X0:X1]
            cv2.rectangle(dark, (X0, Y0), (max(X0, X1 - 1), max(Y0, Y1 - 1)), (60, 170, 255), 2)
            RX0, RY0 = int(round(x * s)), int(round(y * s))
            RX1, RY1 = int(round((x + w) * s)), int(round((y + h) * s))
            cv2.rectangle(dark, (RX0, RY0), (max(RX0, RX1 - 1), max(RY0, RY1 - 1)), (80, 220, 130), 2)
            ph2 = png_photo(dark)
            self.src_canvas.config(width=ph2.width(), height=ph2.height())
            self.src_canvas.create_image(0, 0, image=ph2, anchor='nw')
            self.src_canvas.image = ph2
        else:
            self.src_canvas.config(width=420, height=90)
            self.src_canvas.create_text(16, 16, anchor='nw', fill=DIM, font=FONT_SM,
                                        text='no source frame (tight recipe only)')

    # ------------------------------------------------------------------ tuning
    def start_tune(self):
        if self.running:
            return
        if self.verifying:
            self.set_status('verification in progress — wait a moment', 'warn')
            return
        try:
            cons = tuner.parse_constraints(self.min_angle_var.get(), self.max_angle_var.get(),
                                           self.qty_var.get())
        except tuner.SetupError as e:
            messagebox.showwarning('Tuner', str(e))
            self.show_page('template')
            return
        wd = self.wd()
        if not wd or not os.path.isdir(wd):
            messagebox.showwarning('Tuner', 'choose a workdir first')
            return
        if self.tpl is None:
            messagebox.showwarning('Tuner', 'crop the template first (double-click an image)')
            return
        if not self.g_pos.paths():
            messagebox.showwarning('Tuner', 'drag at least one image into Positives')
            return
        try:
            for sub, panel in (('pos', self.g_pos), ('neg', self.g_neg)):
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
                        try:
                            shutil.copyfile(src, dst)
                        except shutil.SameFileError:
                            pass
        except OSError as e:
            messagebox.showerror('Tuner', f'could not sync the image folders: {e}')
            return
        try:
            tuner.save_constraints(wd, cons)
        except OSError as e:
            self.set_status(f'could not save constraints: {e}', 'warn')
        self.cons_current = dict(cons)
        self.min_angle_var.set(f'{cons["min_angle"]:g}')
        self.max_angle_var.set(f'{cons["max_angle"]:g}')
        self.qty_var.set(str(cons['target_qty']))
        self.running = True
        self._vtoken = getattr(self, '_vtoken', 0) + 1      # invalidate any late verify
        self.tune_btn.config(state='disabled')
        self.set_status('tuning…', 'info')
        self.progress_total = (2 if self.src is not None else 1) * 2 * 2 * (3 if self.grid_var.get() == 'full' else 1)
        self.progress_done = 0
        self.progress.config(maximum=self.progress_total, value=0)
        cls = self.cls_var.get().strip() or None
        grid = self.grid_var.get()
        self.show_page('results')
        threading.Thread(target=self._worker, args=(wd, grid, cls, cons), daemon=True).start()

    def _worker(self, wd, grid, cls, cons):
        def log(s):
            self.q.put(('log', s))
            if s.startswith('  ') and 'recall' in s:
                self.q.put(('progress', None))
        try:
            rows, picks = tuner.run_tuning(wd, grid, cls, log=log, constraints=cons)
            self.q.put(('done', (rows, picks)))
        except Exception as e:
            self.q.put(('error', str(e)))

    def _on_done(self, rows, picks):
        self.running = False
        self.tune_btn.config(state='normal')
        self.rows = rows
        self.picks = picks
        self.load_gt()
        for panel in (self.g_pos, self.g_neg):
            panel.refresh_badges(self.gt)
        self.fill_cfg_table()
        for tag, card in self.cards.items():
            card.set_info(picks[tag] if picks else None)
            card.selected = False
        if picks:
            self.set_status(f'run complete — {len(rows)} configs · best gate {picks["best"]["gate"]:.1f}', 'ok')
            self.verify_pick('best')
        else:
            self.set_status('no config qualified — see console', 'warn')
            self.ver_summary.config(text='no qualifying config: no verification', fg=WARN)
        self.refresh_steps()

    # -- config table ---------------------------------------------------------
    def fill_cfg_table(self):
        for w in self.cfg_rows.winfo_children():
            w.destroy()
        if not self.rows:
            tk.Label(self.cfg_rows, text='no sweep yet — press TUNE (F5)', bg=CARD, fg=DIM,
                     font=FONT_SM, anchor='w').pack(fill='x', padx=6, pady=8)
            return
        heads = ('recipe', 'step', 'depth', 'feat', 'recall %', 'min true', 'confuser', 'margin', 'gate',
                 'ms thr 0', 'ms @ gate', 'picks')
        for c, h in enumerate(heads):
            tk.Label(self.cfg_rows, text=h, bg=CARD, fg=MUTED, font=('Segoe UI', 8),
                     anchor='w').grid(row=0, column=c, sticky='w', padx=6, pady=(0, 4))
        pick_of = {}
        if self.picks:
            for tag, r in self.picks.items():
                pick_of.setdefault((r['recipe'], r['step'], r['depth'], r['features']), []).append(tag)
        finite = [r['margin'] for r in self.rows
                  if isinstance(r['margin'], (int, float)) and math.isfinite(r['margin'])]
        max_margin = max(finite, default=0) or 1

        def _finite(v):
            return isinstance(v, (int, float)) and math.isfinite(v)

        for i, r in enumerate(self.rows, start=1):
            tags = pick_of.get((r['recipe'], r['step'], r['depth'], r['features']), [])
            bgrow = CARD2 if tags else CARD
            vals = (r['recipe'], r['step'], r['depth'], r['features'], f'{r["recall"]} %',
                    f'{r["min_pos"]:.1f}', f'{r["max_confuser"]:.1f}', None, f'{r["gate"]:.1f}',
                    f'{r["time_ms_med"]:.1f}', None, None)
            for c in range(len(heads)):
                if c == 7:
                    cell = tk.Frame(self.cfg_rows, bg=bgrow)
                    cell.grid(row=i, column=c, sticky='w', padx=6, pady=2)
                    bar = tk.Canvas(cell, width=96, height=14, bg=bgrow, highlightthickness=0)
                    frac = (r['margin'] / max_margin) if _finite(r['margin']) else 0
                    frac = max(0.0, min(1.0, frac))
                    bar.create_rectangle(0, 5, 96, 9, fill=BORDER, outline='')
                    col = GOLD if 'best' in tags else (OK if 'safest' in tags else (ACCENT if 'fastest' in tags else MUTED))
                    bar.create_rectangle(0, 5, max(2, int(96 * frac)), 9, fill=col, outline='')
                    bar.pack(side='left')
                    tk.Label(cell, text=f'{r["margin"]:.1f}', bg=bgrow, fg=TEXT,
                             font=FONT_SM).pack(side='left', padx=(6, 0))
                elif c == 10:
                    g = r.get('time_ms_gate')
                    if g is not None:
                        tk.Label(self.cfg_rows, text=f'{g:.1f}', bg=bgrow, fg=OK,
                                 font=FONT_BOLD, anchor='w').grid(row=i, column=c, sticky='w', padx=6, pady=2)
                elif c == 11:
                    if tags:
                        tcol = GOLD if 'best' in tags else (OK if 'safest' in tags else ACCENT)
                        tk.Label(self.cfg_rows, text=' · '.join(tags), bg=bgrow, fg=tcol,
                                 font=FONT_BOLD, anchor='w').grid(row=i, column=c, sticky='w', padx=6, pady=2)
                else:
                    tk.Label(self.cfg_rows, text=str(vals[c]), bg=bgrow, fg=TEXT,
                             font=FONT_SM, anchor='w').grid(row=i, column=c, sticky='w', padx=6, pady=2)

    # -- save config as ---------------------------------------------------------
    def save_config_as(self):
        """Save the selected pick as a named setup file, self-contained:
        shm_setup resolves template/source paths relative to the config file,
        so the pngs it references are copied next to it when saving elsewhere."""
        if not self.picks:
            messagebox.showwarning('Tuner', 'run Tune first')
            return
        wd = self.wd()
        tag = next((t for t, c in self.cards.items() if c.selected), 'best')
        r = self.picks[tag]
        path = filedialog.asksaveasfilename(
            title=f'save the {tag} config', defaultextension='.yml',
            initialfile=f'setup_{tag}.yml', initialdir=wd, parent=self.root,
            filetypes=[('YAML config', '*.yml'), ('all', '*.*')])
        if not path:
            return
        use_ctx = self.src is not None
        dstdir = os.path.dirname(os.path.abspath(path))
        copies = []
        for n in ['template.png'] + (['source.png'] if use_ctx else []):
            s, d = os.path.join(wd, n), os.path.join(dstdir, n)
            if os.path.normpath(s).lower() == os.path.normpath(d).lower():
                continue
            if os.path.exists(d) and not filecmp.cmp(s, d, shallow=False):
                if not messagebox.askyesno('Tuner', f'{d}\nalready exists — overwrite it?',
                                           parent=self.root):
                    return
                copies.append((s, d))
            elif not os.path.exists(d):
                copies.append((s, d))
        try:
            cls = self.cls_var.get().strip() or os.path.basename(wd)
            out = tuner.write_setup(wd, cls, tag, r, use_ctx, out=path)
            for s, d in copies:
                shutil.copyfile(s, d)
        except OSError as e:
            messagebox.showerror('Tuner', f'could not save the config: {e}')
            return
        msg = f'saved {out} — {tag} config, gate {r["gate"]}'
        if copies:
            msg += ' · ' + ' + '.join(os.path.basename(d) for _, d in copies) + ' copied next to it'
        self.set_status(msg, 'ok')
        self.log_line(f'saved {tag} config -> {out}  [gate {r["gate"]}, margin {r["margin"]},'
                      f' {r["time_ms_gate"]} ms at gate]'
                      + ('  + copied ' + ', '.join(os.path.basename(d) for _, d in copies) if copies else ''))

    # -- verification ---------------------------------------------------------
    def verify_pick(self, tag):
        if self.running or self.verifying or not self.picks or tag not in self.picks:
            return
        r = self.picks[tag]
        for t, card in self.cards.items():
            card.selected = (t == tag)
            card.redraw()
        self.verifying = True
        self._vtoken = getattr(self, '_vtoken', 0) + 1
        tok = self._vtoken
        self.ver_which = tag
        self.set_status(f'verifying the {tag} config…', 'info')
        self.ver_summary.config(text=f'verifying the {tag} config on your images…', fg=MUTED)
        pos = [(os.path.basename(p), self.mats[p]) for p in self.g_pos.paths()]
        neg = [(os.path.basename(p), self.mats[p]) for p in self.g_neg.paths()]
        threading.Thread(target=self._verify_worker, args=(tok, r, pos, neg), daemon=True).start()

    def _verify_worker(self, tok, r, pos, neg):
        try:
            pr, nr, ov = verify_config(r, r['gate'], self.tpl, self.src, self.roi, pos, neg, self.gt)
            self.q.put(('verify_done', (tok, pr, nr, ov)))
        except Exception as e:
            self.q.put(('verify_error', (tok, str(e))))

    def _on_verify_done(self, tok, pr, nr, ov):
        if tok != getattr(self, '_vtoken', None):
            return                              # stale result from an older run
        self.verifying = False
        self.verify_pos, self.verify_neg, self.overlay_entries = pr, nr, ov
        self.fill_ver_table()
        self.update_ver_summary()
        ok_n = sum(1 for v in pr if v['ok'])
        clean_neg = all(v['n_above'] == 0 for v in nr)
        self.set_status(f'verified: {ok_n}/{len(pr)} positive(s) PASS',
                        'ok' if (ok_n == len(pr) and clean_neg) else 'warn')

    def update_ver_summary(self):
        pr, nr = self.verify_pos, self.verify_neg
        qty = pr[0].get('qty', 1) if pr else 1
        ok_n = sum(1 for v in pr if v['ok'])
        clean_neg = all(v['n_above'] == 0 for v in nr)
        gt_bad = sum(1 for v in pr if not v.get('gt_ok', v['ok']))
        qty_bad = sum(1 for v in pr if v['n_above'] != qty)
        parts = [f'{self.ver_which} config: {ok_n}/{len(pr)} positives PASS '
                 f'(target {qty} match(es) above the gate)']
        if gt_bad:
            parts.append(f'{gt_bad} GT miss')
        if qty_bad:
            parts.append(f'{qty_bad} count mismatch')
        parts.append(f'negatives: max {max((v["score"] for v in nr), default=0):.1f}, '
                     f'{sum(v["n_above"] for v in nr)} above gate' if nr
                     else 'no negatives given (FP risk unmeasured)')
        self.ver_summary.config(text=' · '.join(parts),
                                fg=OK if ok_n == len(pr) and clean_neg else WARN)

    def fill_ver_table(self):
        for w in self.ver_rows.winfo_children():
            w.destroy()
        if not self.verify_pos and not self.verify_neg:
            return
        heads = ('image', 'score', 'Δ pos px', 'Δ angle°', 'matches', 'ms', 'status')
        for c, h in enumerate(heads):
            tk.Label(self.ver_rows, text=h, bg=CARD, fg=MUTED, font=('Segoe UI', 8),
                     anchor='w').grid(row=0, column=c, sticky='w', padx=4, pady=(0, 4))
        for i, v in enumerate(self.verify_pos, start=1):
            vals = (v['name'], f'{v["score"]:.1f}',
                    f'{v["dxy"]:.2f}' if v['dxy'] is not None else '—',
                    f'{v["dang"]:.2f}' if v['dang'] is not None else '—',
                    f'{v["n_above"]} / {v.get("qty", 1)}', f'{v["ms"]:.1f}')
            for c, val in enumerate(vals):
                tk.Label(self.ver_rows, text=val, bg=CARD, fg=TEXT, font=FONT_SM,
                         anchor='w').grid(row=i, column=c, sticky='w', padx=4, pady=1)
            tk.Label(self.ver_rows, text='PASS' if v['ok'] else 'FAIL', bg=CARD,
                     fg=OK if v['ok'] else ERR, font=FONT_BOLD).grid(row=i, column=6, sticky='w', padx=4)
        if self.verify_neg:
            r0 = len(self.verify_pos) + 2
            tk.Label(self.ver_rows, text='negatives', bg=CARD, fg=NEG, font=FONT_BOLD).grid(
                row=r0, column=0, sticky='w', padx=4, pady=(8, 2))
            for j, v in enumerate(self.verify_neg, start=r0 + 1):
                vals = (v['name'], f'{v["score"]:.1f}', '—', '—', f'{v["n_above"]} / 0',
                        f'{v["ms"]:.1f}')
                for c, val in enumerate(vals):
                    tk.Label(self.ver_rows, text=val, bg=CARD, fg=TEXT, font=FONT_SM,
                             anchor='w').grid(row=j, column=c, sticky='w', padx=4, pady=1)
                tk.Label(self.ver_rows, text='OK' if v['n_above'] == 0 else 'FP', bg=CARD,
                         fg=OK if v['n_above'] == 0 else ERR, font=FONT_BOLD).grid(
                    row=j, column=6, sticky='w', padx=4)

    def open_overlays(self):
        if not self.overlay_entries:
            messagebox.showinfo('Tuner', 'run Tune first — overlays appear after verification')
            return
        OverlayViewer(self.root, self.overlay_entries)

    # ------------------------------------------------------------------ queue
    def _poll(self):
        try:
            while True:
                try:
                    msg = self.q.get_nowait()
                except queue.Empty:
                    break
                if not (isinstance(msg, tuple) and len(msg) == 2):
                    continue
                kind, payload = msg
                if kind == 'log':
                    self.log_line(payload)
                elif kind == 'progress':
                    self.progress_done += 1
                    self.progress.config(value=self.progress_done)
                    self.set_status(f'tuning… {self.progress_done}/{self.progress_total}', 'info')
                elif kind == 'error':
                    self.running = False
                    self.tune_btn.config(state='normal')
                    self.log_line(f'ERROR: {payload}')
                    self.set_status(f'error: {payload}', 'err')
                    messagebox.showerror('Tuner', payload)
                elif kind == 'done':
                    self._on_done(*payload)
                elif kind == 'verify_done':
                    self._on_verify_done(*payload)
                elif kind == 'verify_error':
                    tok, msg = payload
                    if tok == getattr(self, '_vtoken', None):
                        self.verifying = False
                        self.log_line(f'VERIFY ERROR: {msg}')
                        self.ver_summary.config(text=f'verification failed: {msg}', fg=ERR)
                        self.set_status(f'verification failed: {msg}', 'err')
        except Exception as e:      # never let the poll loop die silently
            self.log_line(f'poll error: {e}')
        self.root.after(100, self._poll)

    # ------------------------------------------------------------------ misc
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
    app = TunerApp(root)
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        app.set_workdir(sys.argv[1])
    root.mainloop()


if __name__ == '__main__':
    main()
