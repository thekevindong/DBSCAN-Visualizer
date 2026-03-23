# dbscan visualizer - click to place points, run dbscan, see what happens
# built this for my data science class at pitt because i kinda got lost on the quiz 
# W AI 

import tkinter as tk
from tkinter import ttk
import math

# colors for clusters and stuff
COLORS = ["#534AB7", "#1D9E75", "#D85A30", "#D4537E", "#378ADD", "#639922", "#BA7517", "#E24B4A"]
LIGHT = ["#EEEDFE", "#E1F5EE", "#FAECE7", "#FBEAF0", "#E6F1FB", "#EAF3DE", "#FAEEDA", "#FCEBEB"]
SOFT = ["#AFA9EC", "#5DCAA5", "#F0997B", "#ED93B1", "#85B7EB", "#97C459", "#FAC775", "#F09595"]

BG = "#FAFAF8"
GRID_LINE = "#E0DED8"
GRID_BOLD = "#C8C6C0"
TXT = "#444441"
TXT_DIM = "#888780"
NOISE_DOT = "#D3D1C7"
NOISE_X = "#B4B2A9"

MAX_VISIBLE = 720  # max canvas display size before scrollbars kick in


# ============================================================================
# Pt class - represents a single point on the grid
# stores x/y coords plus a label (core/border/noise) and which cluster
# its assigned to after running dbscan. also handles euclidean distance
# between two points which is used everywhere in the algo
# ============================================================================
class Pt:
    """just a point erm"""
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.label = "unlabeled"
        self.cluster = -1

    def dist(self, other):
        return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)

    def __repr__(self):
        return f"({self.x},{self.y})"


# ============================================================================
# dbscan() - the core clustering algorithm
# takes a list of points, epsilon radius, min_points threshold, and unit scale
# labels every point as core, border, or noise and groups core points
# into clusters. border points get tacked onto the nearest core points
# cluster. this modifies the points in place and returns the count of
# clusters and noise points so we can display the results
# ============================================================================
def dbscan(points, eps, min_pts, unit):
    """the actual dbscan algo - labels points in place and returns cluster/noise counts
    unit = how many grid squares equal 1 unit of distance"""
    n = len(points)
    if n == 0:
        return 0, 0

    for p in points:
        p.label = "noise"
        p.cluster = -1

    # actual eps in grid squares
    grid_eps = eps / unit

    # get neighbors for each point (not including itself but we count itself for min_pts)
    neighbors = [
        [j for j in range(n) if j != i and points[i].dist(points[j]) <= grid_eps]
        for i in range(n)
    ]

    # figure out whos a core point
    for i in range(n):
        points[i].label = "core" if len(neighbors[i]) + 1 >= min_pts else "noise"

    # connect core points into clusters with a basic flood fill
    cid = -1
    visited = [False] * n
    for i in range(n):
        if points[i].label != "core" or visited[i]:
            continue
        cid += 1
        stack = [i]
        visited[i] = True
        points[i].cluster = cid
        while stack:
            cur = stack.pop()
            for nb in neighbors[cur]:
                if points[nb].label == "core" and not visited[nb]:
                    visited[nb] = True
                    points[nb].cluster = cid
                    stack.append(nb)

    # border points get assigned to nearest core points cluster
    for i in range(n):
        if points[i].label != "noise":
            continue
        for nb in neighbors[i]:
            if points[nb].label == "core":
                points[i].label = "border"
                points[i].cluster = points[nb].cluster
                break

    num_clusters = cid + 1
    noise_count = sum(1 for p in points if p.label == "noise")
    return num_clusters, noise_count


# ============================================================================
# make_icon() - generates the app icon programmatically
# draws a 32x32 pixel image with three little colored clusters
# and a gray noise dot so the app looks nice in the dock/taskbar
# no external image files needed which keeps the whole thing as
# a single python file
# AI did this. its kinda awesome
# ============================================================================
def make_icon():
    """draws a tiny dbscan-ish icon as a PhotoImage - 3 colored clusters with a noise dot"""
    img = tk.PhotoImage(width=32, height=32)

    def dot(cx, cy, r, color):
        for x in range(max(0, cx - r), min(32, cx + r + 1)):
            for y in range(max(0, cy - r), min(32, cy + r + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2:
                    img.put(color, (x, y))

    # purple cluster (top left)
    dot(8, 8, 4, "#534AB7")
    dot(12, 6, 3, "#AFA9EC")
    dot(6, 12, 3, "#AFA9EC")

    # teal cluster (bottom left)
    dot(10, 24, 4, "#1D9E75")
    dot(6, 22, 3, "#5DCAA5")
    dot(14, 26, 3, "#5DCAA5")

    # coral cluster (right)
    dot(24, 14, 4, "#D85A30")
    dot(26, 10, 3, "#F0997B")
    dot(28, 18, 3, "#F0997B")

    # noise dot
    dot(18, 20, 2, "#B4B2A9")

    return img


# ============================================================================
# App class - the main gui application
# handles all the tkinter stuff: building the window layout, drawing
# the grid and points on the canvas, handling click events for placing
# and removing points, running dbscan with the current slider values,
# and displaying results in the sidebar text box
# ============================================================================
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("DBSCAN Visualizer")
        self.root.configure(bg=BG)

        # set the app icon
        self.icon = make_icon()
        self.root.iconphoto(True, self.icon)

        self.grid_size = 16
        self.cell = 38
        self.margin = 30
        self.points = []
        self.ran = False

        self.build()
        self.apply_grid_size()

    # ========================================================================
    # build() - constructs the entire gui layout
    # sets up the ttk styles, creates the main frame with a canvas on the
    # left and a sidebar on the right. the sidebar has the grid size entry,
    # unit distance slider, epsilon slider, min_points slider, run/clear
    # buttons, results text box, legend, and point counter. the canvas
    # uses a grid layout so scrollbars can be shown/hidden cleanly
    # ========================================================================
    def build(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TXT, font=("Helvetica", 11))
        style.configure("Bold.TLabel", font=("Helvetica", 13, "bold"), foreground=TXT, background=BG)
        style.configure("Dim.TLabel", foreground=TXT_DIM, background=BG, font=("Helvetica", 10))
        style.configure("TButton", font=("Helvetica", 11), padding=(12, 6))
        style.configure("Big.TButton", font=("Helvetica", 11, "bold"), padding=(16, 8))

        main = ttk.Frame(self.root)
        main.pack(padx=16, pady=16, fill="both", expand=True)

        # top row
        top = ttk.Frame(main)
        top.pack(fill="x", pady=(0, 10))
        ttk.Label(top, text="DBSCAN visualizer", style="Bold.TLabel").pack(side="left")
        self.grid_info_lbl = ttk.Label(top, text=f"{self.grid_size}x{self.grid_size} grid", style="Dim.TLabel")
        self.grid_info_lbl.pack(side="right")

        # body = canvas area + sidebar
        body = ttk.Frame(main)
        body.pack(fill="both", expand=True)

        # canvas wrapper with scrollbars always present (hidden when not needed)
        self.canvas_frame = ttk.Frame(body)
        self.canvas_frame.pack(side="left", fill="both", expand=True)

        self.xscroll = tk.Scrollbar(self.canvas_frame, orient="horizontal")
        self.yscroll = tk.Scrollbar(self.canvas_frame, orient="vertical")

        self.canvas = tk.Canvas(
            self.canvas_frame, bg="white", highlightthickness=0, cursor="crosshair",
            xscrollcommand=self.xscroll.set, yscrollcommand=self.yscroll.set
        )
        self.xscroll.config(command=self.canvas.xview)
        self.yscroll.config(command=self.canvas.yview)

        # grid layout so we can show/hide scrollbars without reflowing
        self.canvas_frame.grid_rowconfigure(0, weight=1)
        self.canvas_frame.grid_columnconfigure(0, weight=1)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Button-2>", self.rclick)
        self.canvas.bind("<Button-3>", self.rclick)

        # sidebar
        sidebar = ttk.Frame(body)
        sidebar.pack(side="left", fill="y", anchor="n", padx=(16, 0))

        # -- grid size: text entry + apply button --
        ttk.Label(sidebar, text="Grid size").pack(anchor="w")
        gf = ttk.Frame(sidebar)
        gf.pack(fill="x", pady=(2, 12))
        self.grid_entry = tk.Entry(
            gf, width=6, font=("Helvetica", 13), relief="flat",
            bg="white", fg=TXT, insertbackground=TXT,
            highlightthickness=1, highlightcolor="#AFA9EC", highlightbackground=GRID_LINE
        )
        self.grid_entry.insert(0, str(self.grid_size))
        self.grid_entry.pack(side="left", padx=(0, 6))
        self.grid_entry.bind("<Return>", lambda e: self.apply_grid_size())
        ttk.Button(gf, text="Apply", command=self.apply_grid_size).pack(side="left")

        # -- unit distance --
        ttk.Label(sidebar, text="Unit distance").pack(anchor="w")
        ttk.Label(sidebar, text="(grid squares per 1 unit)", style="Dim.TLabel").pack(anchor="w")
        uf = ttk.Frame(sidebar)
        uf.pack(fill="x", pady=(2, 12))
        self.unit_var = tk.DoubleVar(value=1.0)
        self.unit_lbl = ttk.Label(uf, text="1.0", font=("Helvetica", 13, "bold"))
        self.unit_lbl.pack(side="right")
        tk.Scale(
            uf, from_=0.25, to=5.0, resolution=0.25, orient="horizontal",
            variable=self.unit_var, showvalue=False, length=180, bg=BG,
            troughcolor=GRID_LINE, highlightthickness=0, activebackground="#D85A30",
            sliderrelief="flat", command=lambda v: self.unit_lbl.config(text=v)
        ).pack(side="left", fill="x", expand=True)

        # -- epsilon slider --
        ttk.Label(sidebar, text="e (radius)").pack(anchor="w")
        ef = ttk.Frame(sidebar)
        ef.pack(fill="x", pady=(2, 12))
        self.eps_var = tk.IntVar(value=2)
        self.eps_lbl = ttk.Label(ef, text="2", font=("Helvetica", 13, "bold"))
        self.eps_lbl.pack(side="right")
        tk.Scale(
            ef, from_=1, to=10, orient="horizontal", variable=self.eps_var,
            showvalue=False, length=180, bg=BG, troughcolor=GRID_LINE,
            highlightthickness=0, activebackground="#534AB7", sliderrelief="flat",
            command=lambda v: self.eps_lbl.config(text=v)
        ).pack(side="left", fill="x", expand=True)

        # -- min_points slider --
        ttk.Label(sidebar, text="min_points").pack(anchor="w")
        mf = ttk.Frame(sidebar)
        mf.pack(fill="x", pady=(2, 16))
        self.mp_var = tk.IntVar(value=3)
        self.mp_lbl = ttk.Label(mf, text="3", font=("Helvetica", 13, "bold"))
        self.mp_lbl.pack(side="right")
        tk.Scale(
            mf, from_=1, to=10, orient="horizontal", variable=self.mp_var,
            showvalue=False, length=180, bg=BG, troughcolor=GRID_LINE,
            highlightthickness=0, activebackground="#1D9E75", sliderrelief="flat",
            command=lambda v: self.mp_lbl.config(text=v)
        ).pack(side="left", fill="x", expand=True)

        # buttons
        bf = ttk.Frame(sidebar)
        bf.pack(fill="x", pady=(0, 16))
        ttk.Button(bf, text="Run DBSCAN", style="Big.TButton", command=self.run).pack(fill="x", pady=(0, 6))
        ttk.Button(bf, text="Clear", command=self.clear).pack(fill="x")

        # results box
        rf = ttk.Frame(sidebar)
        rf.pack(fill="x", anchor="n", pady=(8, 0))
        self.results = tk.Text(
            rf, width=30, height=16, font=("Menlo", 10), bg="white",
            fg=TXT, relief="flat", highlightthickness=1,
            highlightbackground=GRID_LINE, wrap="word", state="disabled"
        )
        self.results.pack(fill="both")

        # legend dots
        leg = ttk.Frame(sidebar)
        leg.pack(fill="x", pady=(10, 0))
        for name, color in [("Core", "#534AB7"), ("Border", "#85B7EB"), ("Noise", NOISE_X)]:
            f = ttk.Frame(leg)
            f.pack(side="left", padx=(0, 12))
            dot = tk.Canvas(f, width=12, height=12, bg=BG, highlightthickness=0)
            dot.create_oval(1, 1, 11, 11, fill=color, outline="")
            dot.pack(side="left", padx=(0, 3))
            ttk.Label(f, text=name, style="Dim.TLabel").pack(side="left")

        # lil point counter
        self.counter = ttk.Label(sidebar, text="0 points", style="Dim.TLabel")
        self.counter.pack(pady=(10, 0), anchor="w")

    # -- grid resizing without destroying the canvas --

    # ========================================================================
    # apply_grid_size() - resizes the grid without flickering
    # reads the text entry, clamps it to 3-100, then reconfigures the
    # canvas dimensions and scroll region in place instead of destroying
    # and rebuilding widgets. shows/hides scrollbars as needed and
    # scrolls to the bottom-left so the origin (0,0) stays visible
    # ========================================================================
    def apply_grid_size(self):
        """reads the grid size entry and resizes - no window flicker"""
        try:
            new = int(self.grid_entry.get())
            new = max(3, min(100, new))  # clamp to sane range
        except ValueError:
            # if they typed garbage just reset to current
            self.grid_entry.delete(0, "end")
            self.grid_entry.insert(0, str(self.grid_size))
            return

        self.grid_entry.delete(0, "end")
        self.grid_entry.insert(0, str(new))

        self.grid_size = new
        self.grid_info_lbl.config(text=f"{new}x{new} grid")

        # toss points outside the new grid
        self.points = [p for p in self.points if 0 <= p.x <= new and 0 <= p.y <= new]
        self.ran = False
        self.update_counter()

        sz = self.canvas_size()
        needs_scroll = sz > MAX_VISIBLE
        visible = min(sz, MAX_VISIBLE)

        # update canvas size and scroll region
        self.canvas.config(width=visible, height=visible, scrollregion=(0, 0, sz, sz))

        # show or hide scrollbars
        if needs_scroll:
            self.yscroll.grid(row=0, column=1, sticky="ns")
            self.xscroll.grid(row=1, column=0, sticky="ew")
        else:
            self.yscroll.grid_forget()
            self.xscroll.grid_forget()

        # scroll to bottom-left so origin is visible
        self.canvas.update_idletasks()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(1)

        self.draw()

    # -- grid math stuff --

    def canvas_size(self):
        return self.grid_size * self.cell + self.margin * 2

    def to_px(self, gx, gy):
        return self.margin + gx * self.cell, self.margin + (self.grid_size - gy) * self.cell

    def to_grid(self, px, py):
        return round((px - self.margin) / self.cell), self.grid_size - round((py - self.margin) / self.cell)

    # -- drawing --

    # ========================================================================
    # draw() - renders everything on the canvas
    # clears the canvas and redraws grid lines, axis labels, epsilon
    # radius circles for core points (if dbscan has been run), and
    # all the point dots with their coordinate labels. uses stipple
    # patterns to make the cluster circles and dots semi-transparent
    # so you can still see the grid underneath
    # ========================================================================
    def draw(self):
        c = self.canvas
        c.delete("all")
        m, gs = self.margin, self.grid_size

        # grid lines
        for i in range(gs + 1):
            color = GRID_BOLD if i % 5 == 0 else GRID_LINE
            x = m + i * self.cell
            c.create_line(x, m, x, m + gs * self.cell, fill=color, width=0.5)
            y = m + i * self.cell
            c.create_line(m, y, m + gs * self.cell, y, fill=color, width=0.5)

        # axis numbers
        for i in range(gs + 1):
            c.create_text(m + i * self.cell, m + gs * self.cell + 14, text=str(i), font=("Helvetica", 9), fill=TXT_DIM)
            c.create_text(m - 14, m + (gs - i) * self.cell, text=str(i), font=("Helvetica", 9), fill=TXT_DIM)

        # epsilon radius circles behind core points
        if self.ran:
            eps = self.eps_var.get()
            unit = self.unit_var.get()
            grid_eps = eps / unit
            for p in self.points:
                if p.label != "core":
                    continue
                px, py = self.to_px(p.x, p.y)
                r = grid_eps * self.cell
                clr = COLORS[p.cluster % len(COLORS)]
                c.create_oval(px - r, py - r, px + r, py + r,
                              fill=LIGHT[p.cluster % len(LIGHT)],
                              outline=clr, width=0.5, stipple="gray25")

        # the actual points
        for p in self.points:
            px, py = self.to_px(p.x, p.y)

            if not self.ran:
                c.create_oval(px - 5, py - 5, px + 5, py + 5, fill=TXT, outline="")
            elif p.label == "core":
                clr = COLORS[p.cluster % len(COLORS)]
                c.create_oval(px - 7, py - 7, px + 7, py + 7, fill=clr, outline=clr,
                              width=1.5, stipple="gray50")
            elif p.label == "border":
                fill = SOFT[p.cluster % len(SOFT)]
                outline = COLORS[p.cluster % len(COLORS)]
                c.create_oval(px - 6, py - 6, px + 6, py + 6, fill=fill, outline=outline,
                              width=1.5, stipple="gray50")
            else:
                c.create_oval(px - 5, py - 5, px + 5, py + 5, fill=NOISE_DOT, outline=NOISE_X,
                              stipple="gray50")
                c.create_line(px - 3, py - 3, px + 3, py + 3, fill="#888780", width=1.5)
                c.create_line(px + 3, py - 3, px - 3, py + 3, fill="#888780", width=1.5)

            c.create_text(px + 10, py - 8, text=f"({p.x},{p.y})", anchor="w",
                          font=("Helvetica", 8), fill=TXT_DIM)

    # -- event handlers --

    # ========================================================================
    # click() - handles left click on the canvas
    # converts the pixel coordinates to grid coordinates (accounting for
    # scroll offset), then either removes the point if one already exists
    # at that grid position or places a new one. resets the dbscan results
    # since the point set changed and redraws everything
    # ========================================================================
    def click(self, event):
        cx, cy = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        gx, gy = self.to_grid(cx, cy)
        if not (0 <= gx <= self.grid_size and 0 <= gy <= self.grid_size):
            return

        idx = next((i for i, p in enumerate(self.points) if p.x == gx and p.y == gy), -1)
        self.points.pop(idx) if idx >= 0 else self.points.append(Pt(gx, gy))
        self.ran = False
        self.update_counter()
        self.draw()

    def rclick(self, event):
        """right click removes the closest point within range"""
        cx, cy = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        gx, gy = self.to_grid(cx, cy)
        dists = [(i, math.sqrt((p.x - gx) ** 2 + (p.y - gy) ** 2)) for i, p in enumerate(self.points)]
        best = min(dists, key=lambda x: x[1]) if dists else None
        if best and best[1] <= 1.5:
            self.points.pop(best[0])
            self.ran = False
            self.update_counter()
            self.draw()

    def run(self):
        if not self.points:
            return
        eps, mp = self.eps_var.get(), self.mp_var.get()
        unit = self.unit_var.get()
        nc, noise = dbscan(self.points, eps, mp, unit)
        self.ran = True
        self.draw()
        self.show_results(nc, noise, eps, mp, unit)

    def clear(self):
        self.points.clear()
        self.ran = False
        self.update_counter()
        self.set_results("")
        self.draw()

    # -- helpers --

    def update_counter(self):
        n = len(self.points)
        self.counter.config(text=f"{n} point{'s' if n != 1 else ''}")

    def set_results(self, text):
        self.results.config(state="normal")
        self.results.delete("1.0", "end")
        self.results.insert("1.0", text)
        self.results.config(state="disabled")

    # ========================================================================
    # show_results() - formats and displays the dbscan output
    # builds a text summary showing the parameters used, total counts
    # for clusters/noise/core/border, then lists out each cluster with
    # its member points and labels, followed by any noise points at
    # the bottom. writes it all into the sidebar text box
    # ========================================================================
    def show_results(self, nc, noise, eps, mp, unit):
        lines = [
            f"e={eps}  min_points={mp}  unit={unit}",
            "─" * 32,
            f"Clusters: {nc}",
            f"Noise:    {noise}",
            f"Core:     {sum(1 for p in self.points if p.label == 'core')}",
            f"Border:   {sum(1 for p in self.points if p.label == 'border')}",
            "",
        ]

        for i in range(nc):
            members = [p for p in self.points if p.cluster == i]
            core = sum(1 for p in members if p.label == "core")
            border = sum(1 for p in members if p.label == "border")
            lines.append(f"Cluster {i + 1}  ({core}c {border}b)")
            lines += [f"  {p} {p.label}" for p in members]

        noise_pts = [p for p in self.points if p.label == "noise"]
        if noise_pts:
            lines.append(f"\nNoise ({len(noise_pts)})")
            lines += [f"  {p}" for p in noise_pts]

        self.set_results("\n".join(lines))


if __name__ == "__main__":
    root = tk.Tk()
    root.resizable(True, True)
    App(root)
    root.mainloop()