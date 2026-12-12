"""Touch-friendly app for the Oscar screen: a live view of the current scan, statistics and history.

Navigate with the buttons along the bottom, the keys 1/2/3 or the left/right arrows. The live view
takes over by itself whenever an item is dropped. Esc quits.

Tkinter has to run in the main thread, so the pipeline runs in a worker thread (see Display.run)
and talks to the screen through a queue; every method here is safe to call from the worker.

    python -m ui.display            # demo with fake scans, no hardware needed
"""

import queue
import threading
from pathlib import Path

from PIL import Image, ImageTk

from ui import stats

POLL_MS = 50
LOG_FILE = Path("output/barcode/scans.jsonl")
HISTORY_ROWS = 100
ROTUNDA = Path(__file__).resolve().parent.parent / "data" / "rotunda.jpeg"
IDLE_AFTER_MS = 5000  # a result stays up this long, then the screen goes back to idle
UVA_BLUE, UVA_ORANGE = "#232D4B", "#E57200"

# live state -> (background, text colour, big symbol; None = the Rotunda picture)
THEMES = {
    "idle":      (UVA_BLUE, UVA_ORANGE, None),
    "scanning":  ("#1d4ed8", "#ffffff", "…"),
    "correct":   ("#15803d", "#ffffff", "✓"),
    "incorrect": ("#b91c1c", "#ffffff", "✗"),
    "unknown":   ("#b45309", "#ffffff", "?"),
    "no_scan":   ("#b45309", "#ffffff", "!"),
}
PAGE_BG, CARD_BG, TEXT, MUTED = "#0f172a", "#1e293b", "#f1f5f9", "#94a3b8"
GOOD, BAD, WARN, ACCENT = "#22c55e", "#ef4444", "#f59e0b", UVA_ORANGE
RESULT_COLOURS = {"correct": GOOD, "incorrect": BAD, "unknown": WARN}
SCREENS = ("Live", "Stats", "History")
IDLE = ("idle", "OSCAR", "Drop the card into the correct bin!")


def describe(bin_name, record, correct):
    """(state, title, detail) for a finished scan. record is None if nothing was read."""
    if record is None:
        return "no_scan", "Couldn't read the barcode", "Hold the barcode up to the scanner and try again"
    if record["category"] == "unknown":
        return "unknown", "Unknown item", f"Barcode {record['barcode']} isn't in our list"
    if correct:
        return "correct", "Correct!", f"{record['name']} goes in {bin_name}"
    return "incorrect", "Not quite", f"{record['name']} belongs in {record['category']}, not {bin_name}"


class Display:
    def __init__(self, fullscreen=True, log_file=LOG_FILE):
        import tkinter as tk  # imported here so this file still loads where there is no display
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self._events = queue.Queue()
        self.records = stats.load_scans(log_file)  # newest last; grows as scans come in
        self.unread = 0  # reads that found no barcode, this session

        self.root = tk.Tk()
        self.root.title("Oscar")
        self.root.config(bg=PAGE_BG)
        self.root.attributes("-fullscreen", fullscreen)
        if not fullscreen:
            self.root.geometry("1024x600")
        self.root.bind("<Escape>", lambda _e: self.root.destroy())
        self.root.bind("<Left>", lambda _e: self._step(-1))
        self.root.bind("<Right>", lambda _e: self._step(1))
        for i, name in enumerate(SCREENS):
            self.root.bind(str(i + 1), lambda _e, n=name: self.go(n))

        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        self.frames = {}
        self._build_live()
        self._build_stats()
        self._build_history()
        self._build_nav()

        self.current = None
        self.go("Live")
        self._apply(*IDLE)
        self.root.after(POLL_MS, self._poll)

    # ---- navigation ----

    def _build_nav(self):
        tk = self.tk
        bar = tk.Frame(self.root, bg=CARD_BG)
        bar.grid(row=1, column=0, sticky="ew")
        self.tabs = {}
        for i, name in enumerate(SCREENS):
            bar.columnconfigure(i, weight=1, uniform="tab")
            tab = tk.Label(bar, text=name, font=("Helvetica", 24, "bold"), pady=18, bg=CARD_BG, fg=MUTED)
            tab.grid(row=0, column=i, sticky="ew")
            tab.bind("<Button-1>", lambda _e, n=name: self.go(n))
            self.tabs[name] = tab

    def go(self, name):
        self.current = name
        self.frames[name].tkraise()
        for n, tab in self.tabs.items():
            tab.config(fg=ACCENT if n == name else MUTED, bg=PAGE_BG if n == name else CARD_BG)
        if name == "Stats":
            self._refresh_stats()
        elif name == "History":
            self._refresh_history()

    def _step(self, direction):
        self.go(SCREENS[(SCREENS.index(self.current) + direction) % len(SCREENS)])

    def _add_frame(self, name):
        frame = self.tk.Frame(self.root, bg=PAGE_BG)
        frame.grid(row=0, column=0, sticky="nsew")
        self.frames[name] = frame
        return frame

    # ---- live ----

    def _build_live(self):
        tk = self.tk
        self.live = self._add_frame("Live")
        self.symbol = tk.Label(self.live, font=("Helvetica", 140, "bold"))
        self.title = tk.Label(self.live, font=("Helvetica", 52, "bold"))
        self.detail = tk.Label(self.live, font=("Helvetica", 28))
        self.symbol.pack(expand=True, pady=(30, 0))
        self.title.pack()
        self.detail.pack(expand=True, pady=(10, 30))
        self.live.bind("<Configure>", self._on_live_resize)
        self.state = None
        self._idle_timer = None
        self._rotunda_size = 0
        self._rotunda_source = Image.open(ROTUNDA).convert("RGB")
        self._set_rotunda(300)  # until the window reports its real size

    def _on_live_resize(self, e):
        self.detail.config(wraplength=max(200, e.width - 80))
        self._set_rotunda(min(e.height * 0.4, e.width * 0.5))  # leaves room for the title and detail

    def _set_rotunda(self, size):
        """Scale the picture to fit inside a size x size square, keeping its proportions."""
        size = int(size)
        if size < 60 or size == self._rotunda_size:
            return
        self._rotunda_size = size
        picture = self._rotunda_source.copy()
        picture.thumbnail((size, size), Image.LANCZOS)
        self._rotunda = ImageTk.PhotoImage(picture)  # kept on self: tk drops an image nothing refers to
        if self.state == "idle":
            self.symbol.config(image=self._rotunda)

    def _apply(self, state, title, detail):
        bg, fg, symbol = THEMES[state]
        self.state = state
        self.live.config(bg=bg)
        if symbol is None:
            self.symbol.config(image=self._rotunda, text="")
        else:
            self.symbol.config(image="", text=symbol)
        for label, text in ((self.title, title), (self.detail, detail)):
            label.config(text=text)
        for label in (self.symbol, self.title, self.detail):
            label.config(bg=bg, fg=fg)

        if self._idle_timer:  # a new state replaces any countdown to idle
            self.root.after_cancel(self._idle_timer)
            self._idle_timer = None
        if state not in ("idle", "scanning"):
            self._idle_timer = self.root.after(IDLE_AFTER_MS, lambda: self._apply(*IDLE))

    # ---- stats ----

    def _build_stats(self):
        tk = self.tk
        frame = self._add_frame("Stats")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)

        tiles = tk.Frame(frame, bg=PAGE_BG)
        tiles.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))
        self.tiles = {}
        for i, (key, label) in enumerate((("total", "Items scanned"), ("accuracy", "Sorted correctly"),
                                          ("unknown", "Unknown items"), ("unread", "Unread (this session)"))):
            tiles.columnconfigure(i, weight=1, uniform="tile")
            card = tk.Frame(tiles, bg=CARD_BG)
            card.grid(row=0, column=i, sticky="nsew", padx=6)
            value = tk.Label(card, font=("Helvetica", 44, "bold"), bg=CARD_BG, fg=TEXT)
            value.pack(pady=(14, 0))
            tk.Label(card, text=label, font=("Helvetica", 16), bg=CARD_BG, fg=MUTED).pack(pady=(0, 14))
            self.tiles[key] = value

        self.chart = tk.Canvas(frame, bg=CARD_BG, highlightthickness=0)
        self.chart.grid(row=1, column=0, sticky="nsew", padx=26, pady=(10, 20))
        self.chart.bind("<Configure>", lambda _e: self._draw_chart())
        self.summary = stats.summarize([])

    def _refresh_stats(self):
        self.summary = s = stats.summarize(self.records, self.unread)
        accuracy = "–" if s["accuracy"] is None else f"{s['accuracy']:.0%}"
        self.tiles["total"].config(text=s["total"])
        self.tiles["accuracy"].config(text=accuracy)
        self.tiles["unknown"].config(text=s["unknown"])
        self.tiles["unread"].config(text=s["unread"])
        self._draw_chart()

    def _draw_chart(self):
        c, s = self.chart, self.summary
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50:
            return
        c.create_text(20, 22, anchor="w", text="Per bin", font=("Helvetica", 20, "bold"), fill=TEXT)
        per_bin = s["per_bin"]
        biggest = max([sum(v.values()) for v in per_bin.values()] + [1])
        top = 56
        row_h = min(54, (h - top - 90) // max(1, len(per_bin)))
        label_w, bar_w = 130, w - 130 - 120
        for i, (name, counts) in enumerate(per_bin.items()):
            y = top + i * row_h
            c.create_text(20, y + row_h / 2 - 4, anchor="w", text=name.title(), font=("Helvetica", 18), fill=TEXT)
            x = label_w
            for kind in ("correct", "incorrect", "unknown"):
                width = counts[kind] / biggest * bar_w
                if width:
                    c.create_rectangle(x, y + 4, x + width, y + row_h - 14, fill=RESULT_COLOURS[kind], width=0)
                    x += width
            c.create_text(x + 10, y + row_h / 2 - 4, anchor="w", text=str(sum(counts.values())),
                          font=("Helvetica", 16), fill=MUTED)
        legend_y = top + len(per_bin) * row_h + 6
        for i, kind in enumerate(("correct", "incorrect", "unknown")):
            x = 20 + i * 150
            c.create_rectangle(x, legend_y, x + 16, legend_y + 16, fill=RESULT_COLOURS[kind], width=0)
            c.create_text(x + 24, legend_y + 8, anchor="w", text=kind.title(), font=("Helvetica", 14), fill=MUTED)
        if s["top_items"]:
            names = ", ".join(f"{name} ×{n}" for name, n in s["top_items"])
            c.create_text(20, legend_y + 44, anchor="w", width=w - 40, font=("Helvetica", 16), fill=MUTED,
                          text=f"Most scanned: {names}")

    # ---- history ----

    def _build_history(self):
        ttk = self.ttk
        frame = self._add_frame("History")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Oscar.Treeview", background=CARD_BG, fieldbackground=CARD_BG, foreground=TEXT,
                        rowheight=42, font=("Helvetica", 18), borderwidth=0)
        style.configure("Oscar.Treeview.Heading", background=PAGE_BG, foreground=MUTED, font=("Helvetica", 16, "bold"))
        style.map("Oscar.Treeview", background=[("selected", "#334155")])
        columns = (("time", "Time", 170), ("item", "Item", 330), ("bin", "Bin", 150), ("result", "Result", 220))
        self.history = ttk.Treeview(frame, columns=[c[0] for c in columns], show="headings", style="Oscar.Treeview")
        for key, heading, width in columns:
            self.history.heading(key, text=heading)
            self.history.column(key, width=width, anchor="w")
        for kind, colour in RESULT_COLOURS.items():
            self.history.tag_configure(kind, foreground=colour)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.history.yview)
        self.history.configure(yscrollcommand=scroll.set)
        self.history.grid(row=0, column=0, sticky="nsew", padx=(20, 0), pady=20)
        scroll.grid(row=0, column=1, sticky="ns", padx=(0, 20), pady=20)

    def _refresh_history(self):
        self.history.delete(*self.history.get_children())
        for r in reversed(self.records[-HISTORY_ROWS:]):
            kind = stats.outcome(r)
            when = r["timestamp"].replace("T", " ")[5:16]  # "MM-DD HH:MM"
            name = r["name"] if kind != "unknown" else f"({r['barcode']})"
            if kind == "incorrect":
                label = f"Wrong: it's {r['category']}"
            else:
                label = kind.title()
            self.history.insert("", "end", values=(when, name, r["scanner"].title(), label), tags=(kind,))

    # ---- worker-thread API ----

    def _poll(self):
        shown = changed = False
        try:
            while True:
                event = self._events.get_nowait()
                if event[0] == "scan":
                    _, record = event
                    if record is None:
                        self.unread += 1
                    else:
                        self.records.append(record)
                    changed = True
                else:
                    self._apply(*event[1:])
                    shown = event[1] != "idle"
        except queue.Empty:
            pass
        if shown:
            self.go("Live")  # a scan is under way: show it, wherever the user was
        elif changed and self.current in ("Stats", "History"):
            self.go(self.current)  # redraw with the new numbers
        self.root.after(POLL_MS, self._poll)

    def show(self, state, title, detail=""):
        self._events.put(("show", state, title, detail))

    def idle(self):
        self.show(*IDLE)

    def scanning(self, bin_name):
        self.show("scanning", "Scanning…", f"Item detected in {bin_name}")

    def result(self, bin_name, record, correct):
        self._events.put(("scan", record))
        self.show(*describe(bin_name, record, correct))

    def run(self, worker, stop_worker=None):
        """Run worker() in a thread and the window in this one. Returns when the window closes."""
        worker_thread = threading.Thread(target=worker, daemon=True)
        worker_thread.start()
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass
        finally:
            if stop_worker is not None:
                stop_worker()
            worker_thread.join()


class NullDisplay:
    """Does nothing, for running without a screen."""
    def idle(self): pass
    def scanning(self, bin_name): pass
    def result(self, bin_name, record, correct): pass
    def run(self, worker, stop_worker=None):
        try:
            worker()
        finally:
            if stop_worker is not None:
                stop_worker()


def main():
    """Demo: fake scans arrive every few seconds, so you can try the screens. Nothing is logged."""
    import itertools
    import random
    from datetime import datetime

    items = [("Chip bag", "trash"), ("Mayo bottle", "recycling"), ("Banana peel", "compost"),
             ("Cookies", "trash"), ("Cereal bar", "trash")]
    display = Display(fullscreen=False, log_file="/nonexistent")
    scans = itertools.count()

    def drop():
        n = next(scans)
        bin_name = random.choice(stats.BINS)
        if n % 5 == 4:
            display.result(bin_name, None, False)
        else:
            name, category = random.choice(items)
            record = {"timestamp": datetime.now().isoformat(timespec="seconds"), "scanner": bin_name,
                      "barcode": f"0000{n}", "name": name, "category": category}
            display.result(bin_name, record, category == bin_name)
        display.root.after(4000, display.idle)
        display.root.after(8000, drop)

    display.root.after(1000, drop)
    display.root.mainloop()


if __name__ == "__main__":
    main()
