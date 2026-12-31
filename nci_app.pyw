"""NCI image encryption: a small desktop app for showing the scheme in class.

Double-click "Start NCI.bat" on Windows (it installs numpy and Pillow the first time),
or run:  python nci_app.pyw
"""
import hashlib
import os
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import numpy as np
    from PIL import Image, ImageTk
    from nci import container
except ImportError as e:  # shown in a window, because pythonw has no console
    r = tk.Tk(); r.withdraw()
    messagebox.showerror("NCI image encryption",
                         f"A package is missing: {e.name}.\n\nDouble-click “Start NCI.bat” to install it, "
                         f"or run:\npip install numpy pillow")
    sys.exit(1)

# ---------------------------------------------------------------- look
PAPER = "#F4F6F2"      # window
STAGE = "#DCE2DE"      # behind the images
INK = "#15201D"        # text
QUIET = "#5E6B66"      # secondary text
RULE = "#CBD3CE"       # hairlines and outlines
FIELD = "#FBFCFA"      # secondary buttons
GREEN = "#0F5E48"      # main action, good result
GREEN_DARK = "#0A4536"
RED = "#B9452E"        # bad result
DISABLED = "#9AA6A1"

SAMPLE = os.path.join(HERE, "samples", "astronaut.png")
_SCALE = [1.0]


def PX(n):
    """Pixels at 96 dpi, scaled to the screen."""
    return max(1, int(round(n * _SCALE[0])))


def pick_font(root):
    have = set(tkfont.families(root))
    for name in ("Segoe UI", "Inter", "Helvetica Neue", "DejaVu Sans"):
        if name in have:
            return name
    return "TkDefaultFont"


def entropy(a):
    a = np.asarray(a)
    b = a.view(np.uint8) if a.dtype != np.uint8 else a
    p = np.bincount(b.ravel(), minlength=256) / b.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def load_image(path):
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I;16L"):
        return np.array(im, dtype=np.uint16)
    if im.mode == "I":
        return np.clip(np.array(im), 0, 65535).astype(np.uint16)
    if im.mode in ("RGB", "L"):
        return np.array(im)
    if im.mode in ("LA", "1"):
        return np.array(im.convert("L"))
    return np.array(im.convert("RGB"))


def to_display(a):
    """Array -> 8-bit PIL image for the screen."""
    a = np.asarray(a)
    if a.dtype == np.uint16:
        hi = max(1, int(a.max()))
        a = (a.astype(np.float32) * (255.0 / hi)).astype(np.uint8)
    return Image.fromarray(a, "L" if a.ndim == 2 else "RGB")


def describe(a):
    kind = "grey" if a.ndim == 2 else "colour"
    bits = 16 if a.dtype == np.uint16 else 8
    return f"{a.shape[1]} × {a.shape[0]} px, {kind}, {bits}-bit"


def fingerprint(key):
    h = hashlib.sha256(key).hexdigest().upper()
    return " ".join(h[i:i + 4] for i in range(0, 16, 4))


# ---------------------------------------------------------------- widgets
class ScrollColumn(tk.Frame):
    """A column that scrolls with the mouse wheel when its content is taller than the window."""

    def __init__(self, master, width):
        super().__init__(master, bg=PAPER)
        self.canvas = tk.Canvas(self, bg=PAPER, highlightthickness=0, bd=0, width=width)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview, style="Thin.Vertical.TScrollbar")
        self.inner = tk.Frame(self.canvas, bg=PAPER)
        self.window = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner.bind("<Configure>", self._update)
        self.canvas.bind("<Configure>", self._update)
        self.bind_all("<MouseWheel>", self._wheel, add="+")
        self.bind_all("<Button-4>", lambda e: self._scroll(-1), add="+")
        self.bind_all("<Button-5>", lambda e: self._scroll(1), add="+")

    def _update(self, _=None):
        self.canvas.itemconfigure(self.window, width=self.canvas.winfo_width())
        self.canvas.configure(scrollregion=(0, 0, self.inner.winfo_reqwidth(), self.inner.winfo_reqheight()))
        need = self.inner.winfo_reqheight() > self.canvas.winfo_height() + 1
        if need and not self.bar.winfo_ismapped():
            self.bar.pack(side="right", fill="y")
        elif not need and self.bar.winfo_ismapped():
            self.bar.pack_forget()
            self.canvas.yview_moveto(0)

    def _over(self, widget):
        while widget is not None:
            if widget is self:
                return True
            widget = getattr(widget, "master", None)
        return False

    def _scroll(self, steps):
        if self.bar.winfo_ismapped():
            self.canvas.yview_scroll(steps, "units")

    def _wheel(self, e):
        if self._over(self.winfo_containing(e.x_root, e.y_root)):
            self._scroll(-1 if e.delta > 0 else 1)


class FlatButton(tk.Button):
    """A flat button. kind = "primary" (filled) or "secondary" (outlined)."""

    def __init__(self, master, text, command, kind="secondary", **kw):
        self.kind = kind
        if kind == "primary":
            colours = dict(bg=GREEN, fg="#FFFFFF", activebackground=GREEN_DARK, activeforeground="#FFFFFF",
                           highlightthickness=2, highlightbackground=PAPER, highlightcolor=INK)
        elif kind == "link":
            colours = dict(bg=PAPER, fg=GREEN, activebackground=PAPER, activeforeground=GREEN_DARK,
                           highlightthickness=1, highlightbackground=PAPER, highlightcolor=INK)
        else:
            colours = dict(bg=FIELD, fg=INK, activebackground="#EDF1EE", activeforeground=INK,
                           highlightthickness=1, highlightbackground=RULE, highlightcolor=INK)
        super().__init__(master, text=text, command=command, relief="flat", bd=0, cursor="hand2",
                         disabledforeground=DISABLED, anchor="w" if kind == "link" else "center",
                         padx=PX(12) if kind != "link" else 0, pady=PX(6) if kind != "link" else PX(2), **colours, **kw)
        self._bg = colours["bg"]
        self.bind("<Enter>", lambda e: self["state"] != "disabled" and self.config(bg=colours["activebackground"]))
        self.bind("<Leave>", lambda e: self.config(bg=self._bg))
        self.bind("<Return>", lambda e: self.invoke())

    def enable(self, on=True):
        self.config(state="normal" if on else "disabled",
                    cursor="hand2" if on else "arrow")
        if self.kind == "primary":
            self.config(bg=GREEN if on else "#B7C6BF")
            self._bg = GREEN if on else "#B7C6BF"


class Stage(tk.Frame):
    """A titled area that shows one image, scaled to fit, with a caption under it."""

    def __init__(self, master, title, empty, fonts):
        super().__init__(master, bg=PAPER)
        self.title = tk.Label(self, text=title, bg=PAPER, fg=INK, font=fonts["h2"], anchor="w")
        self.title.pack(fill="x")
        self.canvas = tk.Canvas(self, bg=STAGE, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, pady=(PX(8), PX(8)))
        self.caption = tk.Label(self, text="", bg=PAPER, fg=QUIET, font=fonts["small"], anchor="w", justify="left")
        self.caption.pack(fill="x")
        self.empty, self.fonts, self.pil, self.photo, self.crisp = empty, fonts, None, None, False
        self.canvas.bind("<Configure>", lambda e: self.draw())

    def show(self, array=None, title=None, caption="", crisp=False):
        if title:
            self.title.config(text=title)
        self.pil = to_display(array) if array is not None else None
        self.crisp = crisp
        self.caption.config(text=caption)
        self.draw()

    def draw(self):
        c = self.canvas
        c.delete("all")
        w, h = max(c.winfo_width(), 2), max(c.winfo_height(), 2)
        if self.pil is None:
            c.create_text(w / 2, h / 2, text=self.empty, fill=QUIET, font=self.fonts["body"],
                          width=max(PX(200), w - PX(80)), justify="center")
            return
        iw, ih = self.pil.size
        s = min((w - PX(24)) / iw, (h - PX(24)) / ih)
        size = (max(1, int(iw * s)), max(1, int(ih * s)))
        resample = Image.NEAREST if (self.crisp and s >= 1) else Image.LANCZOS
        self.photo = ImageTk.PhotoImage(self.pil.resize(size, resample))
        c.create_image(w / 2, h / 2, image=self.photo)


class Readout(tk.Frame):
    """One measurement: a small label and its value, with an optional note."""

    def __init__(self, master, label, fonts):
        super().__init__(master, bg=PAPER)
        self.label = tk.Label(self, text=label, bg=PAPER, fg=QUIET, font=fonts["small"], anchor="w", justify="left")
        self.label.pack(fill="x")
        self.fonts = fonts
        self.value = tk.Label(self, text="Not run yet", bg=PAPER, fg=DISABLED, font=fonts["body"], anchor="w")
        self.value.pack(fill="x", pady=(PX(2), 0))
        self.note = tk.Label(self, text="", bg=PAPER, fg=QUIET, font=fonts["small"], anchor="w", justify="left",
                             wraplength=PX(150))
        self.bind("<Configure>", lambda e: (self.note.config(wraplength=max(PX(60), e.width - 2)),
                                            self.label.config(wraplength=max(PX(60), e.width - 2))))
        self.note.pack(fill="x")

    def set(self, value, note="", tone="ink"):
        self.value.config(text=value, fg={"ink": INK, "good": GREEN, "bad": RED, "quiet": DISABLED}[tone],
                          font=self.fonts["body"] if tone == "quiet" else self.fonts["value"])
        self.note.config(text=note)


# ---------------------------------------------------------------- app
class App:
    def __init__(self, root):
        self.root = root
        family = pick_font(root)
        self.f = {
            "title": (family, 17, "bold"),
            "h2": (family, 12, "bold"),
            "h3": (family, 10, "bold"),
            "body": (family, 10),
            "small": (family, 9),
            "value": (family, 15, "bold"),
        }
        root.title("NCI image encryption")
        root.configure(bg=PAPER)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(PX(1360), int(sw * 0.92)), min(PX(840), int(sh * 0.86))
        root.minsize(min(PX(1000), w), min(PX(600), h))
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TRadiobutton", background=PAPER, foreground=INK, font=self.f["body"],
                        indicatorcolor=FIELD, focuscolor=PAPER)
        style.map("TRadiobutton", indicatorcolor=[("selected", GREEN)], background=[("active", PAPER)])
        style.configure("TCheckbutton", background=PAPER, foreground=INK, font=self.f["body"],
                        indicatorcolor=FIELD, focuscolor=PAPER)
        style.map("TCheckbutton", indicatorcolor=[("selected", GREEN), ("disabled", STAGE)],
                  background=[("active", PAPER)], foreground=[("disabled", DISABLED)])
        style.configure("Work.Horizontal.TProgressbar", troughcolor=STAGE, background=GREEN,
                        bordercolor=STAGE, lightcolor=GREEN, darkcolor=GREEN, thickness=PX(6))
        style.layout("Thin.Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
            ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        style.configure("Thin.Vertical.TScrollbar", troughcolor=PAPER, background=RULE, bordercolor=PAPER,
                        lightcolor=RULE, darkcolor=RULE, gripcount=0, width=PX(8))
        style.map("Thin.Vertical.TScrollbar", background=[("active", QUIET)])

        self.img = self.img_name = self.key = self.blob = self.blob_name = self.decrypted = None
        self.model = tk.StringVar(value="light")
        self.use_gpu = tk.BooleanVar(value=False)
        self.gpu_ops, self.gpu_name = None, None
        self.jobs, self.busy = queue.Queue(), False

        self.build()
        self.new_key(announce=False)
        self.refresh()
        root.after(80, self.poll)
        threading.Thread(target=self.find_gpu, daemon=True).start()

    # ------------------------------------------------------------ layout
    def build(self):
        f, root = self.f, self.root
        pad = PX(28)
        head = tk.Frame(root, bg=PAPER)
        head.pack(fill="x", padx=pad, pady=(PX(18), 0))
        titles = tk.Frame(head, bg=PAPER)
        titles.pack(side="left")
        tk.Label(titles, text="NCI image encryption", bg=PAPER, fg=INK, font=f["title"], anchor="w").pack(fill="x")
        tk.Label(titles, text="Integer chaos and an int8 LSTNet, with a key made from each image",
                 bg=PAPER, fg=QUIET, font=f["small"], anchor="w").pack(fill="x", pady=(PX(2), 0))
        keys = tk.Frame(head, bg=PAPER)
        keys.pack(side="right")
        self.key_label = tk.Label(keys, text="", bg=PAPER, fg=INK, font=f["body"], anchor="e")
        self.key_label.pack(side="left", padx=(0, PX(14)))
        self.b_newkey = FlatButton(keys, "New key", self.new_key); self.b_newkey.pack(side="left")
        self.b_openkey = FlatButton(keys, "Open key…", self.open_key); self.b_openkey.pack(side="left", padx=PX(6))
        self.b_savekey = FlatButton(keys, "Save key…", self.save_key); self.b_savekey.pack(side="left")
        tk.Frame(root, bg=RULE, height=1).pack(fill="x", padx=pad, pady=(PX(14), 0))

        status = tk.Frame(root, bg=PAPER)
        status.pack(side="bottom", fill="x", padx=pad, pady=(0, PX(12)))
        tk.Frame(root, bg=RULE, height=1).pack(side="bottom", fill="x", padx=pad, pady=(0, PX(8)))
        self.status = tk.Label(status, text="Ready", bg=PAPER, fg=QUIET, font=f["small"], anchor="w")
        self.status.pack(side="left")
        self.bar = ttk.Progressbar(status, mode="indeterminate", length=PX(180), style="Work.Horizontal.TProgressbar")

        body = tk.Frame(root, bg=PAPER)
        body.pack(fill="both", expand=True, padx=pad, pady=(PX(16), PX(10)))

        column = ScrollColumn(body, width=PX(292))
        column.pack(side="left", fill="y")
        side = column.inner
        tk.Frame(body, bg=RULE, width=1).pack(side="left", fill="y", padx=(PX(12), pad))

        def section(title, first=False):
            tk.Label(side, text=title, bg=PAPER, fg=INK, font=f["h3"], anchor="w").pack(
                fill="x", pady=(0 if first else PX(16), PX(6)))

        def gap(widget, last=False):
            widget.pack(fill="x", pady=(0, 0 if last else PX(6)))

        section("Image", first=True)
        self.b_open = FlatButton(side, "Open image…", self.open_image); gap(self.b_open)
        self.b_sample = FlatButton(side, "Use the sample photo", self.use_sample, kind="link")
        self.b_sample.pack(anchor="w")

        section("Encrypt")
        ttk.Radiobutton(side, text="Light model: 1,993 weights, fast", value="light", variable=self.model).pack(anchor="w")
        ttk.Radiobutton(side, text="Full model: 44,745 weights", value="full", variable=self.model).pack(anchor="w", pady=(PX(2), PX(6)))
        self.gpu_box = ttk.Checkbutton(side, text="Use the GPU", variable=self.use_gpu, state="disabled")
        self.gpu_box.pack(anchor="w")
        self.gpu_note = tk.Label(side, text="Looking for a GPU…", bg=PAPER, fg=QUIET, font=f["small"], anchor="w",
                                 justify="left", wraplength=PX(280))
        self.gpu_note.pack(fill="x", pady=(0, PX(8)))
        self.b_encrypt = FlatButton(side, "Encrypt image", self.encrypt, kind="primary"); gap(self.b_encrypt)
        self.b_saveblob = FlatButton(side, "Save encrypted file…", self.save_blob); gap(self.b_saveblob, last=True)

        section("Decrypt")
        self.b_openblob = FlatButton(side, "Open encrypted file…", self.open_blob); gap(self.b_openblob)
        self.b_decrypt = FlatButton(side, "Decrypt with this key", self.decrypt, kind="primary"); gap(self.b_decrypt)
        self.b_savedec = FlatButton(side, "Save decrypted image…", self.save_decrypted); gap(self.b_savedec, last=True)

        section("Security checks")
        self.b_checks = FlatButton(side, "Run the checks", self.run_checks); gap(self.b_checks)
        tk.Label(side, text="Changes one bit, flips a bit of the file, and tries a wrong key.",
                 bg=PAPER, fg=QUIET, font=f["small"], anchor="w", justify="left", wraplength=PX(280)).pack(fill="x")

        main = tk.Frame(body, bg=PAPER)
        main.pack(side="left", fill="both", expand=True)
        stages = tk.Frame(main, bg=PAPER)
        stages.pack(fill="both", expand=True)
        stages.columnconfigure(0, weight=1, uniform="s")
        stages.columnconfigure(1, weight=1, uniform="s")
        stages.rowconfigure(0, weight=1)
        self.left = Stage(stages, "Original", "Open an image, or use the sample photo, to start.", f)
        self.left.grid(row=0, column=0, sticky="nsew", padx=(0, PX(14)))
        self.right = Stage(stages, "Encrypted", "The encrypted image appears here after you encrypt.", f)
        self.right.grid(row=0, column=1, sticky="nsew", padx=(PX(14), 0))

        tk.Frame(main, bg=RULE, height=1).pack(fill="x", pady=(PX(14), PX(12)))
        grid = tk.Frame(main, bg=PAPER)
        grid.pack(fill="x")
        names = [("time", "Time"), ("entropy", "Entropy, ideal 8"), ("same", "Decrypted image"),
                 ("npcr", "One bit changed"), ("tamper", "Tampered file"), ("wrong", "Wrong key")]
        self.out = {}
        for i, (k, label) in enumerate(names):
            grid.columnconfigure(i, weight=1, uniform="r")
            self.out[k] = Readout(grid, label, f)
            self.out[k].grid(row=0, column=i, sticky="nw", padx=(0, PX(14)))

    # ------------------------------------------------------------ state
    def refresh(self):
        idle = not self.busy
        for b in (self.b_newkey, self.b_openkey, self.b_savekey, self.b_open, self.b_openblob):
            b.enable(idle)
        self.b_sample.enable(idle and os.path.exists(SAMPLE))
        self.b_encrypt.enable(idle and self.img is not None and self.key is not None)
        self.b_saveblob.enable(idle and self.blob is not None)
        self.b_decrypt.enable(idle and self.blob is not None and self.key is not None)
        self.b_savedec.enable(idle and self.decrypted is not None)
        self.b_checks.enable(idle and self.img is not None and self.key is not None)
        if self.gpu_ops is not None:
            self.gpu_box.config(state="normal" if idle else "disabled")
        self.key_label.config(text=f"Key fingerprint  {fingerprint(self.key)}" if self.key else "No key yet")

    def say(self, text):
        self.status.config(text=text)

    def clear_readouts(self, keep=()):
        for k, r in self.out.items():
            if k not in keep:
                r.set("Not run yet", tone="quiet")

    # ------------------------------------------------------------ background work
    def work(self, label, fn, done):
        """Run fn() in a thread; call done(result) on the window thread."""
        self.busy = True
        self.refresh()
        self.say(label)
        self.bar.pack(side="right")
        self.bar.start(12)

        def run():
            try:
                self.jobs.put((done, fn(), None))
            except Exception as e:  # noqa: BLE001 - shown to the user
                self.jobs.put((done, None, e))
        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        try:
            done, result, error = self.jobs.get_nowait()
        except queue.Empty:
            self.root.after(80, self.poll)
            return
        self.busy = False
        self.bar.stop()
        self.bar.pack_forget()
        if error is not None:
            self.say("Something went wrong")
            messagebox.showerror("NCI image encryption", f"{type(error).__name__}: {error}")
        else:
            done(result)
        self.refresh()
        self.root.after(80, self.poll)

    # ------------------------------------------------------------ GPU
    def find_gpu(self):
        """Runs once in the background: PyTorch takes a few seconds to load."""
        try:
            import torch
            if not torch.cuda.is_available():
                msg = ("PyTorch is installed without GPU support. Run “Enable GPU.bat” to add it."
                       if "+cpu" in torch.__version__ else "No NVIDIA GPU found. The CPU is used.")
                self.root.after(0, lambda: self.gpu_ready(None, msg))
                return
            from nci.lstnet import TorchOps
            from nci import keystream
            ops = TorchOps("cuda")
            keystream.keystream(b"\0" * 32, 6 * 4096, "light", lanes=4096, ops=ops)   # wakes the GPU up
            name = torch.cuda.get_device_name(0)
            self.root.after(0, lambda: self.gpu_ready(ops, name))
        except ImportError:
            self.root.after(0, lambda: self.gpu_ready(None, "GPU support is not installed. Run “Enable GPU.bat” once to add it."))
        except Exception as e:  # noqa: BLE001
            msg = f"The GPU could not be used ({type(e).__name__}). The CPU is used."
            self.root.after(0, lambda: self.gpu_ready(None, msg))

    def gpu_ready(self, ops, text):
        self.gpu_ops = ops
        if ops is None:
            self.gpu_note.config(text=text)
            return
        self.gpu_name = text
        self.gpu_box.config(state="normal", text=f"Use the GPU ({text})")
        self.use_gpu.set(True)
        self.gpu_note.config(text="The keystream is computed on the graphics card.")

    def engine(self):
        """(ops, lanes, label) for the next job. On the GPU, 16,384 lanes keep it busy;
        the file header records the lane count, so any computer can decrypt."""
        if self.use_gpu.get() and self.gpu_ops is not None:
            return self.gpu_ops, 16384, "GPU"
        return None, container.LANES, "CPU"

    # ------------------------------------------------------------ key
    def new_key(self, announce=True):
        self.key = container.new_key()
        self.refresh()
        if announce:
            self.say("New key made. Save it if you want to decrypt later.")

    def open_key(self):
        path = filedialog.askopenfilename(title="Open key", filetypes=[("Key file", "*.key"), ("All files", "*.*")])
        if not path:
            return
        data = open(path, "rb").read()
        if len(data) != 32:
            messagebox.showerror("Open key", "This is not an NCI key. A key file holds exactly 32 bytes.")
            return
        self.key = data
        self.refresh()
        self.say(f"Key opened: {os.path.basename(path)}")

    def save_key(self):
        path = filedialog.asksaveasfilename(title="Save key", defaultextension=".key", initialfile="my.key",
                                            filetypes=[("Key file", "*.key")])
        if path:
            with open(path, "wb") as fh:
                fh.write(self.key)
            self.say(f"Key saved: {os.path.basename(path)}. Keep it secret.")

    # ------------------------------------------------------------ image
    def set_image(self, array, name):
        self.img, self.img_name, self.blob, self.decrypted = array, name, None, None
        self.left.show(array, "Original", f"{name}\n{describe(array)}")
        self.right.show(None, "Encrypted")
        self.clear_readouts()
        self.refresh()
        self.say(f"Image opened: {name}")

    def open_image(self):
        path = filedialog.askopenfilename(title="Open image", filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.set_image(load_image(path), os.path.basename(path))
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Open image", f"This file could not be opened as an image.\n\n{e}")

    def use_sample(self):
        self.set_image(load_image(SAMPLE), "Sample photo (NASA, public domain)")

    # ------------------------------------------------------------ encrypt / decrypt
    def encrypt(self):
        img, key, model = self.img, self.key, self.model.get()
        ops, lanes, where = self.engine()

        def fn():
            t = time.perf_counter()
            blob = container.encrypt(img, key, model, ops=ops, lanes=lanes)
            return blob, time.perf_counter() - t

        def done(res):
            self.blob, secs = res
            self.blob_name = None
            self.decrypted = None
            view = container.cipher_view(self.blob)
            self.right.show(view, "Encrypted", f"{len(self.blob):,} bytes, {model} model", crisp=True)
            self.out["time"].set(f"{secs:.2f} s", f"{model} model, {where}")
            self.out["entropy"].set(f"{entropy(view):.4f}", f"plain {entropy(img):.2f}")
            self.say("Encrypted. Save the file, decrypt it, or run the checks.")
        self.work(f"Encrypting with the {model} model on the {where}…", fn, done)

    def save_blob(self):
        base = os.path.splitext(self.img_name or "image")[0].split("(")[0].strip().replace(" ", "_") or "image"
        path = filedialog.asksaveasfilename(title="Save encrypted file", defaultextension=".nci",
                                            initialfile=f"{base}.nci", filetypes=[("NCI encrypted file", "*.nci")])
        if path:
            with open(path, "wb") as fh:
                fh.write(self.blob)
            self.say(f"Encrypted file saved: {os.path.basename(path)}")

    def open_blob(self):
        path = filedialog.askopenfilename(title="Open encrypted file",
                                          filetypes=[("NCI encrypted file", "*.nci"), ("All files", "*.*")])
        if not path:
            return
        blob = open(path, "rb").read()
        if blob[:4] != container.MAGIC:
            messagebox.showerror("Open encrypted file", "This is not an NCI file made by this program.")
            return
        self.blob, self.blob_name, self.decrypted = blob, os.path.basename(path), None
        try:
            view = container.cipher_view(blob)
            self.right.show(view, "Encrypted", f"{self.blob_name}, {len(blob):,} bytes", crisp=True)
        except Exception:  # noqa: BLE001 - a damaged header still lets the user try to decrypt
            self.right.show(None, "Encrypted", self.blob_name)
        self.refresh()
        self.say(f"Encrypted file opened: {self.blob_name}. Decrypt it with the matching key.")

    def decrypt(self):
        blob, key, original = self.blob, self.key, self.img
        ops, _, where = self.engine()

        def fn():
            t = time.perf_counter()
            try:
                out = container.decrypt(blob, key, ops=ops)
            except container.AuthenticationError:
                return None, time.perf_counter() - t
            return out, time.perf_counter() - t

        def done(res):
            out, secs = res
            if out is None:
                self.out["same"].set("Rejected", "wrong key, or the file was changed", "bad")
                self.say("Decryption refused: this key does not match the file, or the file was changed.")
                return
            self.decrypted = out
            self.right.show(out, "Decrypted", f"{describe(out)}, in {secs:.2f} s on the {where}")
            if original is not None and original.shape == out.shape and original.dtype == out.dtype:
                same = bool((original == out).all())
                self.out["same"].set("Identical" if same else "Different", "to the original" if same
                                     else "not the same as the open image", "good" if same else "bad")
            else:
                self.out["same"].set("Tag verified", "no original open to compare", "good")
            self.say("Decrypted and checked.")
        self.work(f"Decrypting on the {where}…", fn, done)

    def save_decrypted(self):
        path = filedialog.asksaveasfilename(title="Save decrypted image", defaultextension=".png",
                                            initialfile="decrypted.png", filetypes=[("PNG image", "*.png")])
        if not path:
            return
        a = self.decrypted
        im = Image.fromarray(a, "I;16") if a.dtype == np.uint16 and a.ndim == 2 else Image.fromarray(a)
        im.save(path)
        self.say(f"Decrypted image saved: {os.path.basename(path)}")

    # ------------------------------------------------------------ checks
    def run_checks(self):
        img, key, model = self.img, self.key, self.model.get()
        ops, lanes, where = self.engine()

        def fn():
            t = time.perf_counter()
            blob = container.encrypt(img, key, model, ops=ops, lanes=lanes)
            secs = time.perf_counter() - t
            out = container.decrypt(blob, key, ops=ops)
            same = out.shape == img.shape and bool((out == img).all())
            changed = img.copy()
            changed.flat[changed.size // 2] ^= 1
            v1 = container.cipher_view(blob)
            v2 = container.cipher_view(container.encrypt(changed, key, model, ops=ops, lanes=lanes))
            npcr = 100.0 * float((v1 != v2).mean())
            bad = bytearray(blob); bad[-1] ^= 1
            try:
                container.decrypt(bytes(bad), key, ops=ops); tamper = False
            except container.AuthenticationError:
                tamper = True
            try:
                container.decrypt(blob, container.new_key(), ops=ops); wrong = False
            except container.AuthenticationError:
                wrong = True
            return blob, secs, same, npcr, tamper, wrong

        def done(res):
            blob, secs, same, npcr, tamper, wrong = res
            self.blob, self.blob_name, self.decrypted = blob, None, None
            view = container.cipher_view(blob)
            self.right.show(view, "Encrypted", f"{len(blob):,} bytes, {model} model", crisp=True)
            self.out["time"].set(f"{secs:.2f} s", f"{model} model, {where}")
            self.out["entropy"].set(f"{entropy(view):.4f}", f"plain {entropy(img):.2f}")
            self.out["same"].set("Identical" if same else "Different", "to the original",
                                 "good" if same else "bad")
            self.out["npcr"].set(f"{npcr:.2f} %", "ideal 99.61 %", "good" if npcr > 99 else "bad")
            self.out["tamper"].set("Rejected" if tamper else "Accepted", "change caught" if tamper
                                   else "change not detected", "good" if tamper else "bad")
            self.out["wrong"].set("Rejected" if wrong else "Accepted", "cannot decrypt" if wrong
                                  else "a different key decrypted it", "good" if wrong else "bad")
            ok = same and npcr > 99 and tamper and wrong
            self.say("All checks passed." if ok else "Some checks failed: see the results.")
        self.work("Running the checks: encrypting twice, then trying a tampered file and a wrong key…", fn, done)


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on high-DPI screens
        except Exception:  # noqa: BLE001
            pass
    root = tk.Tk()
    _SCALE[0] = max(1.0, root.winfo_fpixels("1i") / 96.0)
    try:
        App(root)
    except Exception:  # noqa: BLE001
        messagebox.showerror("NCI image encryption", traceback.format_exc())
        raise
    root.mainloop()


if __name__ == "__main__":
    main()
