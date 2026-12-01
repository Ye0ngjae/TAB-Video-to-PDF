import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import main

if getattr(sys, "frozen", False):
    # 빌드된 앱: 같이 넣은 deno(yt-dlp의 유튜브 JS 처리용)를 PATH에 추가.
    # 앱 폴더는 쓰기 불가일 수 있어 작업 폴더는 문서 폴더 아래로
    os.environ["PATH"] = sys._MEIPASS + os.pathsep + os.environ.get("PATH", "")
    WORK = Path.home() / "Documents" / "TAB Video to PDF"
    if sys.stdout is None:  # Windows 창 모드 앱은 콘솔이 없어 stdout/stderr가 None
        sys.stdout = sys.stderr = open(os.devnull, "w")
else:
    WORK = Path(__file__).resolve().parent.parent
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)  # main.py는 downloads/, scores/ 상대경로를 씀


def open_path(p):
    # 파일/폴더를 OS 기본 앱으로 열기
    if sys.platform == "win32":
        os.startfile(p)
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(p)])


class GuiProgress:
    # main.Progress와 같은 인터페이스(stage/close). 값은 큐로 넘겨 메인 스레드에서 그림
    def __init__(self, q):
        self.q, self.done = q, 0.0

    def stage(self, name):
        names = list(main.Progress.STAGES)
        base = sum(main.Progress.STAGES[n] for n in names[:names.index(name)])

        def tick(frac):
            self.done = max(self.done, base + main.Progress.STAGES[name] * min(max(frac, 0.0), 1.0))
            self.q.put(("progress", name, self.done))
        tick(0)
        return tick

    def close(self):
        self.q.put(("progress", "Done", 100))


class QueueWriter:
    # tqdm.write(→ sys.stdout) 출력을 로그창으로
    def __init__(self, q):
        self.q = q

    def write(self, s):
        if s.strip():
            self.q.put(("log", s.rstrip()))

    def flush(self):
        pass


def run(q, url, no_audio, parts, part, title, sections, layout):
    t0 = time.time()
    progress = GuiProgress(q)
    out = main.prepare(url, audio=not no_audio, progress=progress)
    main.build_pdf(out, parts, part, title, sections or None, layout, progress=progress)
    progress.close()
    # 이번에 만든 PDF들 (build_pdf가 경로를 돌려주지 않아 수정 시각으로 찾음)
    return out, sorted(p for p in out.glob("*.pdf") if p.stat().st_mtime >= t0)


class App:
    def __init__(self, root):
        self.root, self.q, self.out, self.pdfs = root, queue.Queue(), None, []
        root.title("TAB Video to PDF")
        f = ttk.Frame(root, padding=12)
        f.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        f.columnconfigure(1, weight=1)

        self.url = tk.StringVar()
        self.title = tk.StringVar()
        self.rows = []  # 구간 행: (프레임, 이름, [시작분, 시작초, 끝분, 끝초])
        self.digits = (root.register(lambda v: v == "" or v.isdigit()), "%P")
        self.parts = tk.IntVar(value=1)
        self.part = tk.IntVar(value=1)
        self.no_audio = tk.BooleanVar()
        self.layout = tk.StringVar(value="separate")

        r = 0
        ttk.Label(f, text="YouTube URL / video file").grid(row=r, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.url).grid(row=r, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Browse…", command=self.browse).grid(row=r, column=2)
        r += 1
        ttk.Label(f, text="PDF title").grid(row=r, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.title).grid(row=r, column=1, columnspan=2, sticky="ew", padx=6)
        r += 1
        ttk.Label(f, text="Sections").grid(row=r, column=0, sticky="nw", pady=2)
        sec = ttk.Frame(f)
        sec.grid(row=r, column=1, columnspan=2, sticky="ew", padx=6)
        self.sec_rows = ttk.Frame(sec)
        self.sec_rows.pack(fill="x")
        add = ttk.Frame(sec)
        add.pack(fill="x")
        ttk.Button(add, text="+ Add section", command=self.add_row).pack(side="left")
        ttk.Label(add, text="  No sections = whole video · empty end = until the end", foreground="gray").pack(side="left")
        r += 1
        opts = ttk.Frame(f)
        opts.grid(row=r, column=0, columnspan=3, sticky="w", pady=6)
        ttk.Label(opts, text="TABs per system").pack(side="left")
        ttk.Spinbox(opts, from_=1, to=6, width=3, textvariable=self.parts).pack(side="left", padx=(4, 12))
        ttk.Label(opts, text="Use TAB #").pack(side="left")
        ttk.Spinbox(opts, from_=1, to=6, width=3, textvariable=self.part).pack(side="left", padx=(4, 12))
        ttk.Label(opts, text="Layout").pack(side="left")
        ttk.Combobox(opts, textvariable=self.layout, values=["separate", "score"], width=9,
                     state="readonly").pack(side="left", padx=(4, 12))
        ttk.Checkbutton(opts, text="No audio", variable=self.no_audio).pack(side="left")
        r += 1
        btns = ttk.Frame(f)
        btns.grid(row=r, column=0, columnspan=3, sticky="ew")
        self.run_btn = ttk.Button(btns, text="Create score", command=self.start)
        self.run_btn.pack(side="left")
        self.pdf_btn = ttk.Button(btns, text="Open PDF", command=self.open_pdfs, state="disabled")
        self.pdf_btn.pack(side="left", padx=6)
        self.open_btn = ttk.Button(btns, text="Open folder", command=self.open_out, state="disabled")
        self.open_btn.pack(side="left")
        r += 1
        self.stage = ttk.Label(f, text="Ready")
        self.stage.grid(row=r, column=0, columnspan=3, sticky="w", pady=(10, 0))
        r += 1
        self.bar = ttk.Progressbar(f, maximum=100)
        self.bar.grid(row=r, column=0, columnspan=3, sticky="ew")
        r += 1
        self.log = tk.Text(f, height=12, state="disabled")
        self.log.grid(row=r, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
        f.rowconfigure(r, weight=1)
        root.after(100, self.poll)

    def add_row(self):
        row = ttk.Frame(self.sec_rows)
        row.pack(fill="x", pady=1)
        name = tk.StringVar(value=list(main.PART_NAMES.values())[len(self.rows) % len(main.PART_NAMES)])
        ttk.Combobox(row, textvariable=name, values=list(main.PART_NAMES.values()), width=16).pack(side="left")
        times = [tk.StringVar() for _ in range(4)]
        if self.rows:  # 새 구간은 앞 구간이 끝난 시각부터
            times[0].set(self.rows[-1][2][2].get())
            times[1].set(self.rows[-1][2][3].get())
        for i, (v, unit) in enumerate(zip(times, ["min", "sec", "min", "sec"])):
            if i == 2:
                ttk.Label(row, text=" ~ ").pack(side="left")
            ttk.Entry(row, textvariable=v, width=4, validate="key", validatecommand=self.digits).pack(
                side="left", padx=(6 if i % 2 == 0 else 2, 0))
            ttk.Label(row, text=unit).pack(side="left")
        item = (row, name, times)
        ttk.Button(row, text="Remove", width=7, command=lambda: (row.destroy(), self.rows.remove(item))).pack(
            side="left", padx=6)
        self.rows.append(item)

    def sections(self):
        # 구간 행 → [(이름, 시작초, 끝초)]. 끝 분·초를 둘 다 비우면 영상 끝까지
        out = []
        for _, name, (sm, ss, em, es) in self.rows:
            nm = main.PART_NAMES.get(name.get().strip().lower(), name.get().strip())
            sec = lambda m, s: int(m.get() or 0) * 60 + int(s.get() or 0)
            start = sec(sm, ss)
            end = sec(em, es) if em.get() or es.get() else float("inf")
            if not nm:
                raise ValueError("Choose or type a name for each section.")
            if end <= start:
                raise ValueError(f"{nm}: the end time must be after the start time.")
            out.append((nm, start, end))
        names = [n for n, _, _ in out]
        if len(set(names)) != len(names):
            raise ValueError("Section names must be unique (each one becomes its own PDF file).")
        return out

    def browse(self):
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mkv *.webm *.mov"), ("All files", "*")])
        if p:
            self.url.set(p)

    def write(self, s):
        self.log.configure(state="normal")
        self.log.insert("end", s + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self):
        url = self.url.get().strip()
        if not url:
            return messagebox.showwarning("Missing input", "Enter a YouTube URL or choose a video file.")
        try:
            parts, part = self.parts.get(), self.part.get()
            sections = self.sections()
        except (tk.TclError, ValueError) as e:
            return messagebox.showerror("Invalid input", str(e))
        if not 1 <= part <= parts:
            return messagebox.showerror("Invalid input", "\"Use TAB #\" must be between 1 and \"TABs per system\".")
        self.run_btn.configure(state="disabled")
        self.open_btn.configure(state="disabled")
        self.pdf_btn.configure(state="disabled")
        self.bar["value"] = 0
        args = (url, self.no_audio.get(), parts, part, self.title.get().strip(), sections, self.layout.get())
        threading.Thread(target=self.work, args=args, daemon=True).start()

    def work(self, *args):
        sys.stdout = QueueWriter(self.q)  # 전역 stdout을 가로챔. 작업은 한 번에 하나만 돌아서 문제없음
        try:
            self.q.put(("done", run(self.q, *args)))
        except Exception as e:
            self.q.put(("error", f"{type(e).__name__}: {e}"))
        finally:
            sys.stdout = sys.__stdout__

    def poll(self):
        while not self.q.empty():
            kind, *v = self.q.get()
            if kind == "progress":
                self.stage.configure(text=v[0])
                self.bar["value"] = v[1]
            elif kind == "log":
                self.write(v[0])
            elif kind == "done":
                self.out, self.pdfs = v[0]
                self.run_btn.configure(state="normal")
                self.open_btn.configure(state="normal")
                self.pdf_btn.configure(state="normal" if self.pdfs else "disabled")
                self.open_pdfs()
            elif kind == "error":
                self.write("Error: " + v[0])
                self.stage.configure(text="Failed")
                self.run_btn.configure(state="normal")
                messagebox.showerror("Failed", v[0])
        self.root.after(100, self.poll)

    def open_out(self):
        open_path(self.out.resolve())

    def open_pdfs(self):
        for p in self.pdfs:
            open_path(p.resolve())


if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("700x500")
    App(root)
    root.mainloop()
