import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yt_dlp
from tqdm import tqdm

NOOP = lambda frac: None
# 구간(파트) 이름 별칭 → 악보 제목·파일명에 쓰는 이름. GUI 드롭다운 목록으로도 씀
PART_NAMES = {"lead": "Lead Guitar", "rhythm": "Rhythm Guitar", "backing": "Backing Guitar",
              "solo": "Guitar Solo", "acoustic": "Acoustic Guitar", "bass": "Bass"}


class Progress:
    # 다운로드~PDF 전체를 한 줄 진행률로 표시. 단계별 비중(대략 걸리는 시간 비율)으로 합산
    STAGES = {"Downloading": 10, "Finding score area": 3, "Capturing pages": 25, "Reading TAB": 45,
              "Merging pages": 15, "Writing PDF": 2}

    def __init__(self):
        self.bar = tqdm(total=100, bar_format="{desc:<18} {percentage:3.0f}%|{bar}| {elapsed} elapsed, {remaining} left")
        self.base, self.done = 0.0, 0.0

    def stage(self, name):
        # 이 단계 진행 함수 반환: tick(0~1)
        names = list(self.STAGES)
        self.base = sum(self.STAGES[n] for n in names[:names.index(name)])
        self.bar.set_description_str(name)

        def tick(frac):
            now = self.base + self.STAGES[name] * min(max(frac, 0.0), 1.0)
            if now > self.done:
                self.bar.update(now - self.done)
                self.done = now
        return tick

    def close(self):
        self.bar.set_description_str("Done")
        self.bar.update(100 - self.done)
        self.bar.close()


def video_info(url):
    # 다운로드 없이 영상 ID와 제목·업로더만 조회 (이미 추출한 영상이면 다운로드를 건너뛰기 위해)
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    return info["id"], {"title": info.get("title") or "", "uploader": info.get("uploader") or info.get("channel") or ""}


def prepare(url, audio=True, progress=None):
    # URL/영상 파일 → scores/<영상ID> (부분 악보 이미지 + index.json). 이미 추출한 영상은 다운로드·추출 건너뜀
    tick = progress.stage("Downloading") if progress else NOOP
    if Path(url).is_file():
        path, vid, meta = url, Path(url).stem, {}
    else:
        (vid, meta), path = video_info(url), None
    out = Path("scores") / vid
    if not (out / "index.json").exists():
        path = path or download(url, audio=audio, tick=tick)
        tick(1)
        extract(path, out, progress=progress, title=meta.get("title", ""))
    # 예전에 제목·업로더 없이 추출한 영상이면 채움
    index = json.loads((out / "index.json").read_text())
    missing = {k: v for k, v in meta.items() if v and not index.get(k)}
    if missing:
        (out / "index.json").write_text(json.dumps({**index, **missing}, indent=1, ensure_ascii=False))
    tick(1)
    return out


def find_ffmpeg():
    # 유튜브에서 받은 영상+소리를 합칠 때 필요. FFmpeg는 같이 배포하지 않으므로 사용자가 설치해야 함.
    # Finder에서 실행한 Mac 앱은 셸 PATH(Homebrew 경로)를 못 받아서 흔한 설치 위치도 찾아봄
    extra = ["/opt/homebrew/bin", "/usr/local/bin"] if sys.platform == "darwin" else []
    exe = shutil.which("ffmpeg", path=os.pathsep.join([os.environ.get("PATH", ""), *extra]))
    if not exe:
        raise RuntimeError("FFmpeg is required to download from YouTube but was not found. Install it "
                           "(macOS: `brew install ffmpeg`, Windows: `winget install ffmpeg`) and try again, "
                           "or pass a local video file instead.")
    return exe


def download(url: str, audio: bool = True, tick=NOOP) -> str:
    # AV1은 재생기/OpenCV 호환이 나빠서 H.264(+AAC) 우선
    video = "bestvideo[vcodec^=avc1]"
    fmt = f"{video}+bestaudio[ext=m4a]/best[ext=mp4]/best" if audio else f"{video}/bestvideo"
    opts = {
        "ffmpeg_location": find_ffmpeg(),
        "format": fmt,
        "merge_output_format": "mp4",
        "outtmpl": "downloads/%(id)s.%(ext)s",
        "quiet": True,
        "noprogress": True,
    }
    files = 2 if audio else 1  # 영상 + 소리 따로 받음
    finished = set()

    def hook(d):
        if d["status"] == "finished":
            finished.add(d["filename"])
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        cur = d.get("downloaded_bytes", 0) / total if total and d["status"] == "downloading" else 0
        tick((len(finished) + cur) / files)

    opts["progress_hooks"] = [hook]
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url)
        return ydl.prepare_filename(info)

    
def line_mask(gray, bins=32):
    # 수평 오선/TAB줄만 남긴 마스크. 밝은 배경/어두운 배경 둘 다 처리.
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))
    thin = cv2.max(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k), cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k))
    m = cv2.threshold(thin, 12, 255, cv2.THRESH_BINARY)[1]
    w = gray.shape[1]
    # 짧은 조각 제거 (글자, 기울어진 기타줄). 음표/숫자 사이에 남은 줄 조각은 유지됨
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 96, 10), 1)))
    m = cv2.dilate(m, np.ones((3, 1), np.uint8))
    # 폭을 32칸으로 나눠 70% 이상의 칸에 조각이 있는 행만 줄 (띄엄띄엄 놓인 코드 다이어그램 제외)
    spread = (m[:, :w // bins * bins].reshape(m.shape[0], bins, -1).max(2) > 0).mean(1)
    m[spread < 0.7] = 0
    return m


def find_staves(gray):
    # 오선(5줄)/TAB(6줄) 보표 목록. 각 보표 = {y0, y1, x0, x1, lines}. 위에서 아래 순.
    m = line_mask(gray)
    rows = np.flatnonzero(m.any(1))
    if len(rows) == 0:
        return []
    groups = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)
    ys = np.array([g.mean() for g in groups])
    xs = [np.flatnonzero(m[g].any(0)) for g in groups]
    # 간격이 일정한(1~3배, 음표에 가려 빠진 줄 허용) 줄끼리 한 보표. 간격이 튀면 다른 보표거나 리듬 빔 같은 잡선
    max_sp = gray.shape[1] * 0.03
    runs, run = [], [0]
    for j in range(1, len(ys)):
        d = ys[j] - ys[j - 1]
        sp = ys[run[1]] - ys[run[0]] if len(run) > 1 else None
        if sp is None and d < max_sp or sp and min(abs(d - k * sp) for k in (1, 2, 3)) <= sp * 0.15:
            run.append(j)
        elif len(run) == 2 and d < max_sp:  # 첫 줄이 잡선이었던 경우
            run = [run[1], j]
        else:
            runs.append(run)
            run = [j]
    runs.append(run)
    staves = []
    for idx in runs:
        if len(idx) < 3:
            continue
        sp = ys[idx[1]] - ys[idx[0]]
        n = round((ys[idx[-1]] - ys[idx[0]]) / sp) + 1
        if n >= 4:
            staves.append({
                "y0": int(ys[idx[0]]), "y1": int(ys[idx[-1]]),
                "x0": int(min(xs[i][0] for i in idx)), "x1": int(max(xs[i][-1] for i in idx)),
                "lines": n,
            })
    return staves


def _walk(is_bg, start, step, miss=5):
    i, fails = start, 0
    while 0 <= i + step < len(is_bg) and fails < miss:
        i += step
        fails = 0 if is_bg[i] else fails + 1
    return i - step * fails


def expand_panel(img, y0, y1, x0, x1, tol=25):
    # 악보 배경색이 이어지는 데까지 상하좌우로 확장 (음표 기둥, 코드명, 다이어그램 등 포함).
    bg = np.median(img[y0:y1 + 1, x0:x1 + 1].reshape(-1, 3), axis=0)
    same = np.abs(img.astype(np.int16) - bg).max(2) < tol
    y0, y1 = _walk(same[:, x0:x1 + 1].mean(1) > 0.6, y0, -1), _walk(same[:, x0:x1 + 1].mean(1) > 0.6, y1, 1)
    col = same[y0:y1 + 1].mean(0) > 0.6
    return y0, y1, _walk(col, x0, -1), _walk(col, x1, 1)


def detect_region(path, samples=60, tick=NOOP):
    # 악보 패널 (y0, y1, x0, x1). 영상 곳곳 프레임에서 찾은 값을 합침.
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    found = []
    for k, i in enumerate(np.linspace(0, n - 1, samples + 2)[1:-1].astype(int)):
        tick(k / samples)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            continue
        st = find_staves(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        if st:
            found.append(expand_panel(f, st[0]["y0"], st[-1]["y1"], min(s["x0"] for s in st), max(s["x1"] for s in st)))
    if len(found) < samples // 4:
        raise RuntimeError("Could not find a TAB score in this video")
    # 한계: 영상 전체에서 악보 위치가 고정이라고 가정 (중간에 레이아웃이 바뀌면 프레임별 탐지 필요)
    # 일부 프레임에서 보표를 놓쳐도 영역이 줄지 않게 넓은 쪽 값 사용 (튀는 값은 10%까지 무시)
    y0, y1, x0, x1 = np.array(found).T
    return int(np.percentile(y0, 10)), int(np.percentile(y1, 90)), int(np.percentile(x0, 10)), int(np.percentile(x1, 90))


def ink(crop):
    # 배경 대비 기호(숫자/음표/마디줄)만 1로. 오선은 제거해서 스크롤 비교가 기호 위치로만 되게 함.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if m.mean() > 127:  # 밝은 배경이면 반전 → 기호가 항상 255
        m = 255 - m
    m = cv2.bitwise_and(m, cv2.bitwise_not(cv2.dilate(line_mask(gray), np.ones((3, 1), np.uint8))))
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (9, 9), 0)


def change(prev, cur):
    # 직전 샘플 대비 기호 변화량 (0~1). 기호가 거의 없는 빈 마디에서 커서만 움직여도 튀지 않게 분모에 하한
    return np.abs(prev - cur).sum() / max(prev.sum() + cur.sum(), prev.size * 0.05)


def extract(path, out_dir, interval=0.25, progress=None, title=""):
    # 악보 영역을 진행 순서대로 이미지로 저장. index.json에 이미지별 보표 위치(파트 분리용)를 기록.
    y0, y1, x0, x1 = detect_region(path, tick=progress.stage("Finding score area") if progress else NOOP)
    tqdm.write(f"Score area: x={x0}-{x1}, y={y0}-{y1}")
    tick = progress.stage("Capturing pages") if progress else NOOP
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1
    step = max(1, round(fps * interval))
    # 페이지 전환/스크롤은 직전 샘플 대비 큰 변화로 감지하고, 화면이 다시 멈춘 프레임을 저장.
    # (저장본과 비교하면 반복 리프처럼 내용이 같은 다음 페이지를 놓침)
    # 한계: 멈추지 않고 계속 흘러가는 영상은 저장 시점을 못 잡음 (누적 이동량 기준 저장이 필요)
    prev, moving, pages, i = None, True, [], 0
    while cap.grab():
        if i % step == 0:
            tick(i / n_frames)
            crop = cap.retrieve()[1][y0:y1 + 1, x0:x1 + 1]
            cur = ink(crop)
            if prev is not None:
                c = change(prev, cur)
                if c > 0.2:
                    moving = True
                elif moving and c < 0.1:
                    moving = False
                    staves = find_staves(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
                    if staves:
                        name = f"{len(pages) + 1:04d}.png"
                        cv2.imwrite(str(out / name), crop)
                        pages.append({"file": name, "time": round(i / fps, 2), "staves": staves})
            prev = cur
        i += 1
    (out / "index.json").write_text(json.dumps(
        {"video": path, "title": title, "region": [x0, y0, x1, y1], "pages": pages}, indent=1, ensure_ascii=False))
    tqdm.write(f"Saved {len(pages)} pages -> {out}")


def parse_time(t):
    # "4:15", "1:02:30", "255" → 초
    sec = 0.0
    for part in t.strip().split(":"):
        sec = sec * 60 + float(part)
    return sec


def parse_sections(spec):
    # "lead=0:00-4:15,backing=4:15-" → [(이름, 시작초, 끝초)]. 끝을 비우면 영상 끝까지
    # 이름은 PART_NAMES 별칭(lead, backing…)이면 정식 이름으로, 아니면 적은 그대로
    out = []
    for item in spec.split(","):
        name, eq, rng = item.partition("=")
        if not eq:
            raise ValueError(f'Invalid section "{item}" (e.g. lead=0:00-4:15)')
        start, _, end = rng.partition("-")
        name = PART_NAMES.get(name.strip().lower(), name.strip())
        out.append((name, parse_time(start) if start.strip() else 0.0,
                    parse_time(end) if end.strip() else float("inf")))
    return out


def build_pdf(out, parts=1, part=1, title="", sections=None, layout="separate", progress=None):
    # 추출한 부분 악보들 → TAB/코드/기호 인식 → 합쳐서 PDF.
    # sections: [(이름, 시작초, 끝초)] — 한 영상에 여러 파트가 시간 순으로 이어진 경우 구간별로 따로 악보를 만듦
    # layout: separate(구간마다 PDF 하나) / score(한 PDF에 구간들을 위아래로 맞춘 총보)
    import tab

    index = json.loads((out / "index.json").read_text())
    title = title or index.get("title") or out.name
    # 제목 아래 작게 넣을 원본 영상 출처
    source = " / ".join(v for v in (index.get("title"), index.get("uploader")) if v)
    sections = sections or [("", 0.0, float("inf"))]
    stage = progress.stage if progress else (lambda name: NOOP)
    tick = stage("Reading TAB")
    pages, staves = [], []
    for k, p in enumerate(index["pages"]):
        tick(k / len(index["pages"]))
        # 보표 인식이 빠진 페이지는 직전 페이지 위치 사용 (영상 내 레이아웃 고정 가정)
        staves = p["staves"] if any(s["lines"] >= 5 for s in p["staves"]) else staves
        pages.append(tab.parse_page(cv2.imread(str(out / p["file"])), staves))
    tick = stage("Merging pages")
    result = []
    for n, (name, t0, t1) in enumerate(sections):
        mine = [pg for pg, p in zip(pages, index["pages"]) if t0 <= p["time"] < t1]
        sub = lambda f, n=n: tick((n + f) / len(sections))
        result.append((name, tab.merge(mine, parts, part, tick=sub)))
    stage("Writing PDF")
    bpms = [w[3] for pg in pages for st in pg for w in st["words"] if w[2] == "bpm"]
    bpm = max(set(bpms), key=bpms.count) if bpms else None
    width = index["region"][2] - index["region"][0] + 1
    suffix = f"_part{part}" if parts > 1 else ""
    if layout == "score" and len(result) > 1:
        pdf = out / f"score_full{suffix}.pdf"
        tab.render_pdf(result, pdf, title, bpm, width, source)
        tqdm.write(f"Full score {' / '.join(f'{nm} {len(ms)} bars' for nm, ms in result)}, BPM {bpm} -> {pdf}")
        return
    for name, ms in result:
        safe = re.sub(r"[^\w-]", "", name)  # "Lead Guitar" → LeadGuitar (공백·:·/ 등은 파일명에서 뺌)
        pdf = out / (f"score_{safe}{suffix}.pdf" if safe else f"score{suffix}.pdf")
        tab.render_pdf([(name, ms)], pdf, f"{title} - {name}" if name else title, bpm, width, source)
        tqdm.write(f"{name + ': ' if name else ''}{len(ms)} bars, BPM {bpm} -> {pdf}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="유튜브 URL 또는 받아둔 영상 경로")
    parser.add_argument("--no-audio", action="store_true", help="소리 없이 영상만 받기")
    parser.add_argument("--parts", type=int, default=1, help="한 단에 동시에 나오는 TAB 수 (기타1+기타2면 2)")
    parser.add_argument("--part", type=int, default=1, help="--parts 중 몇 번째 TAB을 악보로 만들지 (1부터)")
    parser.add_argument("--title", default="", help="PDF 제목 (기본: 유튜브 영상 제목)")
    parser.add_argument("--sections", default="",
                        help='한 영상에 파트별 연주가 시간 순으로 이어질 때 구간 지정. 예: "lead=0:00-4:15,backing=4:15-" '
                             f'(별칭: {", ".join(f"{k}={v}" for k, v in PART_NAMES.items())}. 그 밖의 이름은 그대로 씀)')
    parser.add_argument("--layout", choices=["separate", "score"], default="separate",
                        help="separate: 구간마다 PDF 따로 / score: 한 PDF에 총보로")
    args = parser.parse_args()

    progress = Progress()
    out = prepare(args.url, audio=not args.no_audio, progress=progress)
    build_pdf(out, args.parts, args.part, args.title,
              parse_sections(args.sections) if args.sections else None, args.layout, progress=progress)
    progress.close()
