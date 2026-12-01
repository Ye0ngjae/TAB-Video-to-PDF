import logging
import re

import cv2
import numpy as np
from rapidocr import RapidOCR

from main import line_mask

_ocr = None
_cache = {}
CHORD = re.compile(r"^[A-G][#♯b♭]?(m|M|maj|min|dim|aug|sus|add|[0-9]|[#♯b♭+\-()])*(/[A-G][#♯b♭]?)?$")
BPM = re.compile(r"=\s*(\d{2,3})(?![\w.])")  # "= 186 Standard Tuning…"처럼 뒤에 글자가 붙어 읽혀도. "324ms"는 제외


def ocr():
    global _ocr
    if _ocr is None:
        _ocr = RapidOCR()
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)  # 진행률 표시를 가리는 INFO/WARNING 로그 끄기
    return _ocr


def symbols(img, faint=False):
    # 악보 기호(숫자/마디줄/글자)만 255.
    # 흰 잉크면 R·G·B 중 가장 어두운 채널도 밝아야, 검은 잉크면 가장 밝은 채널도 어두워야 잉크.
    # → 색 있는 커서/하이라이트 박스는 빠지고, 하이라이트 안에서 연보라로 물든 흰 기호(리듬 기둥)는 남음
    # faint: 얇은 사선(슬라이드/벤딩)의 흐린 가장자리까지 포함 (Otsu로 자르면 점선처럼 끊김)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark_ink = m.mean() > 127
    ch = (img.max(2) if dark_ink else img.min(2)).astype(np.int16)
    bg = float(np.median(gray))
    diff = bg - ch if dark_ink else ch - bg
    level = abs(bg - t) * (0.4 if faint else 1.0)
    return np.where(diff > level, 255, 0).astype(np.uint8)


def _rec(crop):
    g = cv2.copyMakeBorder(255 - crop, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    r = ocr()(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False, use_rec=True)
    return (r.txts[0], float(r.scores[0])) if r.txts else ("", 0.0)


def read_glyph(crop):
    # 숫자 조각 하나 인식. 같은 폰트라 같은 모양이 반복되니 캐시.
    key = cv2.resize(crop, (24, 16), interpolation=cv2.INTER_AREA).tobytes()
    if key not in _cache:
        r = _rec(crop)
        # TAB줄·기둥이 남긴 1px 돌기 때문에 신뢰도가 떨어지면 돌기를 깎고 다시 읽음
        if r[1] < 0.9:
            r = max(r, _rec(cv2.morphologyEx(crop, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))), key=lambda t: t[1])
        _cache[key] = r
    return _cache[key]


def barlines(sym, y0, y1):
    # TAB 첫 줄~마지막 줄을 세로로 꽉 채우는 얇은 선의 (시작x, 끝x) 목록
    full = (sym[y0:y1 + 1] > 0).mean(0) > 0.95
    xs = np.flatnonzero(full)
    if len(xs) == 0:
        return []
    groups = np.split(xs, np.flatnonzero(np.diff(xs) > 3) + 1)
    # TAB 위아래 바깥까지 꽉 이어지는 세로줄은 재생 커서 (마디줄은 TAB 안에만 있음)
    sp = (y1 - y0) / 5
    out_rows = np.r_[max(int(y0 - 2 * sp), 0):int(y0 - sp * 0.6), int(y1 + sp * 0.6):min(int(y1 + 2 * sp), len(sym))]
    cursor = lambda g: len(out_rows) > 0 and (sym[out_rows][:, g[0]:g[-1] + 1] > 0).any(1).mean() > 0.9
    return [(int(g[0]), int(g[-1])) for g in groups if len(g) <= 12 and not cursor(g)]


def strip_parens(piece):
    # "(13)" 같은 괄호 숫자: 양끝의 키 큰 가는 조각을 괄호로 보고 떼어냄 → (숫자 부분 열 범위, 괄호 여부)
    cols = np.flatnonzero(piece.any(0))
    comps = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    if len(comps) < 3:
        return (cols[0], cols[-1] + 1), False
    hs = [np.ptp(np.flatnonzero(piece[:, c].any(1))) for c in comps]
    inner = np.median(hs[1:-1])
    if hs[0] > inner * 1.15 and hs[-1] > inner * 1.15:
        return (comps[1][0], comps[-2][-1] + 1), True
    return (cols[0], cols[-1] + 1), False


def _isolated(noline, a, b, ly, half, sp):
    # 줄을 뺀 잉크에서, 이 조각이 줄 근처(숫자 높이)에 갇힌 덩어리인지.
    # 동일마디 표시(𝄎), 쉼표, 벤딩처럼 위아래로 길게 이어진 기호의 일부면 False
    r0, ca = max(ly - int(sp * 1.4), 0), max(a - 3, 0)
    sub = noline[r0:ly + int(sp * 1.4), ca:b + 3].astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sub)
    lo, hi = ly - half - sp * 0.2 - r0, ly + half + sp * 0.2 - r0
    for k in set(lab[ly - half - r0:ly + half + 1 - r0, a - ca:b - ca].ravel()) - {0}:
        top, h = stats[k, cv2.CC_STAT_TOP], stats[k, cv2.CC_STAT_HEIGHT]
        if top < lo or top + h > hi:
            return False
    return True


def _is_x(piece):
    # x(뮤트)는 두 사선이 교차해 네 귀퉁이 모두 잉크. 슬라이드(\ /)는 대각 두 귀퉁이만
    rows, cols = np.flatnonzero(piece.any(1)), np.flatnonzero(piece.any(0))
    if len(rows) < 4 or len(cols) < 4:
        return False
    p = piece[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = p.shape
    q = [p[:h // 3, :w // 3], p[:h // 3, -(w // 3):], p[-(h // 3):, :w // 3], p[-(h // 3):, -(w // 3):]]
    return all(c.any() for c in q)


def _slanted(piece):
    # "1"로 읽혔지만 위아래 중심이 옆으로 밀린 사선 = 슬라이드(/ \)
    rows = np.flatnonzero(piece.any(1))
    if len(rows) < 4:
        return False
    t, b = rows[: len(rows) // 3], rows[-(len(rows) // 3):]
    cx = lambda rs: np.mean([np.flatnonzero(piece[r]).mean() for r in rs])
    return abs(cx(t) - cx(b)) > max(2, len(rows) * 0.25)


def parse_staff(sym, staff, lines):
    # TAB 보표 하나 → (마디줄 x 목록, 마디줄 열 범위, 음표 [(x, 줄 1~6, 프렛)], 음표 상자 [(x0,y0,x1,y1)])
    y0, y1 = staff["y0"], staff["y1"]
    sp = (y1 - y0) / 5
    spans = barlines(sym, y0, y1)
    bars = [(a + b) // 2 for a, b in spans]
    # 보표가 이미지 안쪽에서 시작/끝나면(페이지형 악보의 단 시작/끝) 그 끝을 마디 경계로
    w = sym.shape[1]
    if staff["x0"] > 10 and (not bars or bars[0] - staff["x0"] > sp * 4):
        bars.insert(0, staff["x0"])
    if staff["x1"] < w - 10 and (not bars or staff["x1"] - bars[-1] > sp * 4):
        bars.append(staff["x1"])
    clean = sym.copy()
    for a, b in spans:  # 마디줄(굵은 줄 포함) 지우기
        clean[y0:y1 + 1, max(a - 3, 0):b + 4] = 0
    noline = (clean > 0) & ~(lines > 0)
    notes, boxes = [], []
    half = int(sp * 0.48)
    for s in range(6):
        ly = int(round(y0 + s * sp))
        win = clean[ly - half:ly + half + 1]
        # 줄(가로선) 행은 빼고, 줄 위아래로 튀어나온 잉크가 있는 열 = 숫자
        off = np.delete(win, range(half - 2, half + 3), axis=0)
        cols = np.flatnonzero(off.any(0))
        if len(cols) == 0:
            continue
        # 창 바로 위/아래 3행이 모두 잉크인 열 범위인지 (기둥·꼬리·쉼표처럼 창 밖으로 이어지는 획)
        up, dn = clean[max(ly - half - 3, 0):ly - half], clean[ly + half + 1:ly + half + 4]
        goes_up = lambda a, b: up[:, max(a - 1, 0):b + 1].any(1).all()
        goes_dn = lambda a, b: dn[:, max(a - 1, 0):b + 1].any(1).all()
        # 창 밖으로 이어지는 폭 w 이하의 가는 세로획 (리듬 기둥/꼬리, 붙임줄 곡선)
        escapes = lambda g, w: g[-1] - g[0] + 1 <= w and (goes_up(g[0], g[-1] + 1) or goes_dn(g[0], g[-1] + 1))
        # 숫자 옆을 지나는 가는 리듬 기둥/꼬리 조각은 먼저 뺌 (숫자와 한 덩어리로 묶이면 숫자를 놓침)
        strokes = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
        cols = np.concatenate([g for g in strokes if not escapes(g, max(3, sp * 0.15))] or [cols[:0]])
        found = []  # (시작x, 끝x, 프렛, 괄호)
        # 한 숫자 안의 자릿수 간격은 좁고, 다른 음표와는 멀리 떨어짐
        for g in np.split(cols, np.flatnonzero(np.diff(cols) > max(3, sp * 0.3)) + 1) if len(cols) else []:
            # 괄호로 감싼 숫자가 아니면, 양끝에 붙은 조금 더 굵은 곡선(붙임줄 등)도 뗌.
            # (여러 줄에 걸친 큰 괄호도 창 밖으로 이어지므로 괄호면 건드리지 않음)
            if not strip_parens(np.delete(win[:, g[0]:g[-1] + 1], range(half - 2, half + 3), axis=0))[1]:
                parts = np.split(g, np.flatnonzero(np.diff(g) > 1) + 1)
                while len(parts) > 1 and escapes(parts[0], sp * 0.25):
                    parts.pop(0)
                while len(parts) > 1 and escapes(parts[-1], sp * 0.25):
                    parts.pop()
                g = np.concatenate(parts)
            a, b = g[0], g[-1] + 1
            piece = win[:, a:b]
            rows = np.flatnonzero(piece.any(1))
            # 창(줄 위아래 ±0.48칸)을 위아래로 꽉 채우고 창 밖 위아래로도 이어지면 숫자가 아님.
            # 리듬 기둥, 커서, 4분쉼표(𝄽, OCR이 "4"로 읽음) 등 → 숫자로 안 읽고 기호로 남김
            # (숫자가 큰 악보는 숫자 높이가 창과 거의 같아서 창만 꽉 채운 건 숫자일 수 있음)
            (da, db), paren = strip_parens(off[:, a:b])  # TAB줄 행을 빼야 괄호와 숫자가 떨어져 보임
            drows = np.flatnonzero(piece[:, da:db].any(1))  # 괄호는 숫자보다 키가 커서 괄호를 뗀 숫자 부분으로 판정
            if (drows[0] == 0 and drows[-1] == len(piece) - 1
                    and (goes_up(a + da, a + db) or goes_dn(a + da, a + db))):
                continue
            if b - a < 2 or len(rows) < sp * 0.3:
                continue
            # 숫자는 줄 위에 가운데 정렬됨. 한쪽으로 치우친 조각(괄호 곡선, 리듬 기호)은 제외
            if abs((rows[0] + rows[-1]) / 2 - half) > sp * 0.2:
                continue
            # 숫자 높이 안에 갇힌 덩어리만 숫자 (쉼표·𝄎처럼 위아래로 길게 이어진 기호의 일부는 제외)
            if not _isolated(noline, a + da, a + db, ly, half, sp):
                continue
            txt, score = read_glyph(piece[:, da:db])
            paren = paren or "(" in txt or ")" in txt
            # 폭 좁은 "1"이 l/I/|로, TAB줄이 관통한 "0"이 θ/O로 읽히는 경우 보정
            fret = re.sub(r"^[lI|!/\\]$", "1", re.sub(r"^[θΘoO]$", "0", txt.strip()))
            fret = re.sub(r"[^0-9xX]", "", fret)
            if fret == "1" and _slanted(off[:, a:b]):
                continue
            if fret in ("x", "X") and not _is_x(piece[:, da:db]):  # 슬라이드 \ 를 x로 읽은 경우
                continue
            # 쉼표(𝄾) 등 숫자 아닌 기호는 7/9/1로 읽혀도 신뢰도가 낮음 (진짜 숫자는 0.99+). 그런 건 기호로 남김
            # X(뮤트)는 쉼표와 헷갈리지 않아 신뢰도 0.5~0.98로 읽혀도 인정
            if (score >= 0.9 and re.fullmatch(r"\d{1,2}|[xX]", fret)) or (score >= 0.5 and fret in ("x", "X")):
                fret = fret.lower()
                prev = found[-1] if found else None
                # 두 자리 프렛(10~24)은 1/2로 시작. "1" 바로 옆에 붙은 한 자리 숫자는 한 숫자로 합침
                if (prev and not paren and not prev[3] and prev[2] in ("1", "2") and len(fret) == 1
                        and fret.isdigit() and a - prev[1] < sp * 0.65 and int(prev[2] + fret) <= 24):
                    found[-1] = (prev[0], b, prev[2] + fret, False)
                else:
                    found.append((a, b, fret, paren))
        for a, b, fret, paren in found:
            notes.append(((a + b) / 2, s + 1, f"({fret})" if paren else fret))
            boxes.append((a, ly - half, b, ly + half + 1))
    return bars, spans, notes, boxes


def page_texts(img):
    # 페이지 OCR → [(x중심, y아래, y위, 글자, 상자)]
    r = ocr()(img, use_det=True, use_cls=True, use_rec=True)  # rec 전용 호출 설정이 남지 않게 명시
    if getattr(r, "boxes", None) is None:
        return []
    out = []
    for box, txt, score in zip(r.boxes, r.txts, r.scores):
        t = txt.strip()
        if score < 0.7 or not t:
            continue
        out.append((box[:, 0].mean(), box[:, 1].max(), box[:, 1].min(), t,
                    (int(box[:, 0].min()), int(box[:, 1].min()), int(box[:, 0].max()) + 1, int(box[:, 1].max()) + 1)))
    return out


def classify(t):
    # 글자 종류: chord / bpm / label(섹션명, 주법 H·P·P.M. 등) / None(마디번호, 잡음)
    c = t.replace(" ", "").replace("#", "♯")
    if re.fullmatch(r"\[\w{1,3}\]", c):
        return "section", c[1:-1]
    if CHORD.match(c):
        return "chord", c
    if BPM.search(t):
        return "bpm", BPM.search(t).group(1)
    # 음표 꼬리/기둥을 글자로 오인한 것(V, J, I, |…)은 글자가 아니라 기호 → "symbol"(지우지 않고 따라 그림)
    if re.fullmatch(r"[VvJjIilL|/\\()\[\]{}<>]+", t.replace(" ", "")):
        return "symbol", t
    # 코드 다이어그램의 개방현/뮤트 표시(o, x)도 잡음
    if re.fullmatch(r"[\d\s]+", t) or re.fullmatch(r"[oOxX×\W_]+", t) or not re.search(r"[A-Za-z]", t) or len(t) > 24:
        return None, t
    # 한 글자 소문자(b = 플랫 ♭ 등)는 기호를 읽은 것. 한 글자 주법 표시는 대문자(H, P, T…)
    if len(t.strip()) == 1 and not t.strip().isupper():
        return "symbol", t
    return "label", t


def complete_tab(sym, st):
    # 숫자가 빽빽해 TAB 맨 위/아래 줄을 놓쳐 5줄로 잡힌 경우, 한 칸 바깥에 줄이 있으면 6줄로 보정
    if st["lines"] != 5:
        return st
    sp = (st["y1"] - st["y0"]) / 4
    row = lambda y: (sym[int(y) - 2:int(y) + 3, st["x0"]:st["x1"]] > 0).any(0).mean()
    for y, key in ((st["y1"] + sp, "y1"), (st["y0"] - sp, "y0")):
        if row(y) > 0.6:
            return {**st, key: int(y), "lines": 6}
    return st


def trace_shapes(mask, y0, sp):
    # 남은 기호(리듬 기둥/빔, 쉼표, 슬라이드, 붙임줄, 벤딩 등) 윤곽선 → [(중심x, [윤곽 [(x, 줄간격 단위 y)]])]
    # 1080p 영상의 계단진 가장자리를 3배 확대 + 블러로 부드럽게 한 뒤 윤곽을 땀 (좌표는 원래 크기로 되돌림)
    up = 3
    big = cv2.resize(mask, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    big = (cv2.GaussianBlur(big, (5, 5), 0) > 110).astype(np.uint8) * 255
    contours, hier = cv2.findContours(big, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    shapes = []
    for i, c in enumerate(contours):
        if hier[0][i][3] != -1:  # 구멍은 바깥 윤곽과 같이 처리
            continue
        x, y, w, h = (v / up for v in cv2.boundingRect(c))
        if w * h < 6 or (h > sp * 6 and w < 5):  # 점 잡음, 세로 커서
            continue
        polys = [c]
        j = hier[0][i][2]
        while j != -1:
            polys.append(contours[j])
            j = hier[0][j][0]
        # 3배 크기에서 0.8px 이내만 단순화 (2px 기둥도 6px라 양변이 교차하지 않음)
        polys = [cv2.approxPolyDP(p, 0.8, True).reshape(-1, 2) / up for p in polys]
        shapes.append((x + w / 2, [[(float(px), (py - y0) / sp) for px, py in p] for p in polys if len(p) >= 3]))
    # 붙어 있는 작은 조각들(𝄎의 점·사선·점 등)은 한 기호로 묶음 → 마디줄에 걸쳐도 같은 마디로 감
    groups = []
    for cx, polys in sorted(shapes, key=lambda t: min((px for p in t[1] for px, _ in p), default=t[0])):
        xs = [px for p in polys for px, _ in p]
        ys = [py for p in polys for _, py in p]
        if not xs:
            continue
        g = groups[-1] if groups else None
        if (g and max(xs) - min(xs) <= sp * 4 and g[1] - g[0] <= sp * 4
                and min(xs) <= g[1] + sp * 0.6 and min(ys) <= g[3] + 1 and max(ys) >= g[2] - 1):
            g[:4] = [min(g[0], min(xs)), max(g[1], max(xs)), min(g[2], min(ys)), max(g[3], max(ys))]
            g[4] += polys
        else:
            groups.append([min(xs), max(xs), min(ys), max(ys), list(polys)])
    return [((g[0] + g[1]) / 2, g[4]) for g in groups]


def drop_clef(shapes, st, sp):
    # 보표 맨 앞의 원본 TAB 표시(T·A·B)·시스템 괄호·시작선은 버림 → PDF에서 줄마다 깔끔하게 다시 그림. 그 오른쪽 박자표는 유지
    zone = st["x0"] + sp * 2.2

    def is_clef(polys):
        pts = [p for poly in polys for p in poly]
        if not pts:  # 윤곽점이 없는 빈 기호도 버림
            return True
        return max(x for x, _ in pts) < zone
    return [(x, polys) for x, polys in shapes if not is_clef(polys)]


def find_markers(sym, sp):
    # 네모 테두리 안의 섹션 표시([A], [B]…) → page_texts와 같은 형식 [(x중심, y아래, y위, "[A]", 상자)]
    # OCR은 테두리 때문에 글자를 못 찾거나 다른 글자로 읽음 → 테두리를 찾아 안쪽만 읽음
    contours, _ = cv2.findContours(sym, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (sp * 0.9 < h < sp * 3 and 0.6 < w / h < 1.8):
            continue
        frame = sym[y:y + h, x:x + w] > 0
        # 테두리: 네 변이 거의 다 잉크
        if min(frame[0].mean(), frame[-1].mean(), frame[:, 0].mean(), frame[:, -1].mean()) < 0.8:
            continue
        m = max(3, int(h * 0.15))
        inner = sym[y + m:y + h - m, x + m:x + w - m]
        if inner.size == 0 or not inner.any():
            continue
        txt, score = read_glyph(inner)
        txt = txt.strip()
        dup = any(abs(o[0] - (x + w / 2)) < w and abs(o[2] - y) < h for o in out)  # 테두리 바깥/안쪽 선이 둘 다 잡힘
        if score >= 0.6 and re.fullmatch(r"[A-Za-z0-9]{1,3}", txt) and not dup:
            out.append((x + w / 2, y + h, y, f"[{txt.upper()}]", (x, y, x + w, y + h)))
    return out


def parse_page(img, staves):
    # 페이지의 TAB 보표(6줄)마다 마디줄/음표/글자/기호 (x는 페이지 픽셀, y는 TAB 첫 줄 기준 줄간격 단위)
    sym = symbols(img)
    faint = symbols(img, faint=True)
    staves = [complete_tab(sym, s) for s in staves]
    tab_sp = [(s["y1"] - s["y0"]) / 5 for s in staves if s["lines"] == 6] or [20]
    markers = find_markers(sym, float(np.median(tab_sp)))
    # 섹션 표시 상자와 겹치는 OCR 결과(테두리 때문에 잘못 읽은 글자)는 버림
    overlap = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    texts = [t for t in page_texts(img) if not any(overlap(t[4], m[4]) for m in markers)] + markers
    # 모든 보표(오선보 포함)의 세로 범위: 이 안에 걸친 글자는 코드명/섹션명이 아님 (음자리표·조표를 D로 읽는 등)
    bands = [(s["y0"], s["y1"], (s["y1"] - s["y0"]) / max(s["lines"] - 1, 1)) for s in staves]
    lines = line_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    result = []
    for i, st in enumerate(staves):
        if st["lines"] != 6:
            continue
        y0, y1 = st["y0"], st["y1"]
        sp = (y1 - y0) / 5
        bars, spans, notes, boxes = parse_staff(sym, st, lines)
        # 코드 다이어그램 줄처럼 세로선이 촘촘한 가짜 보표 제외
        if len(bars) > 2 and np.median(np.diff(bars)) < sp * 6:
            continue
        # 이 보표에 속하는 세로 범위: 위 보표 아래 ~ 아래 보표 위
        above = max([s["y1"] for s in staves[:i]], default=-1)
        below = min([s["y0"] for s in staves[i + 1:]], default=sym.shape[0])
        # 글자는 바로 아래 TAB에 속함 (맨 아래 TAB만 자기 아래 글자도 가져감)
        prev_tab = max([s["y1"] for s in staves[:i] if s["lines"] == 6], default=-1)
        last = not any(s["lines"] == 6 for s in staves[i + 1:])
        t_bot = min(y1 + sp * 4, below - sp * 2.5) if last else y0
        mine = [t for t in texts if prev_tab < (t[1] + t[2]) / 2 < t_bot]
        words = []
        def kind_of(t, box):
            # TAB 줄 근처의 한 글자(Z, %, 7 등)는 기호(𝄎, 쉼표…)를 잘못 읽은 것
            kind, val = classify(t)
            # TAB 줄 범위에 걸치는 글자(TAB 표시, 세로로 쌓인 운지 숫자를 "320X3"처럼 읽은 것 등)는
            # 코드명/섹션명이 아님 → 원래 모양대로 (운지 숫자는 줄별 인식에서 따로 처리됨)
            inside = any(box[1] < b1 - bsp * 0.3 and box[3] > b0 + bsp * 0.3 for b0, b1, bsp in bands)
            # 코드명은 TAB 줄 안에 오지 않음 (TAB 표시의 B를 코드 B로 읽는 경우)
            if kind in ("label", "chord") and (inside or len(t.strip()) <= 1 and box[1] > y0 - sp and box[3] < y1 + sp):
                return "symbol", val
            return kind, val

        for cx, yb, yt, t, box in mine:
            kind, val = kind_of(t, box)
            if kind and kind != "symbol":
                wy = (yb - y0) / sp
                # 원본에서 멀리 떨어진 글자(오선보 위 섹션명 등)는 TAB 가까이로
                # TAB 안의 글자(TAB 표시 등)는 제자리
                if wy < -0.3:
                    wy = min(max(wy, -3.0 if kind == "chord" else -4.2), -1.2)
                elif wy > 5.3:
                    wy = min(wy, 7.5)
                words.append((cx, wy, kind, val))
        # 원본에 찍힌 마디번호 (TAB 위쪽의 숫자). 총보에서 파트끼리 마디를 맞추는 데 씀
        nums = [(box[0], int(t)) for cx, yb, yt, t, box in mine if t.isdigit() and len(t) <= 3 and box[3] < y0]
        # 기호 추적용 마스크: 숫자·글자·마디줄·TAB줄을 지운 나머지
        mask = faint.copy()
        # TAB줄 픽셀은 지우되, 위아래 3px에 잉크가 있으면(줄을 가로지르는 획) 남김
        on_line = lines > 0
        crossing = np.zeros_like(on_line)
        crossing[3:-3] = (faint[:-6] > 0) & (faint[6:] > 0)
        mask[on_line & ~crossing[:, :]] = 0
        for a, b in spans:
            # 마디줄 픽셀은 지우되, 좌우로 획이 이어지는 곳(마디줄에 걸친 동일마디 표시 𝄎 등)은 남김
            xa, xb = max(a - 3, 0), b + 4
            # 마디줄 양옆 6px 안에 (TAB줄 아닌) 잉크가 붙어 있으면 그 행은 기호가 마디줄에 걸친 것
            ink = (faint[y0:y1 + 1] > 0) & ~on_line[y0:y1 + 1]
            keep = ink[:, max(xa - 6, 0):xa].any(1) | ink[:, xb:xb + 6].any(1)
            mask[y0:y1 + 1, xa:xb][~keep] = 0
        # 지울 글자 영역: 코드명/섹션명/주법/BPM + TAB 바깥의 숫자(마디번호).
        # TAB 안의 숫자로 읽힌 것은 쉼표(𝄽) 등 기호일 수 있어 남김 (진짜 프렛 숫자는 boxes로 지워짐)
        def erase(t):
            kind = kind_of(t[3], t[4])[0]
            return kind in ("chord", "label", "bpm") or (kind is None and (t[4][3] < y0 or t[4][1] > y1))
        text_boxes = [t[4] for t in texts if erase(t)]
        for xa, ya, xb, yb in boxes + text_boxes:
            mask[max(ya - 1, 0):yb + 1, max(xa - 1, 0):xb + 1] = 0
        # 위 보표(오선보)의 음표 빔이 섞이지 않게 위 보표와 2.5칸은 띄움
        top, bot = int(max(y0 - sp * 3, above + sp * 2.5)), int(min(y1 + sp * 4, below - sp * 2.5))
        region = np.zeros_like(mask)
        region[top:bot] = mask[top:bot]
        region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))  # TAB줄 지운 틈 메우기
        if above >= 0:
            # 위 보표(오선보)에서 길게 내려온 음표 기둥·빔은 2.5칸보다 더 내려옴 → 위 보표까지 이어진 덩어리는 뺌
            span = slice(int(above - sp), bot)
            n, lab, stats, _ = cv2.connectedComponentsWithStats((mask[span] > 0).astype(np.uint8))
            from_above = np.flatnonzero(stats[:, cv2.CC_STAT_TOP] <= sp * 1.5)[1:]  # 0번은 배경
            region[span][np.isin(lab, from_above)] = 0
        band = sym[max(int(y0 - 3 * sp), 0):int(y1 + sp)] > 0  # 겹침 비교용 (코드명/마디번호 포함)
        result.append({"staff": st, "sp": sp, "w": sym.shape[1], "bars": bars, "band": band,
                       "notes": [(x, s, f) for x, s, f in notes],
                       "words": words, "nums": nums, "shapes": drop_clef(trace_shapes(region, y0, sp), st, sp)})
    return result


def _xor_score(pa, ca, shift, pd=None, cd=None):
    # 겹치는 구간에서 서로 안 맞는 잉크 비율. pd/cd(1px 부풀린 것)를 주면 1px 어긋남은 일치로 봄
    w = pa.shape[1]
    a, b = pa[:, shift:], ca[:, :w - shift]
    union = (a | b).sum()
    if not union:
        return 1.0
    if pd is None:
        return (a ^ b).sum() / union
    return ((a & ~cd[:, :w - shift]) | (b & ~pd[:, shift:])).sum() / union


def shift_scores(prev, cur, min_overlap=80):
    # 흘러가는 악보에서 cur → prev 좌표 이동량(prev x = cur x + shift) 후보 평가.
    # 겹치는 구간(코드명/마디번호 포함)의 불일치 점수를 1/4 해상도로 전부 계산 + 원해상도 점수 함수. 비교 불가면 None
    if prev["w"] != cur["w"]:
        return None
    h = min(len(prev["band"]), len(cur["band"]))
    pa, ca = prev["band"][-h:], cur["band"][-h:]  # 아래쪽(TAB 끝) 기준으로 높이 맞춤
    w = pa.shape[1]
    q = w // 4 * 4
    small = [x[:, :q].reshape(h, -1, 4).any(2) for x in (pa, ca)]
    coarse = np.array([_xor_score(*small, s) for s in range(1, (w - min_overlap) // 4)])  # [i] → shift (i+1)*4
    pd, cd = (cv2.dilate(x.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for x in (pa, ca))
    fine = lambda s: _xor_score(pa, ca, s, pd, cd) if 0 < s < w - min_overlap else 1.0
    return coarse, fine


def best_near(fine, center, r):
    s = min(range(center - r, center + r + 1), key=fine)
    return s, fine(s)


KEYS = ("bars", "notes", "words", "nums", "shapes")


def _shifted(st, key, off):
    if key == "bars":
        return [x + off for x in st[key]]
    if key == "shapes":
        return [(x + off, [[(px + off, py) for px, py in p] for p in polys]) for x, polys in st[key]]
    return [(item[0] + off, *item[1:]) for item in st[key]]


def to_measures(seg):
    # 이어붙인 좌표의 마디줄 사이 = 마디. 맨 앞/뒤 잘린 마디는 버림. x는 마디 시작 기준 픽셀
    bars = []
    for x in sorted(seg["bars"]):
        if not bars or x - bars[-1] > 5:
            bars.append(x)
    sp = seg["sp"]
    out = []
    for xa, xb in zip(bars, bars[1:]):
        if xb - xa < sp * 2:  # 겹세로줄/도돌이표 굵은 줄
            continue
        inside = lambda x: xa <= x < xb
        notes = []
        for x, s, f in sorted(n for n in seg["notes"] if inside(n[0])):
            if not any(s == s2 and abs(x - x2) < 4 for x2, s2, _ in notes):  # 이어붙인 경계에서 중복
                notes.append((x, s, f))
        # 같은 박자(세로로 쌓인) 숫자는 한 열로 정렬
        cols = []
        for x, s, f in sorted(notes):
            if cols and x - cols[-1][-1][0] < sp * 0.6:
                cols[-1].append((x, s, f))
            else:
                cols.append([(x, s, f)])
        notes = [(float(np.mean([n[0] for n in c])) - xa, s, f) for c in cols for _, s, f in c]
        out.append({
            "w": xb - xa,
            "sp": sp,
            "notes": notes,
            "words": [(x - xa, y, k, v) for x, y, k, v in seg["words"] if inside(x)],
            # 마디 시작 마디줄 바로 위에 찍힌 번호
            "no": min(((abs(x - xa), n) for x, n in seg["nums"] if xa - sp * 1.5 <= x <= xa + sp * 2.5), default=(0, None))[1],
            "shapes": [[[(px - xa, py) for px, py in p] for p in polys] for x, polys in seg["shapes"] if inside(x)],
        })
    return out


def fill_numbers(measures):
    # 읽은 마디번호 중 앞뒤와 맞는 것만 믿고, 못 읽은 마디는 직전 번호 + 1.
    # 마디 인식이 빠지면 번호가 몇 칸 건너뛰는 게 정상 → 최대 8칸 점프까지 허용
    last_i, last_no = -1, 0
    for i, m in enumerate(measures):
        n, gap = m.get("no"), i - last_i
        if n is not None and last_no < n <= last_no + gap + 8 and (last_i >= 0 or n <= i + 8):
            last_i, last_no = i, n
        else:
            m["no"] = last_no + gap
            last_i, last_no = i, m["no"]
    return measures


def merge(pages, parts=1, part=1, tick=lambda frac: None):
    # 페이지별 파싱 결과 → 전체 마디 목록.
    # 흘러가는 악보는 페이지 간 이동량으로 하나의 긴 좌표에 이어붙여 겹침 제거 + 경계에 걸친 마디 복원.
    # parts: 한 단에 동시에 나오는 TAB 수 (기타1+기타2면 2), part: 그중 몇 번째를 쓸지 (1부터)
    systems = []
    for staves in pages:
        for j in range(0, len(staves) - parts + 1, parts):
            group = staves[j:j + parts]
            st = dict(group[part - 1])
            if part > 1:  # 코드명/섹션명은 맨 위 파트에 붙어 있음
                st["words"] = group[0]["words"] + [w for w in st["words"] if w[2] != "chord"]
            systems.append(st)
    # 보표가 화면 왼쪽 끝부터 시작하는 흘러가는 악보만 이어붙임. 페이지형은 단마다 따로 (반복 구간 보존)
    cands = []
    for k, (a, b) in enumerate(zip(systems, systems[1:])):  # 페이지 쌍마다 이동량 평가 (오래 걸림)
        tick(k / max(len(systems) - 1, 1))
        cands.append(shift_scores(a, b) if b["staff"]["x0"] <= 10 else None)
    # 한 영상에서 넘어가는 폭은 일정. 같은 리프가 반복되면 1·2·3마디 어느 이동량이든 맞아 보이지만,
    # 고유한 내용이 있는 페이지는 진짜 이동량에서만 맞음 → 가장 많은 페이지 쌍이 동의하는 이동량 S 선택
    S = None
    valid = [c[0] for c in cands if c is not None]
    if valid:
        votes = sum(np.convolve((c <= c.min() + 0.08).astype(int), [1, 1, 1], "same") > 0 for c in valid)
        S = (int(np.argmax(votes)) + 1) * 4
    shifts = []
    for c in cands:
        if c is None:
            shifts.append(None)
            continue
        coarse, fine = c
        # 0.45/0.1은 예제 영상 5개로 정한 값 (맞는 이동 0.0~0.37, 틀린 이동 대부분 0.4+). 오인식이 나오면 조정
        s, sc = best_near(fine, S, 8)
        if sc >= 0.45:  # 이 페이지만 다르게 넘어감 (구간 변화 등) → 자체 최적값이 확실할 때만
            s, sc = best_near(fine, (int(np.argmin(coarse)) + 1) * 4, 4)
            s = s if sc < 0.1 else None
        shifts.append(s)

    out, seg = [], None
    for st, shift in zip(systems, [None] + shifts):
        if shift is None:
            if seg:
                out.extend(to_measures(seg))
            seg = {k: list(st[k]) for k in KEYS} | {"sp": st["sp"], "off": 0, "prev": st}
            continue
        off = seg["off"] + shift
        cut = seg["off"] + seg["prev"]["w"] - st["sp"] * 1.5  # 앞 페이지 오른쪽 끝(잘린 숫자)은 믿지 않음
        for k in KEYS:
            old = [v for v in seg[k] if (v if k == "bars" else v[0]) < cut]
            seg[k] = old + [v for v in _shifted(st, k, off) if (v if k == "bars" else v[0]) >= cut]
        seg["off"], seg["prev"] = off, st
    if seg:
        out.extend(to_measures(seg))
    return fill_numbers(out)


_fonts = set()


def _cjk(name):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    if name not in _fonts:
        pdfmetrics.registerFont(UnicodeCIDFont(name))
        _fonts.add(name)
    return name


def _runs(text, latin):
    # 글자 종류별로 폰트를 나눔: 한글 → 한국어 폰트, 그 밖의 비영문(가나·한자) → 일본어 폰트, 영문 → latin
    out = []
    for ch in text:
        if ord(ch) > 0xFFFF or ch == "\ufe0f":  # 이모지(🎸 등)는 PDF 폰트에 없어서 빈칸으로 찍힘 → 뺌
            continue
        if "\uac00" <= ch <= "\ud7a3" or "\u3130" <= ch <= "\u318f":
            f = _cjk("HYGothic-Medium")
        elif ord(ch) > 127:
            f = _cjk("HeiseiKakuGo-W5")
        else:
            f = latin
        if out and out[-1][0] == f:
            out[-1][1] += ch
        else:
            out.append([f, ch])
    return out


def draw_text(c, x, y, text, size, latin="Helvetica-Bold", align="center"):
    # 한글·일본어·영문이 섞인 글자 (영상 제목, 파트 이름, 섹션명)
    runs = _runs(text, latin)
    width = sum(c.stringWidth(t, f, size) for f, t in runs)
    x -= width / 2 if align == "center" else 0
    for f, t in runs:
        c.setFont(f, size)
        c.drawString(x, y, t)
        x += c.stringWidth(t, f, size)


def _draw_measure(c, m, x, cw, Y, sp, k, num, fx=1.0):
    # 마디 하나 (x: 시작 pt, cw: 칸 폭 pt). 원본 마디 폭이 칸보다 좁으면 늘려서 그림(총보에서 파트끼리 마디 맞춤)
    X = lambda px: x + px * cw / m["w"]
    if num is not None:
        c.setFont("Helvetica", sp * 0.9)
        num = m.get("no") or num
        c.drawString(x + 1, Y(-0.6), str(num))
    # 기호(벡터 윤곽). 작은 기호(𝄎, 쉼표, 꼬리)는 모양 그대로 위치만 옮기고,
    # 가로로 긴 기호(P.M. 점선, 빔, 붙임줄)만 칸 폭에 맞춰 늘림 → 총보에서 기호가 찌그러지지 않음
    # 붙어 있는 작은 조각들(𝄎의 점·사선·점, 쉼표+점 등)은 한 덩어리로 묶어 같이 옮김
    groups = []  # [최소x, 최대x, 최소y, 최대y, [polys…]]
    for polys in sorted(m["shapes"], key=lambda ps: min((px for poly in ps for px, _ in poly), default=0)):
        xs = [px for poly in polys for px, _ in poly]
        ys = [py for poly in polys for _, py in poly]
        if not xs:
            continue
        g = groups[-1] if groups else None
        if (g and max(xs) - min(xs) <= m["sp"] * 4 and g[1] - g[0] <= m["sp"] * 4
                and min(xs) <= g[1] + m["sp"] * 0.6 and min(ys) <= g[3] + 1 and max(ys) >= g[2] - 1):
            g[0], g[1], g[2], g[3] = min(g[0], min(xs)), max(g[1], max(xs)), min(g[2], min(ys)), max(g[3], max(ys))
            g[4].append(polys)
        else:
            groups.append([min(xs), max(xs), min(ys), max(ys), [polys]])
    for x0_, x1_, _, _, members in groups:
        if x1_ - x0_ > m["sp"] * 4:  # 가로로 긴 기호(P.M. 점선, 빔, 붙임줄)는 칸 폭에 맞춰 늘림
            SX = X
        else:
            cx = (x0_ + x1_) / 2
            # 줄 전체를 줄인 만큼(fx)은 크기도 같이 줄여야 점선 조각 등이 서로 겹치지 않음
            scale = k * min(fx, 1.0)
            hw = (x1_ - x0_) / 2 * scale
            # 마디줄에 걸친 기호(𝄎 등)가 줄 끝/처음에서 보표 밖으로 나가지 않게 칸 안으로 당김
            ccx = min(max(X(cx), x + hw), x + cw - hw)
            SX = lambda px, cx=cx, ccx=ccx, scale=scale: ccx + (px - cx) * scale
        p = c.beginPath()
        for polys in members:
            for poly in polys:
                p.moveTo(SX(poly[0][0]), Y(poly[0][1]))
                for px, py in poly[1:]:
                    p.lineTo(SX(px), Y(py))
                p.close()
        c.drawPath(p, stroke=0, fill=1, fillMode=0)  # even-odd: 구멍 유지
    # 글자: 코드명/섹션명/주법
    for px, wy, kind, val in m["words"]:
        if kind == "bpm":
            continue
        if kind == "section":
            fs_ = sp * 1.5
            c.setFont("Helvetica-Bold", fs_)
            tw = c.stringWidth(val, "Helvetica-Bold", fs_)
            c.setLineWidth(0.6)
            c.rect(X(px) - tw / 2 - 2, Y(wy) - 2, tw + 4, fs_ + 2, stroke=1, fill=0)
            c.drawCentredString(X(px), Y(wy), val)
        elif kind == "chord":
            c.setFont("Helvetica-Bold", sp * 1.5)
            c.drawCentredString(X(px), Y(wy), val.replace("♯", "#").replace("♭", "b"))
        else:
            draw_text(c, X(px), Y(wy), val, sp * 1.2, "Helvetica-Oblique")
    # 프렛 숫자 (TAB줄을 흰 상자로 끊고 그 위에)
    fs = sp * 1.15
    for px, s, f in m["notes"]:
        nx, ny = X(px), Y(s - 1)
        tw = c.stringWidth(f, "Helvetica", fs)
        c.setFillColorRGB(1, 1, 1)
        c.rect(nx - tw / 2 - 0.6, ny - fs * 0.42, tw + 1.2, fs * 0.84, stroke=0, fill=1)
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica", fs)
        c.drawCentredString(nx, ny - fs * 0.35, f)


def render_pdf(parts, path, title="", bpm=None, ref_width=1920, source=""):
    # 파트 목록 [(이름, 마디 목록)] → TAB 악보 PDF. 원본 마디 폭/음표 위치 비율을 그대로 살려 줄을 채움.
    # 파트가 여러 개면 총보: 같은 번호의 마디를 위아래로 맞춰 쌓고 마디줄을 파트끼리 이음
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    W, H = A4
    margin = 36
    multi = len(parts) > 1
    label_w = 30 if multi else 0  # 파트 이름 자리
    clef_w = 16  # 줄 맨 앞 TAB 표시 자리
    left = margin + label_w
    usable = W - margin - left - clef_w
    k = usable / ref_width  # 원본 픽셀 → pt
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle(title)
    y = H - margin
    if title:
        draw_text(c, W / 2, y - 16, title, 16)
        y -= 30
    if source:  # 원본 영상 제목 / 업로더
        c.setFillGray(0.45)
        draw_text(c, W / 2, y - 2, f"Source: {source}", 8, latin="Helvetica")
        c.setFillGray(0)
        y -= 14
    if bpm:
        draw_tempo(c, margin, y - 10, bpm)
        y -= 18

    lists = [ms for _, ms in parts]
    if multi and all(ms for ms in lists):
        # 총보: 원본 마디번호로 파트끼리 맞춤 (인식에서 마디가 빠져도 뒤가 밀리지 않음). 빈 자리는 빈 마디
        keys = sorted({m["no"] for ms in lists for m in ms})
        empty = lambda sp, key: {"w": 1, "sp": sp, "notes": [], "words": [], "shapes": [], "no": key}
        lists = [[{m["no"]: m for m in reversed(ms)}.get(key, empty(ms[0]["sp"], key)) for key in keys] for ms in lists]
    n = max((len(ms) for ms in lists), default=0)
    cols = [max(ms[i]["w"] for ms in lists if i < len(ms)) for i in range(n)]
    # 줄 나누기. 총보는 한 줄에 4마디 고정, 파트 하나는 원본 폭 합이 한 줄 폭을 넘으면 다음 줄
    PER_ROW = 4
    rows, row, acc = [], [], 0
    for i in range(n):
        if row and (len(row) == PER_ROW if multi else acc + cols[i] > ref_width):
            rows.append(row)
            row, acc = [], 0
        row.append(i)
        acc += cols[i]
    if row:
        rows.append(row)

    for r_i, row in enumerate(rows):
        total = sum(cols[i] for i in row)
        if multi:  # 총보: 4마디가 한 줄을 꽉 채우게 (마지막 줄도 같은 마디 폭 유지)
            fx = usable / (total * k) * (len(row) / PER_ROW if r_i == len(rows) - 1 else 1)
        else:  # 마지막 줄 빼고 양쪽 맞춤, 폭을 넘으면 줄임
            fx = min(usable / (total * k) if r_i < len(rows) - 1 else 1.0, 1.3, usable / (total * k))
        # 파트별 세로 범위(줄간격 단위)와 높이
        blocks = []
        for ms in lists:
            here = [ms[i] for i in row if i < len(ms)]
            sp = (here or ms or [{"sp": 20}])[0]["sp"] * k
            ys = [p for m in here for polys in m["shapes"] for poly in polys for _, p in poly] + \
                 [wy for m in here for _, wy, _, _ in m["words"]] + [0, 5]
            blocks.append((sp, min(ys) - 1.2, max(ys) + 0.5))
        need = sum((b - t) * sp for sp, t, b in blocks) + sum(sp for sp, _, _ in blocks[1:])
        if y - need < margin:
            c.showPage()
            y = H - margin
        x_end = left + clef_w + total * k * fx
        tops, bots = [], []
        for p_i, (name, ms, (sp, top_u, bot_u)) in enumerate(zip([nm for nm, _ in parts], lists, blocks)):
            y_line0 = y - (-top_u) * sp  # TAB 첫 줄의 pt 좌표
            Y = lambda u, y_line0=y_line0, sp=sp: y_line0 - u * sp
            tops.append(Y(0))
            bots.append(Y(5))
            c.setLineWidth(0.4)
            for s_ in range(6):
                c.line(left, Y(s_), x_end, Y(s_))
            c.setLineWidth(0.6)
            c.line(left, Y(0), left, Y(5))
            c.setFont("Helvetica-Bold", sp * 1.45)
            for k_, ch in enumerate("TAB"):
                c.drawCentredString(left + clef_w * 0.45, Y(0.95 + k_ * 1.55) - sp * 0.5, ch)
            if multi and name:
                draw_text(c, margin, Y(2.5) - 3, name, 8, align="left")
            x = left + clef_w
            for j, i in enumerate(row):
                cw = cols[i] * k * fx
                if j:  # 줄 첫 마디는 TAB 표시 앞의 시작선이 대신함
                    c.setLineWidth(0.6)
                    c.line(x, Y(0), x, Y(5))
                if i < len(ms):
                    _draw_measure(c, ms[i], x, cw, Y, sp, k, i + 1 if p_i == 0 else None, fx)
                x += cw
            c.setLineWidth(0.6)
            c.line(x, Y(0), x, Y(5))
            y = Y(bot_u) - sp * (1.0 if p_i < len(parts) - 1 else 2.5)
        if multi:  # 총보: 시작선과 마디줄을 파트끼리 이음
            c.setLineWidth(0.6)
            x = left + clef_w
            c.line(left, tops[0], left, bots[-1])
            for j, i in enumerate(row):
                x += cols[i] * k * fx
                c.line(x, tops[0], x, bots[-1])
    c.save()


def draw_tempo(c, x, y, bpm):
    # ♩ = bpm (기본 폰트에 음표 글리프가 없어서 직접 그림)
    c.ellipse(x, y - 2, x + 5, y + 1.6, stroke=0, fill=1)
    c.setLineWidth(0.8)
    c.line(x + 4.6, y, x + 4.6, y + 10)
    c.setFont("Helvetica", 10)
    c.drawString(x + 8, y - 1, f"= {bpm}")
