# -*- coding: utf-8 -*-
# app.py
# 실행:  streamlit run app.py
# 필요:  pip install streamlit pymupdf pandas openpyxl

import io
import re
import unicodedata
from typing import Tuple, List, Dict, Optional

import fitz  # PyMuPDF
import pandas as pd
import streamlit as st


# 하이픈/구분자로 취급할 1글자들
HYPHEN_CHARS = set("-‐-‒–—―·._·ㆍ")  # 필요한 경우 추가
def is_sep_token(s: str) -> bool:
    return len(s or "") == 1 and (s in HYPHEN_CHARS)

# -------------------- 공통 상수/유틸 --------------------
EXCLUDED_BIZNUMS = {"134-81-08473"}  # 항상 제외
STRICT_BIZNUM = r"(\d{3}-\d{2}-\d{5}|(?<!\d)\d{10}(?!\d))"

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("\u00a0", " ").replace("\u200b", "")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\s+\n", "\n", s)
    s = re.sub(r"\n\s+", "\n", s)
    return s

def fuzzy(label: str) -> str:
    # 글자 사이 임의 공백/개행 허용
    return r"\s*".join(map(re.escape, label))

def find_first(patterns, text, flags=re.IGNORECASE):
    if isinstance(patterns, str):
        patterns = [patterns]
    for pat in patterns:
        m = re.search(pat, text, flags)
        if m:
            g = (m.group(1) if m.groups() else "") or ""
            return g.strip()
    return ""

# --------- 공급자 상호 블랙리스트(무시 대상) & 헬퍼 ----------
# "에스케이텔레콤" 변형 전체 차단: 에 스 케 이 텔 레 콤, (주), SK텔레콤 등
BLACKLIST_SUPPLIER_NAME_PATTERNS = [
    r"(에\s*스\s*케\s*이\s*텔\s*레\s*콤)(?:\s*\(주\))?",
    r"sk\s*텔레콤(?:\s*\(주\))?",
    r"에\s*스\s*케\s*이\s*텔\s*레\s*콤\s*\(주\)",
]

def find_first_excluding(patterns, text, exclude_patterns=None, flags=re.IGNORECASE):
    """
    patterns 에 맞는 캡처 그룹(1)을 '앞에서부터' 순회하며,
    exclude_patterns(블랙리스트)에 해당하면 건너뛰고 다음 매치를 반환.
    """
    if isinstance(patterns, str):
        patterns = [patterns]
    exclude_patterns = exclude_patterns or []
    for pat in patterns:
        for m in re.finditer(pat, text, flags):
            g = (m.group(1) if m.groups() else "") or ""
            cand = g.strip()
            if not cand:
                continue
            # 블랙리스트 검사
            banned = any(re.search(ep, cand, flags) for ep in exclude_patterns)
            if not banned:
                return cand
    return ""


def infer_amounts(full_text: str) -> dict:
    t = norm(full_text)
    anchors = [r"\[청구\]", fuzzy("이 금액"), fuzzy("합계금액")]
    idx = -1
    for a in anchors:
        m = re.search(a, t)
        if m:
            idx = m.start()
            break
    if idx == -1:
        idx = int(len(t) * 0.6)

    window = t[max(0, idx - 500): idx + 900]
    nums = re.findall(r"\d{1,3}(?:,\d{3})+", window)
    vals = [int(n.replace(",", "")) for n in nums]
    res = {"공급가액": "", "세액": "", "합계금액": ""}

    if not vals:
        return res

    total = max(vals)
    res["합계금액"] = str(total)

    # a + b = total
    found = False
    for i in range(len(vals) - 1):
        for j in range(i + 1, len(vals)):
            if vals[i] + vals[j] == total:
                a, b = sorted([vals[i], vals[j]], reverse=True)
                res["공급가액"], res["세액"] = str(a), str(b)
                found = True
                break
        if found:
            break

    if not found:
        uniq = sorted(set(vals), reverse=True)
        if len(uniq) >= 2:
            res["공급가액"] = str(uniq[1])
            res["세액"] = str(uniq[0] - uniq[1]) if uniq[0] > uniq[1] else ""

    return res

def fmt_biz(s: str) -> str:
    d = re.sub(r"\D", "", s or "")
    if len(d) != 10:
        return ""
    f = f"{d[:3]}-{d[3:5]}-{d[5:]}"
    return "" if f in EXCLUDED_BIZNUMS else f

# -------------------- 사업자등록번호 후보 탐색 --------------------

def _collect_digit_seq(items, max_gap, row_y_tolerance=4.0):
    """
    items: [(x0,y0,x1,y1,text), ...] x-정렬된 한 줄(row) 아이템
    반환: [(cx,cy,formatted, x0_for_side, bbox), ...]
    규칙:
      - 숫자 10개를 모으면 성공
      - 중간에 하이픈/점 등 구분자 토큰은 '무시'하고 진행
      - 간격 검사는 '바로 이전에 본 토큰' 기준(구분자 포함)으로 수행
    """
    cands = []
    n = len(items)
    start = 0
    while start < n:
        digits = []
        first_digit_idx = None
        last_digit_idx = None
        prev_x0 = None
        j = start
        while j < n and len(digits) < 10:
            x0, y0, x1, y1, t = items[j]
            if prev_x0 is not None and (x0 - prev_x0) > (max_gap):
                # 간격이 과도하면 현재 시퀀스 종료
                break
            if t.isdigit():
                if first_digit_idx is None:
                    first_digit_idx = j
                last_digit_idx = j
                digits.append(t)
                prev_x0 = x0
            elif is_sep_token(t):
                # 구분자는 간격 유지용으로만 반영 (prev_x0 갱신)
                prev_x0 = x0
            else:
                break
            j += 1

        if len(digits) == 10:
            d10 = "".join(digits)
            fb = fmt_biz(d10)
            if fb:
                x0 = items[first_digit_idx][0]
                x1 = items[last_digit_idx][2]
                y0 = min(items[k][1] for k in range(first_digit_idx, last_digit_idx+1))
                y1 = max(items[k][3] for k in range(first_digit_idx, last_digit_idx+1))
                cx, cy = (x0 + x1)/2.0, (y0 + y1)/2.0
                cands.append((cx, cy, fb, x0, (x0, y0, x1, y1)))
        start += 1
    return cands



def boxed_biz_candidates_words(page: fitz.Page) -> List[tuple]:
    words = page.get_text("words")
    # 숫자/하이픈류만 남긴 다음 y-중앙으로 라인 묶기
    raw = [(x0, y0, x1, y1, w) for (x0, y0, x1, y1, w, *_)
           in words if (w and (w.isdigit() or is_sep_token(w)))]
    if not raw:
        return []
    raw.sort(key=lambda t: (round((t[1]+t[3])/2, 1), t[0]))

    rows, cur = [], []
    last_ymid = None
    for r in raw:
        ymid = (r[1]+r[3])/2
        if last_ymid is None or abs(ymid - last_ymid) > 4.0:
            if cur: rows.append(cur)
            cur = [r]; last_ymid = ymid
        else:
            cur.append(r)
    if cur: rows.append(cur)

    cands = []
    for row in rows:
        row = sorted(row, key=lambda t: t[0])
        widths = [i[2]-i[0] for i in row]
        med_w = sorted(widths)[len(widths)//2] if widths else 5.0
        max_gap = max(10.0, med_w * 3.0)   # 하이픈 박스가 끼어들어 간격이 커지므로 2.5→3.0
        cands.extend(_collect_digit_seq(row, max_gap))
    return cands


def boxed_biz_candidates_chars(page: fitz.Page) -> List[tuple]:
    rd = page.get_text("rawdict")
    chars = []
    for b in rd.get("blocks", []):
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                for ch in s.get("chars", []):
                    c = ch.get("c", "")
                    if c and (c.isdigit() or is_sep_token(c)):
                        x0, y0, x1, y1 = ch["bbox"]
                        chars.append((x0, y0, x1, y1, c))
    if not chars:
        return []
    chars.sort(key=lambda t: (round((t[1]+t[3])/2, 1), t[0]))

    # 라인 묶기
    rows, cur = [], []
    last_ymid = None
    for r in chars:
        ymid = (r[1]+r[3])/2
        if last_ymid is None or abs(ymid - last_ymid) > 3.0:
            if cur: rows.append(cur)
            cur = [r]; last_ymid = ymid
        else:
            cur.append(r)
    if cur: rows.append(cur)

    cands = []
    for row in rows:
        row = sorted(row, key=lambda t: t[0])
        widths = [i[2]-i[0] for i in row]
        med_w = sorted(widths)[len(widths)//2] if widths else 4.0
        max_gap = max(8.0, med_w * 3.5)    # chars는 더 타이트해서 약간 완화
        cands.extend(_collect_digit_seq(row, max_gap))
    return cands


def boxed_biz_candidates_chars(page: fitz.Page) -> List[tuple]:
    rd = page.get_text("rawdict")
    chars = []
    for b in rd.get("blocks", []):
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                for ch in s.get("chars", []):
                    c = ch.get("c", "")
                    if re.fullmatch(r"\d", c):
                        x0, y0, x1, y1 = ch["bbox"]
                        chars.append((x0, y0, x1, y1, c))
    if not chars:
        return []
    chars.sort(key=lambda t: (round((t[1]+t[3])/2, 1), t[0]))

    rows = []
    for d in chars:
        ymid = (d[1] + d[3]) / 2
        if not rows or abs(ymid - rows[-1]["ymid"]) > 3:
            rows.append({"ymid": ymid, "items": [d]})
        else:
            rows[-1]["items"].append(d)

    cands = []
    for row in rows:
        items = sorted(row["items"], key=lambda t: t[0])
        if len(items) < 10:
            continue
        widths = [i[2] - i[0] for i in items]
        med_w = sorted(widths)[len(widths)//2] if widths else 4
        max_gap = max(8.0, med_w * 3.0)

        start = 0
        while start + 9 < len(items):
            chunk = items[start:start+10]
            ok = True
            for k in range(1, 10):
                if chunk[k][0] - chunk[k-1][0] > max_gap:
                    ok = False
                    break
            if ok:
                d10 = "".join([w for (*_, w) in chunk])
                fb = fmt_biz(d10)
                if fb:
                    x0 = chunk[0][0]; x1 = chunk[-1][2]
                    y0 = min(c[1] for c in chunk); y1 = max(c[3] for c in chunk)
                    cx, cy = (x0 + x1)/2.0, (y0 + y1)/2.0
                    cands.append((cx, cy, fb, x0, (x0, y0, x1, y1)))
                start += 10
            else:
                start += 1
    return cands

def normal_biz_candidates_blocks(page: fitz.Page) -> List[tuple]:
    cands = []
    try:
        blocks = page.get_text("blocks")
    except Exception:
        blocks = []
    for x0, y0, x1, y1, txt, *_ in blocks:
        if not txt:
            continue
        t = norm(txt)
        for m in re.finditer(STRICT_BIZNUM, t):
            fb = fmt_biz(m.group(1))
            if not fb:
                continue
            cx, cy = (x0 + x1)/2.0, (y0 + y1)/2.0
            cands.append((cx, cy, fb, x0, (x0, y0, x1, y1)))
    return cands

def label_points_blocks(page: fitz.Page) -> Dict[str, List[tuple]]:
    pts = {"공급자": [], "공급받는자": []}
    try:
        blocks = page.get_text("blocks")
    except Exception:
        return pts
    for x0, y0, x1, y1, txt, *_ in blocks:
        if not txt:
            continue
        t = norm(txt)
        cx, cy = (x0 + x1)/2.0, (y0 + y1)/2.0
        if re.search(fuzzy("공급자"), t) or re.search(fuzzy("공 급 자"), t):
            pts["공급자"].append((cx, cy, (x0, y0, x1, y1)))
        if re.search(fuzzy("공급받는자"), t) or re.search(fuzzy("공 급 받 는 자"), t):
            pts["공급받는자"].append((cx, cy, (x0, y0, x1, y1)))
    return pts

def assign_by_neighbor(labels: Dict[str, List[tuple]], nums: List[tuple]) -> Tuple[str, str]:
    sup, buy = "", ""
    used = set()
    THRESH = 250 ** 2  # px^2

    def nearest(label_list):
        best = None
        best_d = 9e18
        best_idx = None
        for li in label_list:
            lx, ly, _ = li
            for i, (nx, ny, fb, _x0, _bbox) in enumerate(nums):
                if i in used:
                    continue
                d = (nx - lx) ** 2 + (ny - ly) ** 2
                if d < best_d:
                    best_d = d
                    best = fb
                    best_idx = i
        return (best_idx, best, best_d)

    if labels["공급자"]:
        idx, fb, d2 = nearest(labels["공급자"])
        if fb and d2 <= THRESH:
            used.add(idx); sup = fb
    if labels["공급받는자"]:
        idx, fb, d2 = nearest(labels["공급받는자"])
        if fb and d2 <= THRESH:
            used.add(idx); buy = fb

    return sup, buy

def extract_biz_numbers(doc: fitz.Document) -> Tuple[str, str]:
    all_nums = []
    all_labels = {"공급자": [], "공급받는자": []}

    for p in doc:
        all_nums.extend(normal_biz_candidates_blocks(p))
        all_nums.extend(boxed_biz_candidates_words(p))
        all_nums.extend(boxed_biz_candidates_chars(p))
        lab = label_points_blocks(p)
        all_labels["공급자"].extend(lab["공급자"])
        all_labels["공급받는자"].extend(lab["공급받는자"])

    if not all_nums:
        return "", ""

    sup, buy = assign_by_neighbor(all_labels, all_nums)

    if not sup or not buy:
        xs = sorted([x0 for (_cx, _cy, _fb, x0, _bb) in all_nums])
        mid = (xs[0] + xs[-1]) / 2.0 if xs else 0
        left = [(x0, fb) for (_cx, _cy, fb, x0, _bb) in all_nums if x0 <= mid]
        right = [(x0, fb) for (_cx, _cy, fb, x0, _bb) in all_nums if x0 > mid]
        left = [fb for (_x, fb) in sorted(left, key=lambda z: z[0])]
        right = [fb for (_x, fb) in sorted(right, key=lambda z: z[0])]
        left = [x for i, x in enumerate(left) if x and x not in left[:i]]
        right = [x for i, x in enumerate(right) if x and x not in right[:i]]

        if not sup and left:
            cand = left[0]
            if cand != buy:
                sup = cand
        if not buy and right:
            cand = right[0]
            if cand != sup:
                buy = cand

    if not sup or not buy:
        text_all = norm("\n".join([pg.get_text("text") for pg in doc]))
        seq = []
        for m in re.finditer(STRICT_BIZNUM, text_all):
            fb = fmt_biz(m.group(1))
            if fb:
                seq.append(fb)
        seq = [n for i, n in enumerate(seq) if n not in seq[:i]]
        for n in seq:
            if not sup and n != buy:
                sup = n; continue
            if not buy and n != sup:
                buy = n; continue
            if sup and buy:
                break

    if sup in EXCLUDED_BIZNUMS: sup = ""
    if buy in EXCLUDED_BIZNUMS: buy = ""

    return sup, buy

# -------------------- 공급자 상호/성명 추출 (보강) --------------------
def _post_clean_name(val: str) -> str:
    # "(법인명)"과 "*" 제거, 말미의 콜론 제거, 중복 공백 정리
    v = (val or "").strip()
    v = v.replace("*", "")
    v = re.sub(r"\(법인명\)", "", v, flags=re.IGNORECASE)
    v = re.sub(r"[:：]\s*$", "", v)
    v = re.sub(r"\s{2,}", " ", v)
    return v.strip()

LABEL_NAME_PATTERNS = [
    "상호", "상 호", "법인명", "상호명", "회사명", "판매자", "매출자", "사업자명"
]
LABEL_CEO_PATTERNS = [
    "성명", "성 명", "대표자", "대표", "대표이사"
]

def _clean_after_label(val: str, is_name=False, is_ceo=False) -> str:
    if not val:
        return val
    next_labels = [
        r"주\s*소", r"전\s*화", r"주\s*민", r"담당", r"사업자", r"등록번호", r"계좌",
        r"은행", r"Fax", r"팩스", r"전화번호", r"우편번호", r"종\s*사업장\s*번호",
        r"업태", r"종\s*목", r"사업장\s*주소", r"Email", r"이메일"
    ]
    if is_name:
        next_labels += [r"성\s*명", r"대표자", r"대표", r"대표이사"]
    if is_ceo:
        next_labels += [r"상\s*호", r"법인명", r"상호명", r"회사명", r"판매자", r"사업자명"]
    pat = "(" + "|".join(next_labels) + ")"
    cut_at = re.split(pat, val, maxsplit=1, flags=re.IGNORECASE)
    return (cut_at[0] if cut_at else val).strip()

def _build_inline_regexes():
    # 인라인 패턴: "상호* ...  성명* ..." / 다양한 라벨 변형 허용
    name_lookahead = "|".join([fuzzy(x) for x in LABEL_CEO_PATTERNS])
    name_heads = [fuzzy(x) for x in LABEL_NAME_PATTERNS]
    ceo_heads  = [fuzzy(x) for x in LABEL_CEO_PATTERNS]

    name_regexes = [
        rf"{h}\s*\*?\s*[:：]?\s*([^\n]+?)(?=\s+({name_lookahead}))" for h in name_heads
    ] + [
        rf"{h}\s*\*?\s*[:：]?\s*([^\n]+)" for h in name_heads
    ]
    ceo_regexes = [
        rf"{h}\s*\*?\s*[:：]?\s*([^\n]+)" for h in ceo_heads
    ]
    return name_regexes, ceo_regexes

NAME_INLINE_REGEXES, CEO_INLINE_REGEXES = _build_inline_regexes()

def extract_supplier_fields(doc: fitz.Document, supplier_reg: Optional[str] = None) -> Tuple[str, str]:
    """
    공급자 상호(법인명), 공급자 성명(대표자) 추출
    - "(법인명)"/"*" 제거
    - 인라인/표 라벨(상호명/회사명/사업자명/판매자 등) 폭넓게 허용
    - 보강: 공급자 등록번호 근처에서 재탐색
    - 추가 보강: 상호가 줄바꿈으로 분리된 양식 대응
    """
    supplier_name = ""
    supplier_ceo = ""

    # 1) '공급자' 라벨 주변 우선
    for p in doc:
        try:
            blocks = p.get_text("blocks")
        except Exception:
            continue

        near_rects = []
        for x0, y0, x1, y1, txt, *_ in blocks:
            if not txt:
                continue
            t = norm(txt)
            if re.search(fuzzy("공급자"), t) or re.search(fuzzy("공 급 자"), t):
                near_rects.append((x0, y0, x1, y1))
        if not near_rects:
            continue

        # 주변(오른쪽/상하) 텍스트 수집
        win_texts = []
        for (lx0, ly0, lx1, ly1) in near_rects:
            rx0 = lx1 - 10
            rx1 = rx0 + 800
            ry0 = ly0 - 250
            ry1 = ly1 + 350
            for bx0, by0, bx1, by1, btxt, *_ in blocks:
                if not btxt:
                    continue
                if (bx0 < rx1 and bx1 > rx0 and by0 < ry1 and by1 > ry0):
                    win_texts.append(btxt)
        win = norm("\n".join(win_texts))

        if win:
            # 인라인/라벨 변형 패턴
            name = find_first_excluding(
                NAME_INLINE_REGEXES, win, exclude_patterns=BLACKLIST_SUPPLIER_NAME_PATTERNS
            )
            ceo = find_first(CEO_INLINE_REGEXES, win)

            name = _clean_after_label(name, is_name=True)
            ceo = _clean_after_label(ceo, is_ceo=True)
            name = _post_clean_name(name)
            ceo = _post_clean_name(ceo)

            if name and not supplier_name:
                supplier_name = name
            if ceo and not supplier_ceo:
                supplier_ceo = ceo

        if supplier_name and supplier_ceo:
            break

    # 2) 공급자 등록번호 주변 보강 (등록번호가 있을 때)
    if (not supplier_name or not supplier_ceo) and supplier_reg:
        reg_d = re.sub(r"\D", "", supplier_reg)
        reg_patterns = [re.escape(supplier_reg), re.escape(reg_d)]
        for p in doc:
            try:
                blocks = p.get_text("blocks")
            except Exception:
                continue
            anchors = []
            for x0, y0, x1, y1, txt, *_ in blocks:
                if not txt:
                    continue
                t = norm(txt)
                if any(re.search(pat, t) for pat in reg_patterns):
                    anchors.append((x0, y0, x1, y1))
            if not anchors:
                continue

            win_texts = []
            for (ax0, ay0, ax1, ay1) in anchors:
                rx0 = ax0 - 400; rx1 = ax1 + 900
                ry0 = ay0 - 400; ry1 = ay1 + 400
                for bx0, by0, bx1, by1, btxt, *_ in blocks:
                    if not btxt:
                        continue
                    if (bx0 < rx1 and bx1 > rx0 and by0 < ry1 and by1 > ry0):
                        win_texts.append(btxt)
            win = norm("\n".join(win_texts))

            if win:
                if not supplier_name:
                    # 여기서는 full_text가 아니라 win을 사용해야 함
                    name = find_first_excluding(
                        NAME_INLINE_REGEXES, win, exclude_patterns=BLACKLIST_SUPPLIER_NAME_PATTERNS
                    )
                    if not name:
                        # 줄바꿈 포함 상호 보완
                        m = re.search(
                            r"(?:상\s*호(?:\s*\(법\s*인\s*명\))?|법\s*인\s*명)\s*[:：]?\s*([^\n]+(?:\n[^\n]+)?)",
                            win, flags=re.IGNORECASE
                        )
                        if m:
                            name = m.group(1)
                            name = _clean_after_label(name, is_name=True)
                            name = _post_clean_name(name)
                            if any(re.search(ep, name, re.IGNORECASE) for ep in BLACKLIST_SUPPLIER_NAME_PATTERNS):
                                name = ""
                    supplier_name = _post_clean_name(_clean_after_label(name, is_name=True))

                if not supplier_ceo:
                    ceo = find_first(CEO_INLINE_REGEXES, win)
                    ceo = _clean_after_label(ceo, is_ceo=True)
                    supplier_ceo = _post_clean_name(ceo)

            if supplier_name and supplier_ceo:
                break

    # 3) 마지막 보완: 문서 전체
    if not (supplier_name and supplier_ceo):
        full_text = norm("\n".join([pg.get_text("text") for pg in doc]))

        if not supplier_name:
            name = find_first_excluding(
                NAME_INLINE_REGEXES, full_text, exclude_patterns=BLACKLIST_SUPPLIER_NAME_PATTERNS
            )
            name = _post_clean_name(_clean_after_label(name, is_name=True))

            if not name:
                m = re.search(
                    r"(?:상\s*호(?:\s*\(법\s*인\s*명\))?|법\s*인\s*명)\s*[:：]?\s*([^\n]+(?:\n[^\n]+)?)",
                    full_text, flags=re.IGNORECASE
                )
                if m:
                    name = m.group(1)
                    name = _post_clean_name(_clean_after_label(name, is_name=True))
            supplier_name = name

        if not supplier_ceo:
            ceo = find_first(CEO_INLINE_REGEXES, full_text)
            if not ceo:
                m = re.search(r"(성\s*명|대표자|대표|대표이사)\s*[:：]?\s*([^\n]+)", full_text, flags=re.IGNORECASE)
                if m:
                    ceo = m.group(2)
            supplier_ceo = _post_clean_name(_clean_after_label(ceo, is_ceo=True))

    # 최종 가드: 블랙리스트 상호면 무효 처리(다음 후보로 넘기기 위함)
    if supplier_name and any(re.search(ep, supplier_name, re.IGNORECASE) for ep in BLACKLIST_SUPPLIER_NAME_PATTERNS):
        supplier_name = ""

    return supplier_name.strip(), supplier_ceo.strip()

# -------------------- 메인 파서 --------------------
def parse_pdf(pdf_bytes: bytes, filename: str) -> dict:
    out = {"파일명": filename}
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        texts = [p.get_text("text") for p in doc]
        full_text = "\n".join(texts)
        t = norm(full_text)

        approval = find_first(rf"{fuzzy('승인번호')}\s*([0-9A-Za-z\-]{{16,}})", t)
        amount = infer_amounts(t)
        sup, _buy = extract_biz_numbers(doc)
        sup_name, sup_ceo = extract_supplier_fields(doc, supplier_reg=sup or "")

    out.update({
        "승인번호": approval,
        "공급자 상호": sup_name,      # "(법인명)"/별표 제거된 값
        "공급자 성명": sup_ceo,       # 별표 제거된 값
        "공급자 등록번호": sup,
        "공급가액": amount["공급가액"],
        "세액": amount["세액"],
        "합계금액": amount["합계금액"],
    })
    return out

# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="전자세금계산서 PDF 추출", layout="wide")

st.title("전자세금계산서 PDF 추출")
st.caption("공급자 상호/성명/등록번호 + 금액(공급가액/세액/합계금액) 추출 — *(공급받는자 등록번호 제외)*")

uploaded = st.file_uploader("PDF 파일을 업로드하세요 (여러 개 가능)", type=["pdf"], accept_multiple_files=True)

if not uploaded:
    st.info("PDF를 업로드하면 결과가 여기에 표시됩니다.")
    st.stop()

rows = []
with st.spinner("PDF 분석 중..."):
    for uf in uploaded:
        try:
            data = uf.read()
            rows.append(parse_pdf(data, uf.name))
        except Exception as e:
            rows.append({"파일명": uf.name, "오류": str(e)})

df = pd.DataFrame(rows, columns=[
    "파일명","승인번호","공급자 상호","공급자 성명","공급자 등록번호","공급가액","세액","합계금액","오류"
])

st.subheader("추출 결과")
st.dataframe(df, use_container_width=True)

# 다운로드 (.xlsx)
buf_xlsx = io.BytesIO()
with pd.ExcelWriter(buf_xlsx, engine="openpyxl") as w:
    df.to_excel(w, index=False)
buf_xlsx.seek(0)
st.download_button(
    "엑셀(.xlsx) 다운로드",
    data=buf_xlsx,
    file_name="extracted_invoices.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

# 다운로드 (.csv)
csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "CSV 다운로드",
    data=csv_bytes,
    file_name="extracted_invoices.csv",
    mime="text/csv",
)
