"""Scale calibration shared by the batch extractor and the A/B/C study."""

import csv
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def make_reader(device):
    import easyocr
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return easyocr.Reader(["en"], gpu=device != "cpu" and torch.cuda.is_available())


def image_index(data_root):
    if not (data_root / "images" / "original").is_dir():
        data_root = data_root / "Morphology"
    folder = data_root / "images" / "original"
    paths = {}
    for path in sorted(folder.rglob("*")):
        if (
            path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            or path.name.startswith(".")
            or not path.is_file()
        ):
            continue
        if path.name in paths:
            raise ValueError(f"Duplicate image name: {path.name}")
        paths[path.name] = path
    if not paths:
        raise FileNotFoundError(f"No images in {folder}")
    return data_root, paths


# Collection prefixes recognised at the start of each filename.
ANT_LIST = [
    "anic32",
    "antweb",
    "casent",
    "castype",
    "dzup",
    "ecofog",
    "fmnhins",
    "focol",
    "icn",
    "inb",
    "inbiocri",
    "jdm32",
    "jtlc",
    "kg",
    "lacment",
    "mcz",
    "nbairhym",
    "ncbs",
    "nhmuk",
    "sam",
    "thnhm",
    "ufv",
    "usnment",
    "utic",
    "zrc",
    "asusibr",
    "blf",
    "cocy",
]

# Longest prefixes first, so that 'inbiocri' is matched before 'inb'
PATTERN_COLLECTION = r"^(" + "|".join(sorted(ANT_LIST, key=len, reverse=True)) + r")"

# =========================================================
# Scale bar measurement (thin horizontal line method)
# =========================================================
TEXT_SEARCH_MARGIN_X = 600  # horizontal search margin around the text
TEXT_SEARCH_MARGIN_Y = 80  # vertical search margin around the text (was 30: a bar above the text was cut off)
BAR_CONTRAST = 30  # min. difference with the LOCAL background
BAR_MIN_WIDTH_PX = 40  # final minimum bar length
BAR_MAX_THICKNESS_PX = 16  # thicker blobs (legs, body) are erased
BAR_MIN_ASPECT = 8.0  # length / thickness
BAR_SEGMENT_PX = 20  # shortest horizontal piece kept before merging
BAR_GAP_TOLERANCE_PX = 15  # gaps bridged (leg crossing the bar, noise)

# =========================================================
# SHARED CONSTANTS AND HELPERS
# =========================================================
ALLOWLIST = "0123456789.,mMµμuUnNcCpPrRIl|oOQD "
UNIT_TO_MM = {"mm": 1.0, "µm": 1e-3, "nm": 1e-6, "cm": 10.0}
CORRECTED_UNITS = {
    "um": "µm",
    "μm": "µm",
    "uum": "µm",
    "pm": "µm",
    "mn": "mm",
    "rn": "mm",
    "min": "mm",
    "rr": "mm",
    "rm": "mm",
    "rnm": "mm",
}
UNIT_REGEX = r"^(.*?)\s*(µm|μm|uum|um|mm|nm|cm|pm|mn|rnm|rn|rr|rm|min)$"

# Plausible real width of an image, in mm (used to reject impossible readings)
MIN_WIDTH_MM, MAX_WIDTH_MM = 0.1, 50

CSV_COLUMNS = [
    "image",
    "number",
    "unit",
    "bar_px",
    "px_per_mm",
    "mm_per_px",
    "comments",
]


def normalize_unit(unit):
    """'um', 'UM', 'uum', 'pm' -> 'µm'; 'MM' -> 'mm'."""
    u = unit.lower()
    return CORRECTED_UNITS.get(u, u)


def join_comments(*parts):
    return "; ".join(p for p in parts if p)


def box_to_rect(box):
    """EasyOCR box (4 corner points) -> (xmin, xmax, ymin, ymax)."""
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))


def merge_rects(rects):
    return (
        min(r[0] for r in rects),
        max(r[1] for r in rects),
        min(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def image_width_mm(W, bar_px, number, unit):
    """Real width of the image (in mm) implied by a reading of the scale bar."""
    real_length_mm = number * UNIT_TO_MM.get(unit, 1.0)
    if number <= 0 or real_length_mm <= 0:
        return float("inf")
    return W / (bar_px / real_length_mm)


def fix_implausible_reading(W, bar_px, number, unit, bounds):
    """If the reading implies an impossible image width, try the usual OCR slips
    (lost decimal point, µ read as m) and keep the first one that gives a plausible
    width. Returns (number, unit, comment); comment is '' if nothing changed."""
    if unit not in UNIT_TO_MM:
        return number, unit, ""
    if bounds[0] <= image_width_mm(W, bar_px, number, unit) <= bounds[1]:
        return number, unit, ""
    options = [
        (number / 100, unit, "decimal point lost, /100"),
        (number / 10, unit, "decimal point lost, /10"),
    ]
    if unit == "mm":
        options.append((number, "µm", "unit mm -> µm"))
    for n, u, why in options:
        if bounds[0] <= image_width_mm(W, bar_px, n, u) <= bounds[1]:
            return n, u, f"{why} (was {number:g} {unit}), please check"
    return number, unit, ""


# =========================================================
# FIRST READING (original method)
# OCR on the whole image, then three refinements:
#   Alt 1: full block "number + unit" (uum and pm are converted to um)
#   Alt 2: number and unit read on different lines -> combined
#   Alt 3: unit read without number -> number assumed to be 1
# Also returns the position of the text, used later to find the scale bar.
# =========================================================
pattern_strict = r"([0-9]+[.,]?[0-9]*)\s*(mm|µm|um|uum|nm|cm|pm)"
pattern_number = r"^([0-9]+[.,]?[0-9]*)$"
pattern_unit = r"^(mm|µm|um|uum|nm|cm|pm)$"
pattern_error_one = r"^[Il1]\s*(mm|µm|um|uum|nm|cm|pm)$"


def first_read(image_path, reader):
    """Returns ((number, unit, comment, text_rect) or None, texts_read)."""
    results = reader.readtext(image_path)
    read_text = [res[1].strip() for res in results]

    # number fragments ("0.2") found by the OCR, with their position
    numbers = [
        (res[1].strip(), box_to_rect(res[0]))
        for res in results
        if re.match(pattern_number, res[1].strip().replace(" ", ""))
    ]

    def has_number_beside(rect):
        """True if a number fragment sits on the same line, just left of this box."""
        h = max(1, rect[3] - rect[2])
        for _, r in numbers:
            overlap = min(rect[3], r[3]) - max(rect[2], r[2])
            gap = rect[0] - r[1]
            if overlap > 0.3 * h and -h <= gap <= 5 * h:
                return True
        return False

    filtered = []  # list of (text, rect)
    for res in results:
        rect = box_to_rect(res[0])
        t_clean = res[1].strip()
        t_lower = t_clean.lower().replace(" ", "")
        if t_lower.endswith(("pm", "uum")):
            t_clean = t_clean.lower().replace("pm", "µm").replace("uum", "µm")
        if t_lower in [
            "min",
            "amm",
            "tmm",
            "lomm",
            "~mm",
            "mm",
        ] and not has_number_beside(rect):
            t_clean = "1 mm"
        elif "0.s" in t_lower:
            t_clean = "0.5 mm"
        filtered.append((t_clean, rect))

    number, unit = None, None
    comment = ""
    glued = False  # number and unit came from separate fragments
    used_rects = []

    # Alt 1: full block
    for text, rect in filtered:
        match = re.search(pattern_strict, text, re.IGNORECASE)
        if match:
            number = float(match.group(1).replace(",", "."))
            unit = match.group(2)
            if unit.lower() in ("uum", "pm"):
                unit = "µm"
                comment = "unit corrected to um"
            return (number, unit, comment, rect), read_text

    # Alt 2: number and unit on separate lines
    for text, rect in filtered:
        match_num = re.match(pattern_number, text)
        if match_num:
            number = float(match_num.group(1).replace(",", "."))
            glued = True
            used_rects.append(rect)
        match_un = re.match(pattern_unit, text, re.IGNORECASE)
        if match_un:
            unit = match_un.group(1)
            if unit.lower() in ("uum", "pm"):
                unit = "µm"
            glued = True
            used_rects.append(rect)
        match_corr = re.match(pattern_error_one, text, re.IGNORECASE)
        if match_corr:
            first_char = text.strip()[0]
            number = 1.0
            unit = match_corr.group(1)
            if unit.lower() in ("uum", "pm"):
                unit = "µm"
            if first_char != "1":  # a real misread (I, l, i, L)
                comment = f"'{first_char}' corrected to 1"
            used_rects.append(rect)
    if number is not None and unit is not None:
        if not comment and glued:
            comment = "number and unit read on separate lines, combined"
        return (number, unit, comment, merge_rects(used_rects)), read_text

    # Alt 3: unit only
    for text, rect in filtered:
        match_unit_only = re.match(pattern_unit, text, re.IGNORECASE)
        if match_unit_only:
            unit = match_unit_only.group(1)
            if unit.lower() in ("uum", "pm"):
                unit = "µm"
            return (
                1.0,
                unit,
                "only unit read, number assumed to be 1",
                rect,
            ), read_text

    return None, read_text


# =========================================================
# SECOND READING (fallback): voting algorithm
# The scale bar is detected and the legend below it is cropped.
# The crop is enlarged (x3, x4, x6) and preprocessed in 7 ways
# (plain grey, CLAHE contrast, white-text and dark-text extraction,
# Otsu threshold and its inverse, top-hat). Each of the 21 versions is read
# by OCR and votes for a value; the best-scoring value wins.
# =========================================================
def detect_scale_bar(gray, bottom_band=0.25):
    """Used only to crop the legend for the vote fallback.
    Looks for a long, thin horizontal line in the bottom part of the image.
    Returns (x_start, x_end, y) in full-image coordinates, or None."""
    H, W = gray.shape
    y_off = int(H * (1 - bottom_band))
    roi = gray[y_off:, :]
    med = np.median(roi)
    candidates = []
    for polarity in ("white", "black"):
        if polarity == "white":
            mask = (roi > med + 30).astype(np.uint8) * 255
        else:
            mask = (roi < med - 30).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, W // 40), 1))
        horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(horizontal)
        for i in range(1, n):
            x, y, w, h, _area = stats[i]
            if w >= 40 and h <= 8 and w / max(h, 1) > 15:
                candidates.append((int(w), int(x), int(x + w), int(y_off + y + h // 2)))
    if not candidates:
        return None
    _, x0, x1, y = max(candidates)
    return int(x0), int(x1), int(y)


def crop_legend(img_bgr):
    """Crops the zone under the scale bar where the legend text sits.
    Returns (cropped grayscale image, info dict)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    bar = detect_scale_bar(gray)

    if bar:
        x0, x1, y = bar
        margin = max(40, (x1 - x0) // 3)
        y_start, y_end = y + 2, min(H, y + 45)
        x_start, x_end = max(0, x0 - margin), min(W, x1 + margin)
        info = {"bar_px": x1 - x0}
    else:
        # No bar found: bottom 10% of the image, centered
        y_start, y_end = int(H * 0.90), H
        x_start, x_end = int(W * 0.15), int(W * 0.85)
        info = {"bar_px": None}

    return gray[y_start:y_end, x_start:x_end], info


def make_variants(crop_gray):
    """Builds 21 versions of the crop (3 sizes x 7 preprocessings)."""
    out = {}
    for factor in (3, 4, 6):
        g = cv2.resize(
            crop_gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
        )
        g = cv2.copyMakeBorder(g, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
        f = f"x{factor}_"
        out[f + "gray"] = g
        out[f + "clahe"] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(g)
        med = np.median(g)
        out[f + "white_inv"] = 255 - (g > med + 25).astype(np.uint8) * 255
        out[f + "dark_inv"] = 255 - (g < med - 40).astype(np.uint8) * 255
        _, otsu = cv2.threshold(
            cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        out[f + "otsu"] = otsu
        out[f + "otsu_inv"] = 255 - otsu
        th = cv2.morphologyEx(
            g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        )
        out[f + "tophat_inv"] = 255 - cv2.normalize(th, None, 0, 255, cv2.NORM_MINMAX)
    return out


def scale_candidates(texts):
    """Turns OCR text fragments into possible (number, unit, comment) readings,
    from most to least likely. An ambiguous reading can return several candidates."""
    s = re.sub(r"\s+", " ", " ".join(texts).lower().strip())
    m = re.match(UNIT_REGEX, s)
    if not m:
        return []
    num_txt, unit = m.groups()
    unit = CORRECTED_UNITS.get(unit, unit)

    # Letters that look like digits, fixed in the number part only
    num_txt = num_txt.translate(
        str.maketrans(
            {
                "o": "0",
                "u": "0",
                "c": "0",
                "d": "0",
                "q": "0",
                "l": "1",
                "i": "1",
                "|": "1",
                "r": "1",
                ",": ".",
            }
        )
    )
    num_txt = re.sub(r"[^0-9. ]", "", num_txt).strip()

    # No digit read at all: unit only, number assumed to be 1 (weak reading)
    if not re.search(r"\d", num_txt):
        return [(1.0, unit, "digit not read, number assumed to be 1")]

    tokens = num_txt.split()
    raw_numbers = []
    if len(tokens) >= 2 and all(t.isdigit() for t in tokens):
        raw_numbers.append(tokens[0] + "." + "".join(tokens[1:]))  # '1 00' -> '1.00'
        raw_numbers.append("".join(tokens))  # '1 00' -> '100'
    else:
        t = "".join(tokens)
        raw_numbers.append(t)
        if "." not in t and len(t) >= 3:  # '100' -> also '1.00'
            raw_numbers.append(t[0] + "." + t[1:])

    out = []
    for raw in raw_numbers:
        try:
            value = float(raw)
            if value > 0:  # a zero is never a valid scale
                out.append((value, unit, ""))
        except ValueError:
            pass
    return out


# =========================================================
# SCALE BAR MEASUREMENT
# 1) local background removed (median blur) -> white / black masks
# 2) the OCR text box is blanked out (letters are never the bar)
# 3) thick blobs (legs, body...) are erased from the mask
# 4) only thin horizontal lines are kept, small gaps are bridged
# 5) the best candidate (long, and close to the text) is the bar
# =========================================================
def find_bar_by_contours(
    gray, x_start, x_end, y_start, y_end, ref_y=None, exclude_rect=None
):
    """Looks for the scale bar (white, then black) in a region of the image.
    ref_y: vertical position of the text (candidates closer to it are preferred).
    exclude_rect: (xmin, xmax, ymin, ymax) of the OCR text, ignored during the search
                  so the letters themselves (e.g. the top of 'mm') are never taken for the bar.
    Returns a dict {width_px, thickness_px, type, x, y} or None."""
    roi = gray[y_start:y_end, x_start:x_end]
    if roi.size == 0 or roi.shape[1] < BAR_MIN_WIDTH_PX:
        return None

    # local background: a thin line disappears in a median window larger than itself
    k = 2 * BAR_MAX_THICKNESS_PX + 1
    k = min(k, (min(roi.shape) // 2) * 2 - 1)
    k = max(k, 3)
    # pad with a neutral value so a bar touching the region edge is not taken for background
    p = k // 2
    padded = cv2.copyMakeBorder(
        roi, p, p, p, p, cv2.BORDER_CONSTANT, value=int(np.median(roi))
    )
    bg = cv2.medianBlur(padded, k)[p:-p, p:-p]
    diff = roi.astype(np.int16) - bg.astype(np.int16)

    masks = [
        ((diff > BAR_CONTRAST).astype(np.uint8) * 255, "white"),
        ((diff < -BAR_CONTRAST).astype(np.uint8) * 255, "black"),
    ]

    # blank out the OCR text box (converted to ROI coordinates).
    # No padding on top: a thin line just above the text must not be cut.
    if exclude_rect is not None:
        ex0, ex1, ey0, ey1 = exclude_rect
        rx0, rx1 = max(0, ex0 - 4 - x_start), min(roi.shape[1], ex1 + 4 - x_start)
        ry0, ry1 = max(0, ey0 - y_start), min(roi.shape[0], ey1 + 4 - y_start)
        if rx1 > rx0 and ry1 > ry0:
            for m, _ in masks:
                m[ry0:ry1, rx0:rx1] = 0

    se = cv2.getStructuringElement
    candidates = []
    for mask, bar_type in masks:
        # keep only horizontal pieces
        thin = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, se(cv2.MORPH_RECT, (BAR_SEGMENT_PX, 1))
        )

        # erase thick blobs (legs, body): they survive a square opening, a bar does not
        t = BAR_MAX_THICKNESS_PX + 1
        thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se(cv2.MORPH_RECT, (t, t)))
        thick = cv2.dilate(thick, se(cv2.MORPH_RECT, (7, 7)))
        thin[thick > 0] = 0

        # bridge gaps along the bar (leg crossing it, noise) ...
        thin = cv2.morphologyEx(
            thin, cv2.MORPH_CLOSE, se(cv2.MORPH_RECT, (BAR_GAP_TOLERANCE_PX, 1))
        )
        # ... and join the two lines of a bar drawn as an outline (with end caps)
        thin = cv2.dilate(thin, se(cv2.MORPH_RECT, (1, 5)))

        n, _, stats, _ = cv2.connectedComponentsWithStats(thin)
        for i in range(1, n):
            x, y, w, h, _area = stats[i]
            h_real = max(1, int(h) - 4)  # remove the 5-px dilation
            if (
                w >= BAR_MIN_WIDTH_PX
                and h_real <= BAR_MAX_THICKNESS_PX
                and w / h_real >= BAR_MIN_ASPECT
            ):
                cy = y_start + y + h / 2
                score = w
                if ref_y is not None:
                    score = w / (1.0 + abs(cy - ref_y) / 30.0)
                candidates.append(
                    (
                        score,
                        int(w),
                        h_real,
                        bar_type,
                        int(x),
                        int(y) + (int(h) - h_real) // 2,
                    )
                )

    if not candidates:
        return None
    _, w, h, bar_type, bx, by = max(candidates)
    return {
        "width_px": w,
        "thickness_px": h,
        "type": bar_type,
        "x": x_start + bx,
        "y": y_start + by,
    }


def measure_scale_bar(gray, text_rect=None):
    """Returns (bar dict or None, where it was searched)."""
    H, W = gray.shape
    if text_rect is not None:
        xmin, xmax, ymin, ymax = text_rect
        bar = find_bar_by_contours(
            gray,
            max(0, xmin - TEXT_SEARCH_MARGIN_X),
            min(W, xmax + TEXT_SEARCH_MARGIN_X),
            max(0, ymin - TEXT_SEARCH_MARGIN_Y),
            min(H, ymax + TEXT_SEARCH_MARGIN_Y),
            ref_y=(ymin + ymax) / 2,
            exclude_rect=text_rect,
        )
        if bar:
            return bar, "near text"
    bar = find_bar_by_contours(gray, 0, W, int(H * 0.75), H, exclude_rect=text_rect)
    if bar:
        return bar, "bottom band"
    return None, None


CONFIGS = {
    "A_basic": {"fallback": False, "bar_method": "simple", "fix_ocr_slips": False},
    "B_fallback": {"fallback": True, "bar_method": "simple", "fix_ocr_slips": False},
    "C_full": {"fallback": True, "bar_method": "refined", "fix_ocr_slips": True},
}


USUAL_MANTISSAS = (1, 2, 2.5, 5)


def is_usual(value):
    """True if value = m x 10^n with m in USUAL_MANTISSAS (unit-independent)."""
    if not np.isfinite(value) or value <= 0:
        return False
    mantissa = value / 10 ** math.floor(math.log10(value))
    return any(abs(mantissa - m) < 1e-6 for m in USUAL_MANTISSAS)


DEFAULT_PRIOR_OTHER, DEFAULT_WEAK_FACTOR = 0.4, 0.3
DEFAULT_BOUNDS = (MIN_WIDTH_MM, MAX_WIDTH_MM)


def vote_readings(img_bgr, reader):
    """Keep every candidate reading of every
    variant with its implied image width, so the vote can be recounted with other weights."""
    W = img_bgr.shape[1]
    crop, info = crop_legend(img_bgr)
    variants = []
    for variant_name, variant in make_variants(crop).items():
        res = reader.readtext(variant, allowlist=ALLOWLIST, detail=1, paragraph=False)
        res = sorted(res, key=lambda r: r[0][0][0])
        texts = [r[1] for r in res]
        conf = float(np.mean([r[2] for r in res])) if res else 0.0
        cands = []
        for number, unit, comment in scale_candidates(texts):
            width = (
                image_width_mm(W, info["bar_px"], number, unit)
                if info["bar_px"]
                else None
            )
            cands.append((number, unit, comment, width))
        variants.append(
            {"name": variant_name, "conf": conf, "cands": cands, "texts": texts}
        )
    return {"W": W, "bar_px": info["bar_px"], "variants": variants}


def prior_weight_with(number, other):
    if number <= 0:
        return 0.1
    return 1.0 if is_usual(number) else other


def vote_from_readings(
    rd,
    prior_other=DEFAULT_PRIOR_OTHER,
    weak_factor=DEFAULT_WEAK_FACTOR,
    bounds=DEFAULT_BOUNDS,
):
    """Recount cached candidates for a given set of weights and width bounds."""
    votes, weak = Counter(), {}
    for v in rd["variants"]:
        for number, unit, comment, width in v["cands"]:
            if rd["bar_px"] and not (bounds[0] <= width <= bounds[1]):
                continue  # physically impossible
            votes[(number, unit)] += (
                v["conf"]
                * prior_weight_with(number, prior_other)
                * (weak_factor if comment else 1.0)
            )
            if comment:
                weak[(number, unit)] = comment
            break  # first plausible candidate only
    if not votes:
        return None
    ranking = votes.most_common()
    (number, unit), score = ranking[0]
    parts = ["vote fallback"]
    if (number, unit) in weak:
        parts.append(weak[(number, unit)])
    if len(ranking) > 1 and ranking[1][1] > 0.8 * score:
        parts.append("close result, please check")
    return (number, unit, "; ".join(parts))


def run_ocr(image_path, img, reader):
    entry = {
        "first": None,
        "first_texts": [],
        "first_error": "",
        "first_time": 0.0,
        "vote": None,
        "vote_texts": [],
        "vote_error": "",
        "vote_time": 0.0,
    }

    t0 = time.perf_counter()
    try:
        entry["first"], entry["first_texts"] = first_read(str(image_path), reader)
    except Exception as e:  # noqa: BLE001 - preserve per-image OCR failure diagnostics
        entry["first_error"] = f"original method crashed: {e}"
    entry["first_time"] = time.perf_counter() - t0

    first_ok = entry["first"] is not None and entry["first"][0] > 0
    if not first_ok:
        t0 = time.perf_counter()
        try:
            rd = vote_readings(img, reader)
            entry["readings"] = rd
            entry["vote"] = vote_from_readings(rd)
            texts = [" ".join(v["texts"]) for v in rd["variants"] if v["texts"]]
            entry["vote_texts"] = texts if entry["vote"] else sorted(set(texts))
        except Exception as e:  # noqa: BLE001 - preserve per-image OCR failure diagnostics
            entry["vote_error"] = f"vote fallback crashed: {e}"
        entry["vote_time"] = time.perf_counter() - t0

    return entry


def measure_bar(gray, text_rect, method):
    # Returns (bar dict or None, where it was found)
    if method == "refined":
        return measure_scale_bar(gray, text_rect)
    found = detect_scale_bar(gray)  # simple detector, bottom 25 % of the image
    if found is None:
        return None, None
    x0, x1, y = found
    return {
        "width_px": x1 - x0,
        "thickness_px": 1,
        "type": "simple",
        "x": x0,
        "y": y,
    }, "bottom band"


def extract_with_config(gray, filename, ocr, cfg, bounds=DEFAULT_BOUNDS):
    row = {c: "" for c in CSV_COLUMNS}
    row.update({"image": filename, "legend_source": "", "bar_where": "", "time_s": 0.0})

    W = gray.shape[1]
    result, text_rect = None, None
    texts_read = ocr["first_texts"]
    fallback_reason = ocr["first_error"]
    time_s = ocr["first_time"]

    # 1) Original method
    first = ocr["first"]
    if not fallback_reason:
        if first is None:
            fallback_reason = "original method found nothing"
        elif first[0] <= 0:
            fallback_reason = f"original method read {first[0]}"
        else:
            number, unit, comment, text_rect = first
            result = (number, unit, comment)
            row["legend_source"] = "original"

    # 2) Vote fallback
    vote_error = ""
    if result is None and cfg["fallback"]:
        time_s += ocr["vote_time"]
        vote_error = ocr["vote_error"]
        texts_read = texts_read or ocr["vote_texts"]
        vote_result = ocr["vote"]
        if vote_result and vote_result[0] > 0:
            number, unit, comment = vote_result
            result = (number, unit, join_comments(comment, f"({fallback_reason})"))
            text_rect = None
            row["legend_source"] = "vote"

    if result is None:
        row["comments"] = join_comments(
            "FAILED", fallback_reason, vote_error, f"texts read: {texts_read}"
        )
        row["time_s"] = time_s
        return row

    number, unit, comment = result
    unit = normalize_unit(unit)
    comments = [comment]

    # 3) Bar measurement, OCR slip correction, conversion
    t0 = time.perf_counter()
    bar, where = measure_bar(gray, text_rect, cfg["bar_method"])
    time_s += time.perf_counter() - t0
    if bar and cfg["fix_ocr_slips"]:
        number, unit, fix = fix_implausible_reading(
            W, bar["width_px"], number, unit, bounds
        )
        if fix:
            comments.append(fix)

    if bar and unit in UNIT_TO_MM:
        bar_px = bar["width_px"]
        length_mm = number * UNIT_TO_MM[unit]
        row["bar_px"] = bar_px
        row["px_per_mm"] = f"{bar_px / length_mm:.3f}"
        row["mm_per_px"] = f"{length_mm / bar_px:.6f}"
        comments.append(
            f"{bar['type']} bar found {where}, thickness {bar['thickness_px']} px"
        )
        width = image_width_mm(W, bar_px, number, unit)
        if not (bounds[0] <= width <= bounds[1]):
            comments.append(
                f"value implies an image width of {width:.1f} mm, please check"
            )
    elif bar:
        comments.append(
            f"bar measured ({bar['width_px']} px) but unit '{unit}' is unknown, no conversion"
        )
        row["bar_px"] = bar["width_px"]
    else:
        comments.append("scale bar not detected, no conversion")
    row["bar_where"] = where or ""

    row["number"] = number
    row["unit"] = unit
    row["comments"] = join_comments(*comments)
    row["time_s"] = time_s
    return row


def calibrate(path, reader, configs):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Unreadable image: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ocr = run_ocr(path, img, reader)
    rows = [
        dict(extract_with_config(gray, path.name, ocr, cfg), config=name)
        for name, cfg in configs.items()
    ]
    ocr["width_px"] = gray.shape[1]
    return rows, ocr


def extract(data_root: Path, output: Path, device="auto", limit=None):
    _, paths = image_index(data_root)
    groups = defaultdict(list)
    for filename in sorted(paths)[:limit]:
        match = re.match(PATTERN_COLLECTION, filename, re.IGNORECASE)
        groups[match.group(1).lower() if match else "unknown"].append(filename)
    output.mkdir(parents=True, exist_ok=False)
    reader = make_reader(device)
    for collection, files in sorted(groups.items()):
        print(f"{collection}: {len(files)} images", flush=True)
        with (output / f"scale_results_{collection}.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.DictWriter(
                stream, fieldnames=CSV_COLUMNS, extrasaction="ignore"
            )
            writer.writeheader()
            for filename in files:
                if collection == "unknown":
                    row = {
                        "image": filename,
                        "comments": "collection prefix not recognised, not processed",
                    }
                else:
                    rows, _ = calibrate(
                        paths[filename], reader, {"C_full": CONFIGS["C_full"]}
                    )
                    row = rows[0]
                writer.writerow(row)
                stream.flush()
    missing_report(output)


def missing_report(output):
    # Columns checked, with a readable meaning for a missing value
    COLUMNS = {
        "number": "text not read (number)",
        "unit": "text not read (unit)",
        "bar_px": "bar not detected",
        "px_per_mm": "no conversion",
        "mm_per_px": "no conversion (mm/px)",
    }
    # Text in the 'comments' column that flags an image for manual review
    CHECK_TEXT = "please check"

    rows = []
    for path in sorted(output.glob("scale_results_*.csv")):
        collection = path.stem[len("scale_results_") :]
        df = pd.read_csv(path, encoding="utf-8-sig")
        n = len(df)
        if n == 0:
            continue
        missing = {
            col: df[col].isna() | (df[col].astype(str).str.strip() == "")
            for col in COLUMNS
        }
        any_missing = (
            missing["number"]
            | missing["unit"]
            | missing["bar_px"]
            | missing["px_per_mm"]
        )
        to_check = (
            df["comments"].astype(str).str.contains(CHECK_TEXT, case=False, na=False)
        )
        stats = {"collection": collection, "n_images": n}
        stats.update({f"missing {col}": int(missing[col].sum()) for col in COLUMNS})
        stats["any missing"] = int(any_missing.sum())
        stats["please check"] = int(to_check.sum())
        rows.append(stats)

    report = pd.DataFrame(rows)
    total = report.drop(columns="collection").sum()
    total["collection"] = "TOTAL"
    report = pd.concat([report, total.to_frame().T], ignore_index=True)
    count_cols = [c for c in report.columns if c not in ("collection", "n_images")]
    for c in count_cols:  # counts -> percentages of the collection
        report[f"% {c}"] = (
            100 * report[c].astype(float) / report["n_images"].astype(float)
        ).round(1)
    report = report[["collection", "n_images"] + [f"% {c}" for c in count_cols]]
    print(report.to_string(index=False))
    report.to_csv(output / "missing_report.csv", index=False, encoding="utf-8-sig")
    print(f"Report saved to {output / 'missing_report.csv'}")


def scale_arguments(description, root, name):
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, default=root / "data")
    parser.add_argument(
        "--output",
        type=Path,
        help="New directory; existing outputs are never overwritten",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--smoke", action="store_true", help="Run on three images")
    sample.add_argument("--limit", type=int, help="Maximum number of images")
    args = parser.parse_args()
    if args.smoke:
        args.limit = 3
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output is None:
        args.output = (
            root / "results" / (name + (f"_sample_{args.limit}" if args.limit else ""))
        )
    if args.output.exists():
        parser.error(f"Choose a new --output directory: {args.output} already exists")
    return args
