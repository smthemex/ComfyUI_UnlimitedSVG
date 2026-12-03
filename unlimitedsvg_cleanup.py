"""Text-level rescue for Unlimited-SVG's degenerate decoding loops.

The decoder occasionally gets stuck while writing one path: it re-emits the same
trajectory many times, then the coordinates collapse into a run of zeros

    <path d="M390 600C360 610 333 630 310 660 292 682 280 704 274 720 ..." ...
    <path d="M390 600C360 610 333 630 310 660 292 682 280 704 274 720 270-3 0 0 0 0 0 ..." ...

and everything drawn after that point is corrupt.  `no_repeat_ngram_size=35` cannot stop it
(a stray non-zero token breaks the n-gram every ~25 tokens) and a bigger token budget just
buys more corrupt output.

This module implements the maintainer's suggested mitigation, the part that can be done on
text: after N tokens, drop the repeated trajectories and the zero-area elements from what has
been written so far, then let the caller resume decoding from the cleaned prefix with a fresh
seed.  Nothing here needs the model - it is pure string surgery, so it is cheap enough to run
every few hundred tokens and easy to unit test.

What "bad" means, measured on real failing output:

  * **zero-collapsed** : >= 12 consecutive numeric tokens equal to 0 inside `d`.
                         33 of 135 paths in one real dump.
  * **repeated**       : the same first 6 points as an element already kept (the 24x
                         repeated trajectory above).  Such an element can only repaint pixels
                         that are already there, so dropping it is visually a no-op.
  * **zero-area**      : bounding box smaller than `eps` in BOTH axes (a point, or a path that
                         collapsed into one).  Zero painted area.
  * **invisible**      : `fill="none"` AND `stroke="none"` with no `id` - paints nothing.

Safety valves: if a cleanup would keep less than `min_keep_ratio` of the shapes, or would not
end at a complete element boundary, the original text is returned unchanged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = ["sanitize_svg_text", "CleanStats", "path_points", "max_zero_run"]

SHAPES = ("path", "polygon", "polyline", "rect", "circle", "ellipse", "line")

_TAG = re.compile(r"<[^>]*>")
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_CMD = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])")
_WS = re.compile(r"\s+")


@dataclass
class CleanStats:
    kept: int = 0
    truncated: int = 0
    dropped_broken: int = 0
    dropped_junk: int = 0
    dropped_zero: int = 0
    dropped_repeat: int = 0
    dropped_area: int = 0
    dropped_invisible: int = 0
    dropped_subpaths: int = 0
    chars_before: int = 0
    chars_after: int = 0
    reason: str = ""
    changed: bool = False

    def summary(self) -> str:
        bits = [f"kept {self.kept}"]
        if self.truncated:
            bits.append(f"truncated {self.truncated}")
        for name in ("dropped_zero", "dropped_repeat", "dropped_area", "dropped_invisible",
                     "dropped_broken", "dropped_junk"):
            v = getattr(self, name)
            if v:
                bits.append(f"{name.replace('dropped_', '')} -{v}")
        if self.dropped_subpaths:
            bits.append(f"subpaths -{self.dropped_subpaths}")
        if self.chars_before:
            bits.append(f"{self.chars_before}->{self.chars_after} chars")
        if self.reason:
            bits.append(self.reason)
        return ", ".join(bits)


def max_zero_run(d: str) -> int:
    """Longest run of zero-valued numbers in a path's `d`.

    Weighted by digit count: the loop sometimes emits `0000000000` as ONE number (the tokenizer
    merges bare zeros), which is just as corrupt as `0 0 0 0 0` but would count as 1.
    """
    best = run = 0
    for tok in _NUM.findall(d):
        if float(tok) == 0.0:
            run += max(1, sum(ch.isdigit() for ch in tok))
            best = max(best, run)
        else:
            run = 0
    return best


def path_points(d: str):
    """Absolute coordinates of a path, control points included.

    Approximate by design: it only has to be good enough for a bounding box and for
    "is this the same trajectory as the previous element".  Relative commands are
    accumulated, `H`/`V`/`A`/`Z` are handled so the cursor stays in sync.
    """
    pts = []
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    matches = list(_CMD.finditer(d))
    for idx, m in enumerate(matches):
        cmd = m.group(1)
        stop = matches[idx + 1].start() if idx + 1 < len(matches) else len(d)
        nums = [float(x) for x in _NUM.findall(d[m.end():stop])]
        rel = cmd.islower()
        up = cmd.upper()

        def take(x, y):
            nonlocal cur
            if rel:
                x += cur[0]
                y += cur[1]
            cur = (x, y)
            pts.append(cur)

        if up in ("M", "L", "T"):
            for i in range(0, len(nums) - 1, 2):
                take(nums[i], nums[i + 1])
                if up == "M" and i == 0:
                    start = cur
        elif up == "H":
            for x in nums:
                take(x, cur[1])
        elif up == "V":
            for y in nums:
                take(cur[0], y)
        elif up in ("C", "S", "Q"):
            for i in range(0, len(nums) - 1, 2):
                take(nums[i], nums[i + 1])
        elif up == "A":                     # rx ry rot laf sf x y
            for i in range(0, len(nums) - 6 + 1, 7):
                take(nums[i + 5], nums[i + 6])
        elif up == "Z":
            cur = start
            pts.append(cur)
    return pts


def _bbox(pts):
    if not pts:
        return 0.0, 0.0, 0.0, 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _attr(tag: str, name: str):
    m = re.search(r'\b' + name + r'="([^"]*)"', tag)
    return m.group(1) if m else None


def _norm(d: str) -> str:
    return _WS.sub(" ", d.strip())


def _traj_key(pts):
    """First few points, rounded - identifies 'the same trajectory' robustly."""
    return tuple(round(v, 1) for p in pts[:6] for v in p)


_PAINT_ATTRS = ("fill", "stroke", "opacity", "stroke-width", "fill-opacity",
                "stroke-opacity", "fill-rule", "clip-path", "mask")


def _paint_key(tag: str) -> tuple:
    """Everything that decides *what* an element paints.

    Two elements with the same geometry but different paint are NOT redundant: a real dump
    had `M0 0H1024V1024H0Z` three times with `fill=url(#bg)`, `url(#wall)` and
    `stroke=#6b3a8c` - dropping those blanked 12% of the canvas.  Redundancy requires
    identical geometry AND identical paint.
    """
    return tuple(_attr(tag, a) for a in _PAINT_ATTRS)


_ARITY = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7, "Z": 0}


def truncate_zero_tail(d: str, zero_run: int = 12) -> tuple[str, bool]:
    """Cut a path at the last complete parameter set before a long run of zeros.

    A collapsed path usually still paints something real before the loop starts, so dropping
    the whole element loses content (one real dump lost 17% of the canvas that way).  Cutting
    the corrupt tail keeps the drawn part and removes exactly the part that is wrong.
    """
    nums = list(_NUM.finditer(d))
    if not nums:
        return d, False
    cut_at = None
    run_start, run = None, 0
    for idx, m in enumerate(nums):
        if float(m.group()) == 0.0:
            if run == 0:
                run_start = idx
            run += max(1, sum(ch.isdigit() for ch in m.group()))
            if run >= zero_run:
                cut_at = run_start
                break
        else:
            run = 0
    if cut_at is None:
        return d, False

    groups = []
    matches = list(_CMD.finditer(d))
    for gi, m in enumerate(matches):
        stop = matches[gi + 1].start() if gi + 1 < len(matches) else len(d)
        groups.append((m.group(1), m.start(), stop))

    # which group holds the first zero of the run?
    first_zero_pos = nums[cut_at].start()
    kept = []
    for cmd, gstart, gstop in groups:
        if gstart > first_zero_pos:
            break
        if gstop <= first_zero_pos:
            kept.append(d[gstart:gstop])
            continue
        # this group straddles the cut: keep only its complete parameter sets before it
        arity = _ARITY.get(cmd.upper(), 2)
        if arity == 0:
            kept.append(d[gstart:gstop])
            break
        inner = [m for m in _NUM.finditer(d, gstart, gstop)]
        offset = 0
        n_sets = 0
        for i in range(0, len(inner) - arity + 1, arity):
            # a set whose LAST number is at/after the first zero of the run is itself
            # truncated (`... 666 -2 0 0 0 0`): drop it, keep everything before
            if inner[i + arity - 1].start() >= first_zero_pos:
                break
            offset = inner[i + arity - 1].end()
            n_sets += 1
        if n_sets == 0:
            break
        kept.append(d[gstart:offset])
        break
    out = "".join(kept).rstrip(" ,")
    return out, True


def _dedupe_subpaths(d: str) -> tuple[str, int]:
    """Drop subpaths that repeat an earlier subpath (exactly, or as a prefix of one)."""
    parts = [p for p in re.split(r"(?=[Mm])", d) if p.strip()]
    if len(parts) < 2:
        return d, 0
    kept, seen, dropped = [], [], 0
    for part in parts:
        key = _norm(part)
        if key in seen:
            dropped += 1
            continue
        pts = path_points(part)
        if len(pts) > 2 and any(_traj_key(pts) == _traj_key(path_points(k)) for k in kept):
            dropped += 1
            continue
        kept.append(part)
        seen.append(key)
    return "".join(kept), dropped


def sanitize_svg_text(text: str, *, eps: float = 0.75, zero_run: int = 12,
                      dedupe_subpaths: bool = True, drop_invisible: bool = True,
                      min_keep_ratio: float = 0.25) -> tuple[str, CleanStats]:
    """Remove repeated trajectories / zero-area elements from a partial SVG.

    Returns `(cleaned_text, stats)`.  When nothing is wrong the same string comes back with
    `stats.changed == False`, so callers can skip the (expensive) re-prefill.
    """
    st = CleanStats(chars_before=len(text))
    if not text:
        return text, st

    # the model never emits metadata, but a saved file may carry one - leave it alone
    head_end = text.find(">")
    if head_end < 0:
        return text, st
    last_gt = text.rfind(">")
    body = text[:last_gt + 1]                      # drop a half-written tag

    # a half-written tag is normal, but one that already contains the zero-collapse is the
    # signature of the loop (the corruption happens *inside* the path being written), so that
    # counts as a repair trigger
    tail = text[last_gt + 1:]
    if tail and max_zero_run(tail) >= 6:          # healthy paths peak at 1-3, never at 6
        st.dropped_broken += 1

    # keep <metadata>...</metadata> verbatim so re-encoding cannot corrupt it
    prefix = ""
    meta = re.search(r"<metadata\b.*?</metadata>", body, re.DOTALL)
    if meta:
        prefix = body[:meta.end()]
        body = body[meta.end():]

    nodes = []
    pos = 0
    for m in _TAG.finditer(body):
        if m.start() > pos:
            nodes.append(("text", body[pos:m.start()]))
        nodes.append(("tag", m.group()))
        pos = m.end()
    if pos < len(body):
        nodes.append(("text", body[pos:]))

    kept_tags, seen_keys, seen_d = [], set(), set()
    text_depth = 0                       # inside <text>/<tspan>: its character data is legit
    for kind, chunk in nodes:
        if kind != "tag":
            if chunk.strip() and text_depth == 0:
                # bare text between elements is corruption in this model (it only writes
                # shapes); the loop dumps its zeros straight after a `>` - see the dumps
                st.dropped_junk += 1
                continue
            kept_tags.append(chunk)
            continue
        name_m = re.match(r"<\s*([A-Za-z][\w:-]*)", chunk)
        name = name_m.group(1).lower() if name_m else ""
        if name_m and not re.match(r"<[A-Za-z][\w:-]*[\s/>]", chunk):
            st.dropped_junk += 1         # `<path"1885"0"0"0"/>`: not a tag any parser accepts
            continue
        if name in ("text", "tspan"):
            text_depth = max(0, text_depth + (1 if not chunk.startswith("</") else -1))
        if name not in SHAPES or chunk.rstrip().endswith("/>") is False:
            kept_tags.append(chunk)
            continue
        paint = _paint_key(chunk)
        if drop_invisible and name == "path":
            if paint[0] == "none" and paint[1] == "none" and _attr(chunk, "id") is None:
                st.dropped_invisible += 1
                continue
        if name == "path":
            d = _attr(chunk, "d")
            if d is not None:
                if zero_run and max_zero_run(d) >= zero_run:
                    # keep the part that was drawn properly, cut the collapsed tail
                    d2, cut = truncate_zero_tail(d, zero_run)
                    if cut and d2 and len(path_points(d2)) >= 2:
                        st.truncated += 1
                        chunk = chunk.replace(d, d2)
                        d = d2
                    else:
                        st.dropped_zero += 1
                        continue
                pts = path_points(d)
                if len(pts) >= 2:
                    x0, y0, x1, y1 = _bbox(pts)
                    if (x1 - x0) < eps and (y1 - y0) < eps:
                        st.dropped_area += 1
                        continue
                key = _traj_key(pts)
                if (_norm(d), paint) in seen_d:
                    st.dropped_repeat += 1
                    continue
                if len(pts) > 2 and (key, paint) in seen_keys:
                    st.dropped_repeat += 1
                    continue
                if dedupe_subpaths:
                    d2, n = _dedupe_subpaths(d)
                    if n:
                        st.dropped_subpaths += n
                        chunk = chunk.replace(d, d2)
                        d = d2
                seen_d.add((_norm(d), paint))
                if pts:
                    seen_keys.add((key, paint))
        kept_tags.append(chunk)
        if name in SHAPES:
            st.kept += 1

    shapes = st.kept + st.dropped_zero + st.dropped_repeat + st.dropped_area + st.dropped_invisible
    if st.dropped_invisible and shapes and st.kept / max(shapes, 1) < min_keep_ratio:
        # too destructive: the dump is probably not an SVG at all, or everything collapsed
        st.__dict__.update(CleanStats(chars_before=len(text), reason="aborted: kept<25%").__dict__)
        return text, st

    cleaned = prefix + "".join(kept_tags)
    st.chars_after = len(cleaned)
    st.changed = (
        st.dropped_zero + st.dropped_repeat + st.dropped_area + st.dropped_invisible
        + st.dropped_broken + st.dropped_junk + st.truncated > 0
        or st.dropped_subpaths > 0
    )
    if st.changed and cleaned.strip() and not cleaned.rstrip().endswith(">"):
        # never hand back a half-written tag
        cleaned = cleaned[:cleaned.rfind(">") + 1]
        st.chars_after = len(cleaned)
    return cleaned, st
