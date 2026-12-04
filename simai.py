"""simai (maimai) chart <-> timed notes <-> tokens.

parse_maidata(text, timings)   -> ({diff_index: [Note]}, header fields, [errors])  (seconds, &first applied)
parse_chart(body, first, bpms) -> [Note]        (bpms: optional list, gets (time, bpm) per BPM change)
notes_to_tokens(notes)         -> [str]
tokens_to_notes(tokens)        -> [Note]
notes_to_simai(notes, bpm)     -> simai body (beat grid like official charts, round-trips through parse_chart)

Known lossy spots (ponytail, fine for training):
  - chained slides with per-segment durations keep only the total duration
  - pseudo-each (`) is treated as plain each
  - <HS*x> / <SV*x> speed tags and comments are dropped
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

Q = 0.01  # token time resolution, seconds
SHAPES = ["pp", "qq", "-", ">", "<", "^", "v", "p", "q", "s", "z", "w", "V"]
SLIDE_MARKS = "-^v<>Vpqszw"
STAR_FLAGS = "$@?!"  # $ star look, @ ?, ? / ! slide without star tap


@dataclass
class Slide:
    segs: list  # [(shape, end, mid)]   mid only for V
    wait: float
    dur: float
    brk: bool = False


@dataclass
class Note:
    t: float
    kind: str               # tap hold touch thold slide
    pos: str                # "1".."8" or touch zone "A1".."E8", "C"
    dur: float = 0.0        # hold / touch hold
    brk: bool = False
    ex: bool = False
    fw: bool = False        # touch firework
    flags: str = ""         # star flags for slide/tap
    slides: list = field(default_factory=list)

    def key(self):
        r = lambda x: round(x / Q)
        sl = tuple((tuple(s.segs), r(s.wait), r(s.dur), s.brk) for s in self.slides)
        return (r(self.t), self.kind, self.pos, r(self.dur), self.brk, self.ex, self.fw,
                "".join(sorted(self.flags)), sl)


# ── parsing ─────────────────────────────────────────────────────────────

def parse_maidata(text: str, timings: dict | None = None) -> dict:
    fields, key = {}, None
    for line in text.replace("\r", "").split("\n"):
        m = re.match(r"&([^=]+)=(.*)", line)
        if m:
            key = m.group(1).strip()
            fields[key] = m.group(2)
        elif key:
            fields[key] += "\n" + line
    first = float(fields.get("first", "0").strip() or 0)
    out, errors = {}, []
    for k, v in fields.items():
        m = re.fullmatch(r"inote_(\d+)", k)
        if m and v.strip():
            f = fields.get(f"first_{m.group(1)}", "").strip()
            try:
                bpms = timings.setdefault(int(m.group(1)), []) if timings is not None else None
                out[int(m.group(1))] = parse_chart(v, float(f) if f else first, bpms)
            except Exception as e:  # skip just this difficulty
                errors.append(f"inote_{m.group(1)}: {e}")
    return out, fields, errors


def _bracket(s: str, bpm: float):
    """[...] content -> (wait, dur) seconds."""
    def frac(x, b):
        a, n = x.split(":")
        return 240.0 / b / float(a) * float(n)
    if "##" in s:
        w, d = s.split("##", 1)
        wait = float(w)
        if ":" in d:
            b, _, d = d.rpartition("#")
            return wait, frac(d, float(b) if b else bpm)
        return wait, float(d)
    if "#" in s:
        b, d = s.split("#", 1)
        b = float(b) if b else bpm
        return 60.0 / b, frac(d, b) if ":" in d else float(d)
    return 60.0 / bpm, frac(s, bpm)


def _note(tok: str, t: float, bpm: float) -> list:
    """one note text -> [Note]  (a list because "71h[4:1]" means tap 7 + hold 1)"""
    if len(tok) > 1 and tok[0].isdigit() and tok[1].isdigit():
        return _note(tok[0], t, bpm) + _note(tok[1:], t, bpm)
    if tok[0] in "abcde":
        tok = tok[0].upper() + tok[1:]
    i = 0

    def take_bracket():
        nonlocal i
        j = tok.index("]", i)
        r = _bracket(tok[i + 1:j], bpm)
        i = j + 1
        return r

    if tok[0] in "ABCDE":
        pos = tok[0]
        i = 1
        if i < len(tok) and tok[i].isdigit():
            pos += tok[i]
            i += 1
        if pos in ("C1", "C2"):
            pos = "C"
        n = Note(t, "touch", pos)
        while i < len(tok):
            c = tok[i]
            i += 1
            if c == "f": n.fw = True
            elif c == "b": n.brk = True
            elif c == "x": n.ex = True
            elif c == "h": n.kind = "thold"
            elif c == "[":
                i -= 1
                n.dur = take_bracket()[1]
            else:
                raise ValueError(f"touch {tok!r}")
        return [n]

    if not tok[0].isdigit() or tok[0] in "09":
        raise ValueError(f"note {tok!r}")
    if any(c in tok for c in SLIDE_MARKS):
        return [_slide(tok, t, bpm)]
    n = Note(t, "tap", tok[0])
    i = 1
    while i < len(tok):
        c = tok[i]
        i += 1
        if c == "b": n.brk = True
        elif c == "x": n.ex = True
        elif c == "h": n.kind = "hold"
        elif c == "[" and n.kind == "hold":
            i -= 1
            n.dur = take_bracket()[1]
        elif c in STAR_FLAGS: n.flags += c
        else:
            raise ValueError(f"tap {tok!r}")
    return [n]


def _slide(tok: str, t: float, bpm: float) -> Note:
    """Follows MajdataPlay (MajSimai SimaiHelper + NoteLoader.CreateSlideGroup):
    b/x/$/?/! may sit anywhere; b right before [ or at the end = break slide, any other b = break star;
    a chain is timed either once at the end or on every segment."""
    n = Note(t, "slide", tok[0])
    for k, part in enumerate(tok.split("*")):
        if k == 0:
            part = part[1:]
            n.ex = "x" in part
            n.flags = re.sub(r"[^$@?!]", "", part)
        brk = False
        for m in re.finditer("b", part):
            if m.end() == len(part) or part[m.end()] == "[":
                brk = True
            elif k == 0:
                n.brk = True
        part = re.sub(r"[bx$@?!]", "", part)
        segs, waits, durs, i = [], [], [], 0
        while i < len(part):
            sh = part[i:i + 2] if part[i:i + 2] in ("pp", "qq") else part[i]
            if sh not in SHAPES:
                raise ValueError(f"slide chain {tok!r}")  # MajdataPlay: SLIDE CHAIN ERROR
            i += len(sh)
            mid = None
            if sh == "V":
                mid, i = part[i], i + 1
            end, i = part[i:i + 1], i + 1
            if not end.isdigit() or (mid is not None and not mid.isdigit()):
                raise ValueError(f"slide end {tok!r}")
            segs.append((sh, end, mid))
            if part[i:i + 1] == "[":
                j = part.index("]", i)
                w, d = _bracket(part[i + 1:j], bpm)
                waits.append(w)
                durs.append(d)
                i = j + 1
        if not durs or (len(durs) != len(segs) and len(durs) != 1) or (len(durs) == 1 and i < len(part)):
            raise ValueError(f"slide timing {tok!r}")
        if len(durs) == 1 and len(segs) > 1 and not part.endswith("]"):
            raise ValueError(f"slide timing {tok!r}")
        n.slides.append(Slide(segs, waits[0], sum(durs), brk))
    return n


_GROUP_META = re.compile(r"\(([\d.]+)\)|\{([^}]*)\}|<[A-Za-z]{2}\*[^>]*>")  # only <HS*x>/<SV*x>; a bare <..> is a slide


def parse_chart(body: str, first: float = 0.0, bpms: list | None = None) -> list:
    body = re.sub(r"\|\|[^\n]*", "", body)
    body = re.sub(r"\s+", "", body)
    notes, t, bpm, step = [], first, None, None
    for grp in body.split(","):
        def meta(m):
            nonlocal bpm, step
            if m.group(1):
                bpm = float(m.group(1))
                if bpms is not None and (not bpms or bpms[-1][1] != bpm):
                    bpms.append((t, bpm))
            elif m.group(2) is not None:
                v = m.group(2)
                step = ("abs", float(v[1:])) if v.startswith("#") else ("div", float(v))
            return ""
        grp = _GROUP_META.sub(meta, grp)
        if grp and grp != "E":
            if bpm is None:
                raise ValueError("note before bpm")
            # "12" shorthand = 1/2 each, only when all buttons
            parts = list(grp) if grp.isdigit() and len(grp) > 1 else re.split(r"[/`]", grp)
            for p in parts:
                if p:
                    notes += _note(p, t, bpm)
        if bpm is not None:
            if step is None or step[0] == "div":
                t += 240.0 / bpm / (step[1] if step else 4)
            else:
                t += step[1]
    return notes


# ── tokens ──────────────────────────────────────────────────────────────

def _q(x):
    return max(0, round(x / Q))


def notes_to_tokens(notes: list) -> list:
    out, last = [], None
    for n in sorted(notes, key=lambda n: (n.t, n.kind, n.pos)):
        if last != _q(n.t):
            last = _q(n.t)
            out.append(f"T{last}")
        if n.kind in ("touch", "thold"):
            out.append(f"TOUCH_{n.pos}")
        else:
            out.append(f"{n.kind.upper()}_{n.pos}")
        out += ["BRK"] * n.brk + ["EX"] * n.ex + ["FW"] * n.fw
        out += [f"F{c}" for c in sorted(n.flags)]
        if n.kind in ("hold", "thold"):
            out.append(f"D{_q(n.dur)}")
        for s in n.slides:
            out.append("SLIDE")
            for sh, end, mid in s.segs:
                out.append(f"S{sh}")
                if mid:
                    out.append(f"M{mid}")
                out.append(f"E{end}")
            out += [f"W{_q(s.wait)}", f"D{_q(s.dur)}"] + ["SBRK"] * s.brk
    return out


def tokens_to_notes(tokens: list) -> list:
    notes, t, n, s = [], 0.0, None, None
    for tok in tokens:
        if tok[0] == "T" and tok[1:].isdigit():
            t = int(tok[1:]) * Q
        elif tok.startswith(("TAP_", "HOLD_", "SLIDE_", "TOUCH_")):
            kind, pos = tok.split("_", 1)
            n = Note(t, kind.lower(), pos)
            notes.append(n)
            s = None
        elif tok == "BRK": n.brk = True
        elif tok == "EX": n.ex = True
        elif tok == "FW": n.fw = True
        elif tok[0] == "F": n.flags += tok[1]
        elif tok == "SLIDE":
            s = Slide([], 0.0, 0.0)
            n.slides.append(s)
        elif tok == "SBRK": s.brk = True
        elif tok[0] == "S": s.segs.append([tok[1:], None, None])
        elif tok[0] == "M": s.segs[-1][2] = tok[1]
        elif tok[0] == "E": s.segs[-1][1] = tok[1]
        elif tok[0] == "W": s.wait = int(tok[1:]) * Q
        elif tok[0] == "D":
            if s is not None:
                s.dur = int(tok[1:]) * Q
            else:
                n.dur = int(tok[1:]) * Q
                if n.kind == "touch":
                    n.kind = "thold"
        else:
            raise ValueError(tok)
    for n in notes:
        for s in n.slides:
            s.segs = [tuple(x) for x in s.segs]
    return notes


def valid_slide(start: str, sl: Slide) -> bool:
    """Check slide grammar and geometry against MajdataPlay's SimaiSlideTranslator rules."""
    if len(start) != 1 or not ("1" <= start <= "8") or not sl.segs:
        return False
    cur = int(start)
    for sh, end, mid in sl.segs:
        if sh not in SHAPES or end is None or len(end) != 1 or not ("1" <= end <= "8"):
            return False
        if sh == "w" and len(sl.segs) > 1:
            return False
        re_ = (int(end) - cur) % 8
        if sh == "V":
            if mid is None or len(mid) != 1 or not ("1" <= mid <= "8"):
                return False
            rt = (int(mid) - cur) % 8
            if rt not in (2, 6):
                return False
            if not (1 <= re_ <= 4 if rt == 6 else re_ >= 4):
                return False
        else:
            if mid is not None:
                return False
            if sh == "-" and not (2 <= re_ <= 6):
                return False
            if sh in ("^", "v") and re_ in (0, 4):
                return False
            if sh in ("s", "z", "w") and re_ != 4:
                return False
        cur = int(end)
    return True


def valid_note(n: Note) -> bool:
    if n.kind == "slide":
        return bool(n.slides) and all(valid_slide(n.pos, sl) for sl in n.slides)
    return not n.slides


# ── back to simai ───────────────────────────────────────────────────────

def _note_text(n: Note) -> str:
    f = "b" * n.brk + "x" * n.ex
    if n.kind in ("touch", "thold"):
        return n.pos + "f" * n.fw + f + (f"h[#{n.dur:.6f}]" if n.kind == "thold" else "")
    s = n.pos + f + n.flags
    if n.kind == "hold":
        return s + f"h[#{n.dur:.6f}]"
    parts = []
    for sl in n.slides:
        segs = "".join(sh + (mid or "") + end for sh, end, mid in sl.segs)
        parts.append(f"{segs}[{sl.wait:.6f}##{sl.dur:.6f}]" + "b" * sl.brk)
    return s + "*".join(parts)


DIVS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384)


def notes_to_simai(notes: list, bpm: float = 120.0, tol: float = 1e-4) -> str:
    """beat-grid simai like official charts: (bpm){d}1,,2, ... Each gap = k steps of {d} at the song's bpm when that lands
    within tol of the note; positions follow what was written, so rounding never accumulates. A gap off that grid
    (tempo changes, unsnapped notes) becomes a one-off (60/gap){4} step (one beat = the gap, exact), then the bpm returns.
    Holds/slides stay in absolute seconds, so the extra tempo marks move nothing.
    ponytail: single-bpm grid; a song with real tempo changes writes its other sections as one-off steps (correct, ugly)."""
    groups = {}
    for n in notes:
        groups.setdefault(_q(n.t), []).append(n)
    keys = sorted(groups)
    items = [("/".join(_note_text(n) for n in groups[k]), max(0.0, round(min(n.t for n in groups[k]), 6))) for k in keys]
    if items and items[0][1] > 0:
        items.insert(0, ("", 0.0))
    out, cur_b, cur_d, pos = [f"({bpm:g})"], bpm, None, 0.0
    for (text, _), nxt in zip(items, items[1:] + [None]):
        if nxt is None:
            out.append(text + ",E")
            break
        gap = nxt[1] - pos
        for d in ([cur_d] if cur_d else []) + [x for x in DIVS if x != cur_d]:
            step = 240.0 / (bpm * d)
            k = round(gap / step)
            if k >= 1 and abs(k * step - gap) <= tol:
                decl = (f"({bpm:g})" if cur_b != bpm else "") + (f"{{{d}}}" if (d, cur_b) != (cur_d, bpm) else "")
                out.append(decl + text + "," * k)
                cur_b, cur_d, pos = bpm, d, pos + k * step
                break
        else:   # off the grid: one beat = this gap
            b = float(f"{60.0 / gap:.9g}")
            out.append(f"({b:.9g}){{4}}" + text + ",")
            cur_b, cur_d, pos = b, 4, pos + 60.0 / b
    return "".join(out)


# ── D4 symmetries (90 deg rotations + axis/diag mirrors, keeps vertical/horizontal double families) ──

D4_NAMES = ("same", "rot90", "rot180", "rot270", "diag1", "mirrorH", "diag5", "mirrorV")
_D4_UPPER = frozenset((7, 8, 1, 2))
_D4_CHIRAL = {"p": "q", "q": "p", "pp": "qq", "qq": "pp", "s": "z", "z": "s"}


def d4_btn(p: int, g: int) -> int:
    """Button / A,B touch position 1..8 under D4 element g (0..7, same order as mai.D4)."""
    return (p - 1 + 2 * g) % 8 + 1 if g < 4 else (2 * (g - 4) + 2 - p) % 8 + 1


def d4_de(p: int, g: int) -> int:
    """D,E touch position 1..8 (D1/E1 at top, offset -22.5 deg from A1/B1) under D4 element g."""
    return (p - 1 + 2 * g) % 8 + 1 if g < 4 else (2 * (g - 4) + 3 - p) % 8 + 1


def d4_inv(g: int) -> int:
    return (-g) % 4 if g < 4 else g


def d4_compose(b: int, a: int) -> int:
    """D4 element for applying a, then b."""
    ma, ra = (0, a) if a < 4 else (1, (a - 3) % 4)
    mb, rb = (0, b) if b < 4 else (1, (b - 3) % 4)
    m = ma ^ mb
    r = (rb + (-ra if mb else ra)) % 4
    return r if not m else (r - 1) % 4 + 4


def d4_pos(pos: str, g: int) -> str:
    if g == 0 or pos == "C":
        return pos
    if len(pos) == 1 and "1" <= pos <= "8":
        return str(d4_btn(int(pos), g))
    if len(pos) == 2 and pos[0] in "ABDE" and "1" <= pos[1] <= "8":
        return pos[0] + str((d4_btn if pos[0] in "AB" else d4_de)(int(pos[1]), g))
    return pos   # malformed fan typos (e.g. A, C8) stay unchanged


def d4_shape(sh: str, start: int, g: int) -> str:
    """Slide shape under D4 element g given the segment's original start button (1..8).
    MajdataPlay SimaiSlideTranslator: > is CW on upper half {7,8,1,2} and CCW on {3,4,5,6} (< opposite),
    so </> flips iff mirror XOR (upper-half membership changes). p/q, pp/qq, s/z flip on mirror."""
    if g == 0:
        return sh
    mir = g >= 4
    if sh in ("<", ">"):
        flip = mir ^ ((start in _D4_UPPER) != (d4_btn(start, g) in _D4_UPPER))
        return ("<" if sh == ">" else ">") if flip else sh
    return _D4_CHIRAL.get(sh, sh) if mir else sh


def d4_note(n: Note, g: int) -> Note:
    slides = []
    for sl in n.slides:
        cur, segs = int(n.pos), []
        for sh, end, mid in sl.segs:
            nsh = d4_shape(sh, cur, g)
            nend = str(d4_btn(int(end), g))
            nmid = str(d4_btn(int(mid), g)) if mid is not None else None
            segs.append((nsh, nend, nmid))
            cur = int(end)
        slides.append(Slide(segs, sl.wait, sl.dur, sl.brk))
    return Note(n.t, n.kind, d4_pos(n.pos, g), n.dur, n.brk, n.ex, n.fw, n.flags, slides)


def d4_notes(notes: list, g: int) -> list:
    return [d4_note(n, g) for n in notes]


def _d4_tok_static(tok: str, g: int) -> str:
    if g == 0:
        return tok
    if tok.startswith(("TAP_", "HOLD_", "SLIDE_", "TOUCH_")):
        kd, pos = tok.split("_", 1)
        return f"{kd}_{d4_pos(pos, g)}"
    if len(tok) == 2 and tok[0] in "EM" and "1" <= tok[1] <= "8":
        return tok[0] + str(d4_btn(int(tok[1]), g))
    if g >= 4 and len(tok) >= 2 and tok[0] == "S" and tok[1:] in _D4_CHIRAL:
        return "S" + _D4_CHIRAL[tok[1:]]
    return tok


def d4_note_tokens(toks: list, g: int) -> list:
    """Transform one note's string tokens (without T)."""
    if g == 0 or not toks:
        return list(toks)
    if not toks[0].startswith("SLIDE_"):
        return [_d4_tok_static(t, g) for t in toks]
    head = cur = int(toks[0].split("_", 1)[1])
    out = [_d4_tok_static(toks[0], g)]
    for t in toks[1:]:
        if t == "SLIDE":
            cur = head
            out.append(t)
        elif t in ("S<", "S>"):
            out.append("S" + d4_shape(t[1:], cur, g))
        elif len(t) == 2 and t[0] == "E" and "1" <= t[1] <= "8":
            cur = int(t[1])
            out.append(_d4_tok_static(t, g))
        else:
            out.append(_d4_tok_static(t, g))
    return out


def _note_tok_sort_key(toks: list):
    kd, pos = toks[0].split("_", 1)
    kd = kd.lower()
    if kd == "touch" and any(len(t) > 1 and t[0] == "D" and t[1:].isdigit() for t in toks[1:]):
        kd = "thold"
    return (kd, pos)


def d4_tokens(tokens: list, g: int) -> list:
    """Transform a full notes_to_tokens stream, re-sorting notes within each T group canonically."""
    if g == 0:
        return list(tokens)
    out, grp, cur = [], [], None
    def flush():
        if cur is not None:
            grp.append(d4_note_tokens(cur, g))
        if grp:
            grp.sort(key=_note_tok_sort_key)
            for nt in grp:
                out.extend(nt)
            grp.clear()
    for tok in tokens:
        if tok[0] == "T" and tok[1:].isdigit():
            flush(); cur = None
            out.append(tok)
        elif tok.startswith(("TAP_", "HOLD_", "SLIDE_", "TOUCH_")):
            if cur is not None:
                grp.append(d4_note_tokens(cur, g))
            cur = [tok]
        else:
            cur.append(tok)
    flush()
    return out


class D4Vocab:
    """Precomputed D4 lookup tables over mai.py's `new` token vocabulary (int indices)."""
    def __init__(self, new: list):
        ix = {t: i for i, t in enumerate(new)}
        self.base = [[ix.get(_d4_tok_static(t, g), i) for i, t in enumerate(new)] for g in range(8)]
        self.slide_head = {ix[f"SLIDE_{p}"]: p for p in range(1, 9) if f"SLIDE_{p}" in ix}
        self.slide_sep = ix.get("SLIDE", -1)
        self.end_btn = {ix[f"E{p}"]: p for p in range(1, 9) if f"E{p}" in ix}
        self.s_lt, self.s_gt = ix.get("S<", -1), ix.get("S>", -1)
        self.flip_arc = [
            tuple((g >= 4) ^ ((p in _D4_UPPER) != (d4_btn(p, g) in _D4_UPPER)) if p else False for p in range(9))
            for g in range(8)
        ]
        self.is_dur = [bool(re.fullmatch(r"D\d+", t)) for t in new]
        self.head_key = [None] * len(new)
        for i, t in enumerate(new):
            if t.startswith(("TAP_", "HOLD_", "SLIDE_", "TOUCH_")):
                kd, pos = t.split("_", 1)
                self.head_key[i] = (kd.lower(), pos)

    def map_note(self, toks, g: int) -> list:
        if g == 0:
            return list(toks)
        tbl = self.base[g]
        t0 = int(toks[0])
        if t0 not in self.slide_head:
            return [tbl[int(x)] for x in toks]
        head = cur = self.slide_head[t0]
        fa = self.flip_arc[g]
        out = [tbl[t0]]
        for x in toks[1:]:
            xi = int(x)
            if xi == self.slide_sep:
                cur = head
                out.append(xi)
            elif xi == self.s_lt:
                out.append(self.s_gt if fa[cur] and self.s_gt >= 0 else xi)
            elif xi == self.s_gt:
                out.append(self.s_lt if fa[cur] and self.s_lt >= 0 else xi)
            elif xi in self.end_btn:
                cur = self.end_btn[xi]
                out.append(tbl[xi])
            else:
                out.append(tbl[xi])
        return out

    def sort_key(self, toks):
        hk = self.head_key[toks[0]]
        if hk is None:
            return ("", "")
        if hk[0] == "touch" and any(self.is_dur[x] for x in toks[1:]):
            return ("thold", hk[1])
        return hk


if __name__ == "__main__":
    import sys
    from pathlib import Path
    # self-check on a hand-written chart covering every note type
    demo = ("(120){4}1,2b/3x,4h[4:1],5-1[8:1],6b-2[4:1]*>4[4:1]b,7V53[160#8:3],"
            "8?pp3[1.5##0.5],1$,Cf,B4h[2:1],E3/D8,(240){8}12,{#0.25}1q5-2[4:1],E")
    ns = parse_chart(demo)
    assert [n.kind for n in ns] == ["tap", "tap", "tap", "hold", "slide", "slide", "slide",
                                    "slide", "tap", "touch", "thold", "touch", "touch", "tap",
                                    "tap", "slide"], [n.kind for n in ns]
    assert ns[3].dur == 0.5 and ns[4].slides[0].dur == 0.25 and ns[4].slides[0].wait == 0.5
    assert len(ns[5].slides) == 2 and ns[5].slides[1].brk and ns[5].brk
    assert ns[6].slides[0].segs == [("V", "3", "5")] and abs(ns[6].slides[0].wait - 0.375) < 1e-9
    assert ns[7].flags == "?" and ns[7].slides[0].wait == 1.5
    assert abs(ns[14].t - 5.5) < 1e-9 and abs(ns[15].t - 5.625) < 1e-9

    def roundtrip(notes):
        a = sorted(n.key() for n in notes)
        b = sorted(n.key() for n in tokens_to_notes(notes_to_tokens(notes)))
        k = lambda n: (round(round(n.t, 6) / Q),) + n.key()[1:]   # writer keeps exact t: bin-edge float noise must not flip
        c = sorted(k(n) for n in parse_chart(notes_to_simai(notes)))
        return a == b, sorted(k(n) for n in notes) == c

    assert roundtrip(ns) == (True, True)
    # D4 self-check on demo chart (covers tap, hold, break, ex, touch A/B/C/D/E, thold, slides -, >, <, ^, v, V, p, q, pp, qq, s, z, w, *, chains)
    demo_d4 = demo[:-1] + "1^3[4:1],2p5[4:1],3q6[4:1],4qq8[4:1],5s1[4:1],6z2[4:1],7w3[4:1],1v2[4:1],1-3>5<7[4:1],1V35>7[4:1]*V75<3[4:1],E"
    ns2 = parse_chart(demo_d4)
    for g in range(8):
        t_ns = d4_notes(ns2, g)
        assert [n.key() for n in d4_notes(t_ns, d4_inv(g))] == [n.key() for n in ns2], g
        assert roundtrip(t_ns) == (True, True), g
        assert d4_tokens(notes_to_tokens(ns2), g) == notes_to_tokens(t_ns), g
    for a in range(8):
        for b in range(8):
            assert [n.key() for n in d4_notes(d4_notes(ns2, a), b)] == [n.key() for n in d4_notes(ns2, d4_compose(b, a))], (a, b)
    assert d4_pos("D1", 7) == "D1" and d4_pos("D2", 7) == "D8" and d4_pos("D3", 5) == "D3" and d4_pos("C", 7) == "C"
    assert d4_shape(">", 1, 1) == "<" and d4_shape(">", 7, 1) == ">" and d4_shape(">", 1, 5) == ">" and d4_shape(">", 1, 7) == "<"
    assert all(valid_note(n) for n in ns2)
    assert not valid_slide("7", Slide([("-", "8", None)], 0.5, 0.5))
    assert not valid_slide("3", Slide([("-", "5", "7")], 0.5, 0.5))
    assert not valid_slide("1", Slide([("V", "5", None)], 0.5, 0.5))
    assert not valid_slide("1", Slide([("V", "1", "3")], 0.5, 0.5))
    assert not valid_slide("7", Slide([("V", "5", "3")], 0.5, 0.5))
    assert not valid_slide("4", Slide([("w", "7", None)], 0.5, 0.5))
    assert not valid_slide("1", Slide([("w", "5", None), ("-", "1", None)], 0.5, 0.5))
    assert not valid_slide("2", Slide([("z", "8", None)], 0.5, 0.5))
    assert not valid_slide("4", Slide([("v", "4", None)], 0.5, 0.5))
    assert not valid_slide("8", Slide([("v", "4", None)], 0.5, 0.5))
    assert not valid_slide("1", Slide([("^", "5", None)], 0.5, 0.5))
    assert valid_slide("1", Slide([("^", "3", None)], 0.5, 0.5)) and valid_slide("1", Slide([("w", "5", None)], 0.5, 0.5))
    assert not valid_note(Note(0.0, "slide", "1", slides=[]))
    print("self-check ok")

    # corpus check: python simai.py file_or_dir ...
    stats = {"files": 0, "charts": 0, "parse_err": 0, "tok_bad": 0, "simai_bad": 0, "notes": 0}
    errs = {}
    files = [p for a in sys.argv[1:] for p in (Path(a).rglob("*.txt") if Path(a).is_dir() else [Path(a)])]
    for p in files:
        stats["files"] += 1
        try:
            charts, _, bad = parse_maidata(p.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:
            bad, charts = [f"file: {e}"], {}
        stats["parse_err"] += len(bad)
        for e in bad:
            errs.setdefault(e[:70], p)
        for notes in charts.values():
            stats["charts"] += 1
            stats["notes"] += len(notes)
            ok_t, ok_s = roundtrip(notes)
            stats["tok_bad"] += not ok_t
            stats["simai_bad"] += not ok_s
    if files:
        print(stats)
        for e, p in sorted(errs.items())[:25]:
            print(f"  {e}  <- {p.name}")
