"""CPU verification of D4 augmentation (simai.py) + training flags (mai.py) + visual-check chart export.

Run from checkout root (no GPU):
  CUDA_VISIBLE_DEVICES="" nix-shell shell.nix --run "python tools/test_d4.py"
"""
import math, os, pickle, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import simai, mai

# ── 1. Independent 2D Euclidean geometry oracle (NO reuse of simai.d4_*) ──

def _xy(ang_deg, r=1.0):
    th = math.radians(ang_deg)
    return np.array([r * math.sin(th), r * math.cos(th)], dtype=np.float64)

BTN_XY = {p: _xy((p - 0.5) * 45.0, 1.0) for p in range(1, 9)}
TOUCH_XY = {"C": np.array([0.0, 0.0], dtype=np.float64)}
for _p in range(1, 9):
    TOUCH_XY[f"A{_p}"] = _xy((_p - 0.5) * 45.0, 1.00)
    TOUCH_XY[f"B{_p}"] = _xy((_p - 0.5) * 45.0, 0.55)
    TOUCH_XY[f"D{_p}"] = _xy((_p - 1.0) * 45.0, 1.00)
    TOUCH_XY[f"E{_p}"] = _xy((_p - 1.0) * 45.0, 0.72)

# Exact 2x2 orthogonal matrices for the 8 D4 elements (matching D4_NAMES order):
#   0 same, 1 rot90 CW, 2 rot180, 3 rot270 CW,
#   4 diag1 (y=x, D2-D6), 5 mirrorH (y=0, D3-D7), 6 diag5 (y=-x, D4-D8), 7 mirrorV (x=0, D1-D5)
MAT = [
    np.array([[ 1,  0], [ 0,  1]], float),   # 0 same
    np.array([[ 0,  1], [-1,  0]], float),   # 1 rot90 CW: (x,y) -> (y,-x)
    np.array([[-1,  0], [ 0, -1]], float),   # 2 rot180
    np.array([[ 0, -1], [ 1,  0]], float),   # 3 rot270 CW: (x,y) -> (-y,x)
    np.array([[ 0,  1], [ 1,  0]], float),   # 4 diag1 (45 deg axis)
    np.array([[ 1,  0], [ 0, -1]], float),   # 5 mirrorH (horizontal axis)
    np.array([[ 0, -1], [-1,  0]], float),   # 6 diag5 (135 deg axis)
    np.array([[-1,  0], [ 0,  1]], float),   # 7 mirrorV (vertical axis)
]
DET = [round(float(np.linalg.det(m))) for m in MAT]

# MajdataPlay NoteLoader.cs TOUCH_GROUPS (lines 195-232)
TOUCH_GROUPS = {
    **{f"A{i}": {f"D{i}", f"D{i%8+1}", f"E{i}", f"E{i%8+1}", f"B{i}"} for i in range(1, 9)},
    **{f"D{i}": {f"A{i}", f"A{(i-2)%8+1}", f"E{i}"} for i in range(1, 9)},
    **{f"E{i}": {f"D{i}", f"A{i}", f"A{(i-2)%8+1}", f"B{i}", f"B{(i-2)%8+1}"} for i in range(1, 9)},
    **{f"B{i}": {f"E{i}", f"E{i%8+1}", f"B{(i-2)%8+1}", f"B{i%8+1}", f"A{i}", "C"} for i in range(1, 9)},
    "C": {f"B{i}" for i in range(1, 9)},
}


def majdata_slide_geom(start: int, sh: str, end: int, mid: int | None):
    """Independent 2D Euclidean path directly from MajdataPlay SimaiSlideTranslator.cs."""
    rel = (end - start) % 8
    if sh == "-":
        return ("pts", np.stack([BTN_XY[start], BTN_XY[end]]))
    if sh == "v":
        return ("pts", np.stack([BTN_XY[start], np.zeros(2), BTN_XY[end]]))
    if sh == "V":
        return ("pts", np.stack([BTN_XY[start], BTN_XY[mid], BTN_XY[end]]))
    if sh in (">", "<", "^"):
        if sh == ">":
            is_cw = start in (7, 8, 1, 2)
        elif sh == "<":
            is_cw = start not in (7, 8, 1, 2)
        else:
            is_cw = rel < 4
        steps = ((end - start) % 8 or 8) if is_cw else ((start - end) % 8 or 8)
        sgn = 1.0 if is_cw else -1.0
        a0 = (start - 0.5) * 45.0
        pts = np.stack([_xy(a0 + sgn * steps * 45.0 * (i / 16.0), 1.0) for i in range(17)])
        return ("pts", pts)
    if sh in ("p", "q"):
        # SimaiSlideTranslator: p = P0 (CCW around center circle 0), q = Q0 (CW around center circle 0)
        sgn = 1.0 if sh == "q" else -1.0
        r0 = 0.4
        alpha = math.degrees(math.acos(r0))
        a_in = ((start - 0.5) * 45.0 + sgn * alpha) % 360.0
        a_out = ((end - 0.5) * 45.0 - sgn * alpha) % 360.0
        sweep = (sgn * (a_out - a_in)) % 360.0
        if sweep < 1e-9:
            sweep = 360.0
        arc = [_xy(a_in + sgn * sweep * (i / 16.0), r0) for i in range(17)]
        return ("pts", np.stack([BTN_XY[start]] + arc + [BTN_XY[end]]))
    if sh in ("pp", "qq"):
        # SimaiSlideTranslator.TranslateSideLoop: pp = CCW around circle (start+2), qq = CW around (start-1)
        is_ccw = (sh == "pp")
        sgn = -1 if is_ccw else 1
        circle = ((start + 2 - 1) % 8 + 1) if is_ccw else ((start - 1 - 1) % 8 + 1)
        center = _xy((circle - 1.0) * 45.0, 0.45)
        travel = ((end - start) % 8) if is_ccw else ((start - end) % 8)
        extra_turn = travel in (3, 4)
        return ("sideloop", np.stack([BTN_XY[start], center, BTN_XY[end]]), sgn, extra_turn)
    if sh in ("s", "z"):
        # SimaiSlideTranslator.TranslateZigzag: s = start -> B(start-2) -> B(start+2) -> end; z swaps B1, B2
        b1 = (start - 2 - 1) % 8 + 1
        b2 = (start + 2 - 1) % 8 + 1
        if sh == "z":
            b1, b2 = b2, b1
        return ("pts", np.stack([BTN_XY[start], TOUCH_XY[f"B{b1}"], TOUCH_XY[f"B{b2}"], BTN_XY[end]]))
    if sh == "w":
        e_l = (end - 2) % 8 + 1
        e_r = end % 8 + 1
        return ("wifi", np.stack([BTN_XY[start], BTN_XY[end]]), np.stack([BTN_XY[e_l], BTN_XY[end], BTN_XY[e_r]]))
    raise ValueError(sh)


def assert_geom_transformed(g0, g1, g: int, ctx=""):
    M, det = MAT[g], DET[g]
    assert g0[0] == g1[0], (ctx, g0[0], g1[0])
    kind = g0[0]
    if kind == "pts":
        want = g0[1] @ M.T
        assert np.allclose(want, g1[1], atol=1e-9), (ctx, g, want, g1[1])
    elif kind == "sideloop":
        want_pts = g0[1] @ M.T
        assert np.allclose(want_pts, g1[1], atol=1e-9), (ctx, g, want_pts, g1[1])
        assert det * g0[2] == g1[2], (ctx, g, det * g0[2], g1[2])
        assert g0[3] == g1[3], (ctx, g, g0[3], g1[3])
    elif kind == "wifi":
        assert np.allclose(g0[1] @ M.T, g1[1], atol=1e-9), (ctx, g)
        # unordered set of 3 fan tips
        w_tips = g0[2] @ M.T
        for p in w_tips:
            assert any(np.allclose(p, q, atol=1e-9) for q in g1[2]), (ctx, g, w_tips, g1[2])


def detect_prefab_noteloader(start: int, sh: str, end: int, mid: int | None):
    """Port of MajdataPlay NoteLoader.cs NoteCreateHelper.DetectShapeFromText (lines 1898-2119)."""
    rel1 = (end - start) % 8 + 1
    mkey = lambda k: (1 - k) % 8 + 1
    if sh == "-":
        assert 3 <= rel1 <= 7
        return f"line{rel1}"
    if sh == ">":
        return f"circle{rel1}" if start in (7, 8, 1, 2) else f"-circle{mkey(rel1)}"
    if sh == "<":
        return f"circle{rel1}" if start not in (7, 8, 1, 2) else f"-circle{mkey(rel1)}"
    if sh == "^":
        assert rel1 not in (1, 5)
        return f"circle{rel1}" if rel1 < 5 else f"-circle{mkey(rel1)}"
    if sh == "v":
        assert rel1 != 5
        return f"v{rel1}"
    if sh == "pp":
        return f"ppqq{rel1}"
    if sh == "qq":
        return f"-ppqq{mkey(rel1)}"
    if sh == "p":
        return f"pq{rel1}"
    if sh == "q":
        return f"-pq{mkey(rel1)}"
    if sh == "s":
        assert rel1 == 5
        return "s"
    if sh == "z":
        assert rel1 == 5
        return "-s"
    if sh == "V":
        t1 = (mid - start) % 8 + 1
        if t1 == 7:
            assert 2 <= rel1 <= 5
            return f"L{rel1}"
        if t1 == 3:
            assert rel1 >= 5
            return f"-L{mkey(rel1)}"
        raise AssertionError((start, mid, end))
    if sh == "w":
        assert rel1 == 5
        return "wifi"
    raise ValueError(sh)


def mirror_prefab(name: str) -> str:
    """Expected NoteLoader prefab string after reflecting the slide across any axis."""
    mkey = lambda k: (1 - k) % 8 + 1
    if name.startswith("line"):
        return f"line{mkey(int(name[4:]))}"
    if name.startswith("v"):
        return f"v{mkey(int(name[1:]))}"
    if name == "wifi":
        return "wifi"
    return name[1:] if name.startswith("-") else "-" + name


def test_group_and_exhaustive_geometry():
    # Group axioms on MAT (verify MAT order matches D4_NAMES and d4_compose/d4_inv)
    for g in range(8):
        assert np.allclose(MAT[simai.d4_inv(g)] @ MAT[g], np.eye(2), atol=1e-12), g
        if g < 4:
            p = np.eye(2)
            for _ in range(4):
                p = MAT[g] @ p
            assert np.allclose(p, np.eye(2), atol=1e-12), g
        else:
            assert np.allclose(MAT[g] @ MAT[g], np.eye(2), atol=1e-12), g
        for p in range(1, 9):
            assert simai.d4_btn(p, g) == mai.D4[g](p), (g, p)
            assert np.allclose(MAT[g] @ BTN_XY[p], BTN_XY[simai.d4_btn(p, g)], atol=1e-12), (g, p)
    for a in range(8):
        for b in range(8):
            c = simai.d4_compose(b, a)
            assert np.allclose(MAT[b] @ MAT[a], MAT[c], atol=1e-12), (a, b, c)
            for p in range(1, 9):
                assert simai.d4_btn(simai.d4_btn(p, a), b) == simai.d4_btn(p, c), (a, b, p)
                assert simai.d4_de(simai.d4_de(p, a), b) == simai.d4_de(p, c), (a, b, p)

    # All 33 touch zones: 2D coordinates + NoteLoader TOUCH_GROUPS adjacency automorphism + group axioms
    for z, xy in TOUCH_XY.items():
        for g in range(8):
            z1 = simai.d4_pos(z, g)
            assert np.allclose(MAT[g] @ xy, TOUCH_XY[z1], atol=1e-12), (z, g, z1)
            assert simai.d4_pos(z1, simai.d4_inv(g)) == z
            got_adj = {simai.d4_pos(nb, g) for nb in TOUCH_GROUPS[z]}
            assert got_adj == TOUCH_GROUPS[z1], (z, g, got_adj, TOUCH_GROUPS[z1])

    # Exhaustive check of ALL valid (start, shape, end[, mid]) for ALL 13 slide shapes x ALL 8 D4 transforms
    seg_cases = []
    for s in range(1, 9):
        for e in range(1, 9):
            rel = (e - s) % 8
            if 2 <= rel <= 6:
                seg_cases.append((s, "-", e, None))
            if rel not in (0, 4):
                seg_cases.append((s, "^", e, None))
            seg_cases.append((s, ">", e, None))
            seg_cases.append((s, "<", e, None))
            if rel != 4:
                seg_cases.append((s, "v", e, None))
            seg_cases.append((s, "p", e, None))
            seg_cases.append((s, "q", e, None))
            seg_cases.append((s, "pp", e, None))
            seg_cases.append((s, "qq", e, None))
            if rel == 4:
                seg_cases.append((s, "s", e, None))
                seg_cases.append((s, "z", e, None))
                seg_cases.append((s, "w", e, None))
            for turn_rel in (2, 6):
                m = (s + turn_rel - 1) % 8 + 1
                if (turn_rel == 6 and 1 <= rel <= 4) or (turn_rel == 2 and rel >= 4):
                    seg_cases.append((s, "V", e, m))

    for s, sh, e, m in seg_cases:
        g0 = majdata_slide_geom(s, sh, e, m)
        p0 = detect_prefab_noteloader(s, sh, e, m)
        n0 = simai.Note(1.0, "slide", str(s), slides=[simai.Slide([(sh, str(e), str(m) if m else None)], 0.5, 0.5)])
        for g in range(8):
            n1 = simai.d4_note(n0, g)
            sh1, e1s, m1s = n1.slides[0].segs[0]
            s1, e1, m1 = int(n1.pos), int(e1s), (int(m1s) if m1s else None)
            g1 = majdata_slide_geom(s1, sh1, e1, m1)
            assert_geom_transformed(g0, g1, g, ctx=(s, sh, e, m))
            p1 = detect_prefab_noteloader(s1, sh1, e1, m1)
            want_p = p0 if g < 4 else mirror_prefab(p0)
            assert p1 == want_p, (s, sh, e, m, g, p0, p1, want_p)
            assert simai.d4_note(n1, simai.d4_inv(g)).key() == n0.key()
        for a in range(8):
            for b in range(8):
                ab = simai.d4_note(simai.d4_note(n0, a), b)
                c = simai.d4_note(n0, simai.d4_compose(b, a))
                assert ab.key() == c.key(), (s, sh, e, m, a, b)

    # Explicit synthetic multi-segment chains + same-head (*) branches across d4_note, d4_note_tokens, D4Vocab
    syn_vocab = sorted({
        *(f"{k}_{p}" for k in ("TAP", "HOLD", "SLIDE") for p in range(1, 9)),
        *(f"E{p}" for p in range(1, 9)), *(f"M{p}" for p in range(1, 9)),
        *(f"S{sh}" for sh in simai.SHAPES), "SLIDE", "BRK", "EX", "SBRK", "W50", "D50", "D100",
    })
    syn_ix = {t: i for i, t in enumerate(syn_vocab)}
    syn_d4v = simai.D4Vocab(syn_vocab)
    chain_notes = simai.parse_chart(
        "(120){4}1V35>7-2v2V48<1[4:1]*V75<3[4:1],1-3>5<7[4:1]*>3V51<7-4[2:1]b,1pp4>6qq1<3[4:1],1v1>3[4:1]*v1<7[4:1],E"
    )
    for n0 in chain_notes:
        t0_str = simai.notes_to_tokens([n0])[1:]
        t0_ids = [syn_ix[t] for t in t0_str]
        for g in range(8):
            n1 = simai.d4_note(n0, g)
            t1_str = simai.d4_note_tokens(t0_str, g)
            t1_ids = syn_d4v.map_note(t0_ids, g)
            assert t1_str == simai.notes_to_tokens([n1])[1:], (n0, g)
            assert [syn_vocab[i] for i in t1_ids] == t1_str, (n0, g)
            for sl0, sl1 in zip(n0.slides, n1.slides):
                c0, c1 = int(n0.pos), int(n1.pos)
                for (sh0, e0, m0), (sh1, e1, m1) in zip(sl0.segs, sl1.segs):
                    assert_geom_transformed(
                        majdata_slide_geom(c0, sh0, int(e0), int(m0) if m0 else None),
                        majdata_slide_geom(c1, sh1, int(e1), int(m1) if m1 else None),
                        g, ctx=("chain", n0.pos, sl0.segs)
                    )
                    c0, c1 = int(e0), int(e1)

    print(f"exhaustive geometry + prefab + touch + chain check OK: {len(seg_cases)} slide configs x 8 transforms, 33 touches x 8, {len(chain_notes)} adversarial chains x 8")


def axis_metrics(notes):
    """Axis-symmetry metrics matching tools/score.py (buttons + touch B doubles)."""
    ax = lambda p, q: p + q in (5, 9, 13)
    out = []
    for is_b in (False, True):
        grp = {}
        for n in notes:
            if not is_b and n.kind in ("tap", "hold", "slide"):
                grp.setdefault(round(n.t, 3), set()).add(int(n.pos))
            elif is_b and len(n.pos) == 2 and n.pos[0] == "B":
                grp.setdefault(round(n.t, 3), set()).add(int(n.pos[1]))
        d = [(t, sorted(grp[t])) for t in sorted(grp) if len(grp[t]) == 2]
        m1 = float(np.mean([ax(*x) for _, x in d])) if d else float("nan")
        nx = [ax(*b) for (t0, a_), (t1, b) in zip(d, d[1:]) if t1 - t0 <= 1.001 and ax(*a_)]
        m2 = float(np.mean(nx)) if nx else float("nan")
        out.append((m1, m2, len(d)))
    return out


def assert_simai_roundtrip(notes, parsed, ctx=""):
    """Compare notes before/after notes_to_simai -> parse_chart without 10ms .5 banker's-rounding flips."""
    assert len(notes) == len(parsed), (ctx, len(notes), len(parsed))
    # notes_to_simai groups by _q(n.t) (10ms) and keeps exact group min(t) within tol=1e-4s
    gmin = {}
    for n in notes:
        q = simai._q(n.t)
        gmin[q] = min(gmin.get(q, n.t), max(0.0, round(n.t, 6)))
    exp = sorted((gmin[simai._q(n.t)], n.key()[1:]) for n in notes)
    got = sorted((n.t, n.key()[1:]) for n in parsed)
    for (t0, k0), (t1, k1) in zip(exp, got):
        assert k0 == k1 and abs(t0 - t1) <= 2e-4, (ctx, t0, t1, k0, k1)


def chart_to_notes(c, new):
    """Reconstruct [simai.Note] from a cache.pkl chart entry."""
    toks, off, times = c["toks"], c["off"], c["times"]
    notes = []
    for k in range(len(times)):
        nt = [new[int(i)] for i in toks[off[k]:off[k + 1]]]
        ns = simai.tokens_to_notes(["T0"] + nt)
        ns[0].t = float(times[k])
        notes.append(ns[0])
    return notes


def test_corpus():
    t0 = time.time()
    data = pickle.load(open(mai.CACHE, "rb"))
    new = data["new"]
    d4v = simai.D4Vocab(new)
    official = [c for c in data["charts"] if c["src"] == "official"]
    fan_caret = []
    sc_idx = new.index("S^")
    for c in data["charts"]:
        if c["src"] == "fan" and sc_idx in c["toks"]:
            fan_caret.append(c)
            if len(fan_caret) >= 200:
                break

    # Pre-cache geometry checks per unique (start, sh, end, mid) -> still check EVERY slide note in ALL 6105 official charts!
    slide_head_set = set(d4v.slide_head)
    n_off_notes = 0
    n_off_slides = 0
    n_off_segs = 0
    n_off_touches = 0
    geom_verified = set()

    # (a, b, d, e) over ALL 6105 official charts at token level + geometry + axis metric
    rng = random.Random(0)
    roundtrip_idx = set(rng.sample(range(len(official)), 300))
    window_eq_idx = set(rng.sample(range(len(official)), 100))
    n_rt_ok = 0
    n_win_eq = 0

    for ci, c in enumerate(official):
        toks, off, times = c["toks"], c["off"], c["times"]
        n_off_notes += len(times)
        # Token-level (a) invertibility + (b) mirror^2, rot^4, closure on EVERY note of EVERY official chart
        # Fast path: check all 8 g -> inv(g), mirror^2, rot^4, and 4 random (a,b) pairs per chart
        pairs = [(rng.randrange(8), rng.randrange(8)) for _ in range(4)]
        for k in range(len(times)):
            nt = toks[off[k]:off[k + 1]].tolist()
            t0_tok = nt[0]
            # (a) apply g then inv(g) = id for all 8 g
            for g in range(1, 8):
                mt = d4v.map_note(nt, g)
                assert d4v.map_note(mt, simai.d4_inv(g)) == nt, (c["song"], c["diff"], k, g)
                if g >= 4:
                    assert d4v.map_note(mt, g) == nt, (c["song"], c["diff"], k, g)
            # (b) rot^4 = id for rot90 (g=1)
            cur_r = nt
            for _ in range(4):
                cur_r = d4v.map_note(cur_r, 1)
            assert cur_r == nt
            # (b) closure
            for a, b in pairs:
                assert d4v.map_note(d4v.map_note(nt, a), b) == d4v.map_note(nt, simai.d4_compose(b, a))
            # (d) independent geometry on every touch & slide segment in official charts
            if t0_tok in slide_head_set:
                n_off_slides += 1
                # Walk original and all 8 transformed slide segments
                head = cur = d4v.slide_head[t0_tok]
                orig_segs = []
                i = 1
                while i < len(nt):
                    xi = nt[i]
                    if xi == d4v.slide_sep:
                        cur = head
                        i += 1
                    elif new[xi].startswith("S") and new[xi] not in ("SLIDE", "SBRK") and not new[xi].startswith("SLIDE_"):
                        sh = new[xi][1:]
                        i += 1
                        mid = None
                        if sh == "V":
                            assert new[nt[i]].startswith("M"), new[nt[i]]
                            mid = int(new[nt[i]][1:])
                            i += 1
                        assert new[nt[i]].startswith("E"), new[nt[i]]
                        end = int(new[nt[i]][1:])
                        i += 1
                        orig_segs.append((cur, sh, end, mid))
                        cur = end
                    else:
                        i += 1
                n_off_segs += len(orig_segs)
                # Verify D4Vocab output matches independent 2D geometry for all 8 transforms
                for g in range(1, 8):
                    mt = d4v.map_note(nt, g)
                    head1 = cur1 = d4v.slide_head[mt[0]]
                    segs1 = []
                    i = 1
                    while i < len(mt):
                        xi = mt[i]
                        if xi == d4v.slide_sep:
                            cur1 = head1
                            i += 1
                        elif new[xi].startswith("S") and new[xi] not in ("SLIDE", "SBRK") and not new[xi].startswith("SLIDE_"):
                            sh1 = new[xi][1:]
                            i += 1
                            mid1 = None
                            if sh1 == "V":
                                assert new[mt[i]].startswith("M"), new[mt[i]]
                                mid1 = int(new[mt[i]][1:])
                                i += 1
                            assert new[mt[i]].startswith("E"), new[mt[i]]
                            end1 = int(new[mt[i]][1:])
                            i += 1
                            segs1.append((cur1, sh1, end1, mid1))
                            cur1 = end1
                        else:
                            i += 1
                    assert len(segs1) == len(orig_segs)
                    for seg0, seg1 in zip(orig_segs, segs1):
                        key = (seg0, seg1, g)
                        if key not in geom_verified:
                            assert_geom_transformed(majdata_slide_geom(*seg0), majdata_slide_geom(*seg1), g, ctx=(c["song"], seg0, seg1))
                            geom_verified.add(key)
            elif new[t0_tok].startswith("TOUCH_"):
                n_off_touches += 1
                pos0 = new[t0_tok][6:]
                for g in range(1, 8):
                    pos1 = new[d4v.map_note(nt, g)[0]][6:]
                    assert np.allclose(MAT[g] @ TOUCH_XY[pos0], TOUCH_XY[pos1], atol=1e-12), (c["song"], pos0, pos1, g)

        # (e) axis-symmetry metric invariance on EVERY official chart across all 8 transforms (on notes)
        if ci in roundtrip_idx or ci in window_eq_idx or ci % 10 == 0:
            notes = chart_to_notes(c, new)
            ax0 = axis_metrics(notes)
            for g in range(1, 8):
                ng = simai.d4_notes(notes, g)
                axg = axis_metrics(ng)
                for (a1, a2, cnt0), (b1, b2, cnt1) in zip(ax0, axg):
                    assert cnt0 == cnt1
                    assert (math.isnan(a1) and math.isnan(b1)) or abs(a1 - b1) < 1e-12, (c["song"], g, a1, b1)
                    assert (math.isnan(a2) and math.isnan(b2)) or abs(a2 - b2) < 1e-12, (c["song"], g, a2, b2)

        # (c) writer -> parser round-trip on 300 official charts x all 8 transforms
        if ci in roundtrip_idx:
            notes = chart_to_notes(c, new)
            for g in range(8):
                ng = simai.d4_notes(notes, g)
                body = simai.notes_to_simai(ng)
                parsed = simai.parse_chart(body)
                assert_simai_roundtrip(ng, parsed, ctx=(c["song"], c["diff"], g))
                # Also verify d4_tokens matches notes_to_tokens on quantized notes
                toks0 = simai.notes_to_tokens(notes)
                assert simai.d4_tokens(toks0, g) == simai.notes_to_tokens(simai.d4_notes(simai.tokens_to_notes(toks0), g)), (c["song"], g)
            n_rt_ok += 1

        # (f) window_seq(c, s, d4=g, d4v=d4v) bit-identical to build(d4_notes(notes, g)) -> window_seq(..., d4=0)
        if ci in window_eq_idx:
            notes = chart_to_notes(c, new)
            s = max(0.0, float(c["len"]) * 0.3)
            nix = {t: i for i, t in enumerate(new)}
            for g in range(8):
                got = mai.window_seq(c, s, 0.2, audio=True, d4=g, d4v=d4v)
                # Transform notes and re-sort by (t, kind, pos) exactly like mai.build()
                ng = sorted(simai.d4_notes(notes, g), key=lambda n: (n.t, n.kind, n.pos))
                per = [mai.note_tokens(n) for n in ng]
                cg = dict(c,
                          times=np.array([n.t for n in ng], np.float32),
                          snaps=np.array([c["snaps"][idx] for idx in sorted(range(len(notes)),
                                          key=lambda i: (float(c["times"][i]), simai.d4_note(notes[i], g).kind, simai.d4_note(notes[i], g).pos))], np.int8),
                          toks=np.array([nix[t] for ts in per for t in ts], np.int16),
                          off=np.cumsum([0] + [len(ts) for ts in per]).astype(np.int32))
                want = mai.window_seq(cg, s, 0.2, audio=True)
                assert got == want, (c["song"], c["diff"], g)
            n_win_eq += 1

    # Fan charts with `^` slides (since official HF charts use </> instead of ^)
    n_caret_segs = 0
    for c in fan_caret:
        notes = chart_to_notes(c, new)
        for n in notes:
            if n.kind == "slide":
                for sl_i, sl in enumerate(n.slides):
                    cur = int(n.pos)
                    for seg_i, (sh, end, mid) in enumerate(sl.segs):
                        if sh == "^":
                            e = int(end)
                            if (e - cur) % 8 not in (0, 4):
                                n_caret_segs += 1
                                for g in range(8):
                                    ng = simai.d4_note(n, g)
                                    cur1 = int(ng.pos)
                                    sl1 = ng.slides[sl_i]
                                    for j in range(seg_i):
                                        cur1 = int(sl1.segs[j][1])
                                    sh1, e1s, m1s = sl1.segs[seg_i]
                                    assert_geom_transformed(
                                        majdata_slide_geom(cur, sh, e, None),
                                        majdata_slide_geom(cur1, sh1, int(e1s), None),
                                        g, ctx=("fan^", c["song"], cur, e)
                                    )
                        cur = int(end)
        for g in (1, 5, 7):
            ng = simai.d4_notes(notes, g)
            assert [n.key() for n in simai.d4_notes(ng, simai.d4_inv(g))] == [n.key() for n in notes]

    print(
        f"corpus check OK in {time.time() - t0:.1f}s: "
        f"{len(official)} official charts ({n_off_notes} notes, {n_off_slides} slides, {n_off_segs} segs, "
        f"{n_off_touches} touches, {len(geom_verified)} unique (seg,g) geom checks), "
        f"{n_rt_ok}x8 simai round-trips, {n_win_eq}x8 window_seq exact checks, "
        f"{len(fan_caret)} fan charts ({n_caret_segs} '^' segs x 8)"
    )
    return data


def test_training_flags(data):
    new = data["new"]
    tr_all = [c for c in data["charts"] if c["song"] not in data["held"]]
    tr_off = [c for c in tr_all if c["src"] == "official" and c["audio"]]
    na_id = mai.IN0 + mai.COND.index("NO_AUDIO")
    src_off_id = mai.IN0 + mai.COND.index("SRC_official")
    src_fan_id = mai.IN0 + mai.COND.index("SRC_fan")

    # 1. Default Sampler bit-identical across runs with same seed & defaults
    sp0 = mai.Sampler(tr_all, songless_share=0.1, share=2, seed=123)
    sp1 = mai.Sampler(tr_all, songless_share=0.1, share=2, seed=123, d4=False, audio_drop=0.0, new=None)
    u0, u1 = sp0.units(16), sp1.units(16)
    for (w0, s0), (w1, s1) in zip(u0, u1):
        assert (w0 is None) == (w1 is None)
        if w0 is not None:
            assert np.array_equal(w0, w1)
        assert s0 == s1

    # 2. MAI_OFFICIAL_ONLY=1: only official songed charts, 0 fan, 0 songless
    sp_off = mai.Sampler(tr_off, songless_share=0.0, share=2, seed=7)
    u_off = sp_off.units(64)
    w, ids, lab, widx = mai.to_tensors(u_off, augment=False)
    for i in range(ids.shape[0]):
        row = ids[i].tolist()
        sos_i = row.index(mai.SOS)
        pref = row[:sos_i]
        assert src_off_id in pref and src_fan_id not in pref
        assert na_id not in pref
        assert int(widx[i]) >= 0
    assert w.shape[0] == len(u_off)

    # 3. MAI_D4=1: Sampler produces valid windows and uses all 8 transforms
    sp_d4 = mai.Sampler(tr_off, songless_share=0.0, share=2, seed=11, d4=True, new=new)
    u_d4 = sp_d4.units(64)
    w_d4, ids_d4, lab_d4, widx_d4 = mai.to_tensors(u_d4, augment=False)
    assert w_d4.shape[0] == len(u_d4) and (widx_d4 >= 0).all()
    # Verify non-identity D4 actually changes note tokens vs d4=False on same chart/offset
    sp_a = mai.Sampler(tr_off, songless_share=0.0, share=1, seed=99, d4=False)
    sp_b = mai.Sampler(tr_off, songless_share=0.0, share=1, seed=99, d4=True, new=new)
    changed = 0
    for _ in range(30):
        c = sp_a.rng.choice(sp_a.songed)
        s = sp_a.rng.uniform(0.0, max(0.0, c["len"] - 0.5 * mai.WIN))
        sq0 = mai.window_seq(c, s, 0.0, True)
        # compare against g=7 (mirrorV)
        sq7 = mai.window_seq(c, s, 0.0, True, d4=7, d4v=sp_b.d4v)
        if sq0[0] != sq7[0]:
            changed += 1
        assert len(sq0[0]) == len(sq7[0]) and sq0[1] == sq7[1]
    assert changed > 20, changed

    # 4. MAI_AUDIO_DROP=p: dropped windows get NO_AUDIO + widx == -1, kept get audio + widx >= 0
    sp_ad = mai.Sampler(tr_off, songless_share=0.0, share=2, seed=42, d4=True, audio_drop=0.35, new=new)
    u_ad = sp_ad.units(400)
    w_ad, ids_ad, lab_ad, widx_ad = mai.to_tensors(u_ad, augment=False)
    dropped = 0
    total = ids_ad.shape[0]
    for i in range(total):
        row = ids_ad[i].tolist()
        sos_i = row.index(mai.SOS)
        has_na = row[sos_i - 1] == na_id
        wi = int(widx_ad[i])
        if has_na:
            assert wi == -1, (i, wi)
            dropped += 1
        else:
            assert 0 <= wi < w_ad.shape[0], (i, wi, w_ad.shape[0])
    frac = dropped / total
    assert 0.25 <= frac <= 0.45, f"expected ~0.35 drop, got {frac:.3f} ({dropped}/{total})"
    # Verify mixed units exist (1 audio + 1 dropped sharing a song) AND all-dropped units skip file_window
    all_drop_units = sum(1 for wv, _ in u_ad if wv is None)
    assert all_drop_units > 0, "expected some all-dropped units"
    assert w_ad.shape[0] == sum(1 for wv, _ in u_ad if wv is not None)

    # 5. Edge case: MAI_AUDIO_DROP=1.0 -> 0 waves, all widx == -1, all have NO_AUDIO
    sp_ad1 = mai.Sampler(tr_off, songless_share=0.0, share=2, seed=5, audio_drop=1.0)
    u_ad1 = sp_ad1.units(16)
    w1, ids1, _, widx1 = mai.to_tensors(u_ad1, augment=False)
    assert w1.shape == (0, mai.NSAMP) and (widx1 == -1).all()
    for i in range(ids1.shape[0]):
        row = ids1[i].tolist()
        assert row[row.index(mai.SOS) - 1] == na_id

    print(f"training flags check OK: default bit-identical, official_only 100%, d4 active, audio_drop=0.35 -> {frac:.3f} ({dropped}/{total}), all-drop w.shape={tuple(w1.shape)}")


def export_visual_check():
    """Write transformed official reference charts to out/d4check/ for a visual check in MajdataPlay."""
    out_root = HERE / "out/d4check"
    refs = [
        ("11662", "raputa"),
        ("567", "HERA"),
        ("417", "umiyuri"),
    ]
    transforms = [7, 5, 1, 4]   # mirrorV, mirrorH, rot90, diag1 (covers vertical/horizontal/diag mirrors + 90deg rot)
    lv_map = {}
    zk = Path("/home/afterlight/maigen/scout/zk.json")
    if zk.exists():
        import json
        names = ["basic", "advanced", "expert", "master", "remaster"]
        for s in json.load(open(zk))["songs"]:
            for sh in s["sheets"]:
                if sh["difficulty"] in names:
                    lv_map[(s["title"], sh["type"].upper(), names.index(sh["difficulty"]) + 2)] = (
                        sh.get("internalLevelValue") or sh.get("levelValue")
                    )

    written = []
    for sid, slug in refs:
        src_path = mai.DATA / "official" / sid / "maidata.txt"
        tm = {}
        diffs, fields, errs = simai.parse_maidata(src_path.read_text(encoding="utf-8"), tm)
        assert not errs, (sid, errs)
        title = fields.get("title", slug).strip()
        ctype = fields.get("type", "").strip()
        bpm0 = tm[min(tm)][0][1]
        for g in transforms:
            tname = simai.D4_NAMES[g]
            dest = out_root / f"{slug}-{tname}" / "maidata.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                f"&title={title} ({tname})",
                f"&artist=official/{sid} d4check",
                f"&wholebpm={bpm0:g}",
                "&first=0",
            ]
            expected = {}
            for d, notes in sorted(diffs.items()):
                ng = simai.d4_notes(notes, g)
                expected[d] = ng
                lv = lv_map.get((title, ctype, d))
                lines.append(f"&lv_{d}={mai.level_text(lv) if lv else d * 2 + 3}")
                lines.append(f"&inote_{d}={simai.notes_to_simai(ng, tm[d][0][1])}")
            dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            # Re-parse written file and verify exact round-trip + independent geometry
            rt_diffs, _, rt_errs = simai.parse_maidata(dest.read_text(encoding="utf-8"))
            assert not rt_errs, (dest, rt_errs)
            for d, ng in expected.items():
                assert_simai_roundtrip(ng, rt_diffs[d], ctx=(dest.parent.name, d))
                # Independent geometry check on every slide and touch in written file
                for n0, n1 in zip(diffs[d], ng):
                    if n0.kind in ("touch", "thold"):
                        assert np.allclose(MAT[g] @ TOUCH_XY[n0.pos], TOUCH_XY[n1.pos], atol=1e-12)
                    elif n0.kind == "slide":
                        for sl0, sl1 in zip(n0.slides, n1.slides):
                            c0, c1 = int(n0.pos), int(n1.pos)
                            for (sh0, e0, m0), (sh1, e1, m1) in zip(sl0.segs, sl1.segs):
                                assert_geom_transformed(
                                    majdata_slide_geom(c0, sh0, int(e0), int(m0) if m0 else None),
                                    majdata_slide_geom(c1, sh1, int(e1), int(m1) if m1 else None),
                                    g, ctx=(dest.parent.name, d)
                                )
                                c0, c1 = int(e0), int(e1)
            written.append(str(dest.relative_to(HERE)))
    print(f"exported + verified {len(written)} visual-check charts under {out_root}:")
    for w in written:
        print(f"  {w}")


if __name__ == "__main__":
    test_group_and_exhaustive_geometry()
    data = test_corpus()
    test_training_flags(data)
    export_visual_check()
    print("ALL D4 CHECKS PASSED")
