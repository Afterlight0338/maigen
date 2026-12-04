"""maigen v2: Mapperatorinator v32-mini with its whole vocab kept, maimai note tokens appended.

python mai.py build                          charts -> cache.pkl (beats, per-note snap, onset filter, peaks)
python mai.py train MINUTES [ckpt] [lp_steps] [bs]
python mai.py gen ckpt audio LEVEL [DIFF=5] [BPM] [out] [DX|STD]   -> maidata.txt (BPM only for the header)
python mai.py eval ckpt|init [N]             held-out: audio loss gap, beat/onset hit, F1 vs real, note mix
python mai.py onsetcal                       onset-hit metric on real charts vs shuffled times
python mai.py selftest

One 16.376 s window, laid out like v32 trains (data_utils._pad_and_split_token_sequence):
  osu! class prefix (gamemode, LV in the difficulty slot, ...) SRC DIFF TYPE [NO_AUDIO] SOS
  timing_sos (T BEAT|MEASURE|TIMING_POINT)* timing_eos  map_sos (T SNAP note...)* map_eos EOS
T = floor(10 ms) steps from window start, SNAP = smallest beat divisor 1..16 within 2 ms (0 = none).
Ids: pretrained input ids 0..12504 and output ids 0..4096 untouched; new token k = input 12505+k = output 4097+k.
"""
import glob, json, math, os, pickle, random, re, subprocess, sys, time
from pathlib import Path
import numpy as np

import simai

HERE = Path(__file__).parent
DATA = Path("/mnt/linux-nvme0/maigen-data")
CACHE = DATA / "cache.pkl"
M8R = Path.home() / "mapperatorinator"
SR, HOP, FRAMES = 16000, 128, 2048
NSAMP = (FRAMES - 1) * HOP                 # 262016 samples -> 2048 mel frames
WIN = NSAMP / SR                           # 16.376 s
NT = 1637                                  # T0..T1637, v32's time range
DMAX, WMAX = 800, 200                      # caps (10 ms steps): 8 s durations, 2 s slide waits
IN0, OUT0 = 12505, 4097                    # pretrained vocab sizes (decoder input / output)
PAD, SOS, EOS, TSOS, TEOS, MSOS, MEOS = 0, 1, 2, 3, 4, 5, 6
T0, SNAP0, BEAT, MEASURE, TPOINT = 9, 1647, 4081, 4082, 4083
LVS = [f"LV_{i}" for i in range(1, 7)] + [f"LV_{i}{s}" for i in range(7, 15) for s in ("", "+")] + ["LV_15"]
COND = ["SRC_official", "SRC_fan", "NO_AUDIO"] + [f"DIFF_{d}" for d in range(2, 7)] + LVS + ["LV_unk"] \
    + ["TYPE_DX", "TYPE_STD"]   # DX = touches allowed. Without it gen guessed STD from its own first notes (~0 touches)
HELD_OUT = 50
DIFF_WEIGHTS = {2: 0.3, 3: 0.5, 4: 1.0, 5: 2.0, 6: 2.5}   # training chart weights: stop wasting ~39% compute on Basic/Adv
DW0 = OUT0 + len(COND); DW1 = DW0 + DMAX + 1 + WMAX + 1   # default D/W span for current COND; Decoder uses m._new when loaded
GEN = dict(temp=0.9, top_p=0.9,
           kind_top_p=0.0,                 # > 0 (with shape): top-p over note KINDS, the position inside a kind uncut
                                           # (token top-p cuts slides / touches, whose mass is spread), sample_step
           touch_seed=8.0,                 # odds x this for the first touch in a window, see Decoder.run
           pos_temp=0.9,                   # temperature for WHERE a note goes; its kind keeps temp (Decoder.run)
           sym=0.0,                        # log-odds bonus: 2nd note of a moment on the 1st one's screen-axis partner
           pat=0.0,                        # log-odds bonus: a single continues its stream's jack / trill / spin
           copy=0.0,                       # log-odds bonus: rhythm + D4-mapped positions of the audio's source measure
           copy_sim=0.85,                  # measure_sim needed for a source measure
           slide=1.2,                      # odds x this for a slide (vs tap/hold/touch); 1.2-1.25: slides .133 -> .164
                                           # (real .156), onset +.015 (scorecard 2026-11-24, c1 / slide125)
           dur_free=0.0,                   # > 0: a slide's shape / duration / wait and a hold's duration at temp 1 with
                                           # this top-p. temp + top-p 0.9 collapse them onto the commonest kind:
                                           # half-beat slides 86% (real 67%), straight 69% (52%), curved ~1% each (3%)
           grid_fit=0.0,                   # 1: no .osu -> straighten the generated beats into BPM segments (fit_grid)
           cfg=1.0,                        # audio guidance: logits = no-audio + cfg x (audio - no-audio), 1 = off
           align=1.0,                      # 1: the model hears an .osu's grid moved onto the official charts' audio
                                           # alignment, the chart is written back on the .osu timing (gen)
           plan=8.0, plan_k=4.0,                # 8: scorecard section density ~ real 0.45 -> 0.65 (plan8), user: v4c > v4b
           osu_plan=1.0,                   # 1: with plan, an .osu next to the audio says where it is busy (gen)
           osu_rhythm=0.0,                 # log-odds bonus for a note's time bin within +-10 ms of an .osu object
                                           # (WHEN only: the T group keeps its total mass), tools/follow.py
           nps_cap=0.0,                    # 1: plan capped at official p90 notes/s for the level (arcade density, NPS_LV)
                                           # 0: no cap. Our charts are for simulators, not the 43" cabinet (user
                                           # 2026-11-24); the cap only ever bound on songs denser than any official
                                           # chart (The Deceit -37..41%), never on the scorecard songs
           thin_beats=0.0,                 # 1: thin() collapses beat by beat (keeps bursts, dense songs like The Deceit);
                                           # 0: old drop-a-snap-class rule. Beat rule on 12 normal songs vs c1: +18
                                           # notes*, quieter measures busier*, weaker drops* -> opt-in only
           chains=2.0,                     # with plan: final-pass chains, keep the one whose 1/4-beat gap share is
                                           # closest to the drafts' median. One chain locks into 8ths or 16ths for
                                           # the whole song: The Deceit lv14 8 runs 4-38% (official 22%), 2/8 < 10%           # plan: draft chains whose agreed density per window the final chart follows
                                           # (0 = off), plan_k: candidates per window to pick the closest from
           rerank_sym=0.1,                 # cand_score weights (0 = the old pick by note count): off-axis doubles,
           rerank_mix=2.0,                 # recent note mix vs official (DX / STD), notes two_hands would drop;
           rerank_hands=1.0)               # all in "notes off the plan / plan" units. c1 vs base3 (12 songs paired):
                                           # axis doubles .27 -> .42 (real .35; sym 0.3 overshot to .58), drops 2.2
                                           # -> 0.5/chart, density + onset unchanged; costs measure reuse .16 -> .11
STAR_PER_LV = 0.42                         # maimai level -> osu! star slot, ponytail: rough guess, LV row learns the rest


# ── labels ──────────────────────────────────────────────────────────────

def level_value(s):
    m = re.fullmatch(r"(\d+)(\+|\.\d)?\??", (str(s) if s is not None else "").strip())
    if not m:
        return None
    v = int(m[1]) + (0.7 if m[2] == "+" else float(m[2]) if m[2] else 0)
    return v if 1.0 <= v <= 15.5 else None   # drop fan meme levels (0, 155555)


def lv_token(v, vocab=None):
    """Map numeric level -> LV token. Uses true maimai tiers (x.6..x.9 = x+ per zk.json) for current vocab,
    or legacy 0.5 buckets when generating with an older checkpoint whose new.json contains LV_14.5."""
    if v is None or v < 1.0 or v > 15.5:
        return "LV_unk"
    if vocab is not None and "LV_14.5" in vocab:
        return f"LV_{min(15.5, max(1, round(v * 2) / 2)):g}"
    if v >= 15.0 - 1e-6:
        return "LV_15"
    i = int(math.floor(v + 1e-6))
    return f"LV_{i}+" if i >= 7 and (v - i) >= 0.599 else f"LV_{i}"


def lv_num(name):
    """'LV_14+' -> 14.7, 'LV_14.5' -> 14.5, 'LV_14' -> 14.0"""
    s = name[3:]
    return int(s[:-1]) + 0.7 if s.endswith("+") else float(s)


def norm_title(s):
    """Normalized song title for leak-free official/fan train/held-out splitting."""
    import unicodedata
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"\((tv size|tv ver\.?|cut ver\.?|game ver\.?|short ver\.?|full ver\.?|.*?sped up.*?|.*?nightcore.*?)\)", "", s)
    return re.sub(r"[^\w]+", "", s)


def official_levels():
    z = json.load(open(HERE / "scout/zk.json"))
    names = ["basic", "advanced", "expert", "master", "remaster"]
    out = {}
    for s in z["songs"]:
        for sh in s["sheets"]:
            if sh["difficulty"] in names:
                v = sh.get("internalLevelValue") or sh.get("levelValue")
                out[(s["title"], sh["type"].upper(), names.index(sh["difficulty"]) + 2)] = v
    return out


_TOK = None
def otok():
    """Mapperatorinator's own tokenizer, for the class-prefix ids."""
    global _TOK
    if _TOK is None:
        sys.path.insert(0, str(M8R))
        from osuT5.osuT5.tokenizer import Tokenizer
        _TOK = Tokenizer.from_pretrained("OliBomby/Mapperatorinator-v32-mini")
    return _TOK


# ── audio + onsets ──────────────────────────────────────────────────────

def onsets(a):
    """spectral-flux onset times (s) of 16 kHz mono float audio. Same detector for every comparison."""
    import torch
    from numpy.lib.stride_tricks import sliding_window_view as sw
    S = torch.stft(torch.from_numpy(np.ascontiguousarray(a, np.float32)), 1024, 160,
                   window=torch.hann_window(1024), return_complex=True).abs()
    f = torch.relu(torch.log1p(100 * S[:, 1:]) - torch.log1p(100 * S[:, :-1])).sum(0).numpy()
    f = f / (f.max() + 1e-9)
    p = np.pad(f, 10, mode="edge")
    peak = (f == sw(p[7:-7], 7).max(1)) & (f >= sw(p, 21).mean(1) + 0.03)   # local max ±30 ms, above ±100 ms mean
    return (np.flatnonzero(peak) + 1) * 0.01


def onset_hit(times, on, tol=0.035):
    t = np.unique(np.round(np.asarray(times, np.float64), 2))
    if not len(t) or not len(on):
        return 0.0
    i = np.clip(np.searchsorted(on, t), 1, len(on) - 1)
    return float(np.mean(np.minimum(abs(on[i] - t), abs(on[i - 1] - t)) <= tol))


ATTACK_LAG = -8.0   # ms, official maimai charts: tools/offset.py, 30 Masters, notes -8.3 (IQR -9.6..-7.1), grid ticks -8.2


def attack_lag(a, times, span=80):
    """ms from `times` to the audio's attack peak around them (mean spectral flux at 1 ms steps, +-span ms, parabolic
    peak). Official Masters sit 8 ms after the peak, osu! timing 15..30 ms BEFORE it (Sukisuki +15.3, FUTURE DOMINATORS
    +30.3): an osu!-timed chart plays that much early next to every official chart. span < half the tick spacing,
    else the neighbouring tick's peak shows up at the window edge."""
    import torch
    S = torch.stft(torch.from_numpy(np.ascontiguousarray(a, np.float32)), 512, 16, window=torch.hann_window(512),
                   return_complex=True).abs()
    f = torch.relu(torch.log1p(100 * S[:, 1:]) - torch.log1p(100 * S[:, :-1])).sum(0).numpy()
    idx = np.round(np.unique(np.round(np.asarray(times, np.float64), 3)) * 1000).astype(int)
    idx = idx[(idx > 100) & (idx < len(f) - 100)]
    if len(idx) < 16:
        return None
    lags = np.arange(-int(span), int(span) + 1)
    p = np.array([f[idx + l].mean() for l in lags])
    k = int(np.argmax(p))
    if 0 < k < len(p) - 1:
        y0, y1, y2 = p[k - 1:k + 2]
        return float(lags[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2))
    return float(lags[k])


def grid_ticks(tps, end):
    """beats + half beats of a timing, the times attack_lag looks at when there are no notes yet."""
    bt = beat_grid(tps, end)[0].astype(np.float64)
    return np.sort(np.concatenate([bt, bt[:-1] + np.diff(bt) / 2]))


def align_tps(a, tps):
    """osu! timing -> where official charts sit on the audio. Returns (timing, ms moved or None when nothing is clear)."""
    tk = grid_ticks(tps, len(a) / SR)
    lag = attack_lag(a, tk, min(80, int(450 * float(np.median(np.diff(tk))))))
    if lag is None or abs(lag - ATTACK_LAG) > 60:
        return tps, None
    out = [(t + (lag - ATTACK_LAG) / 1000, b) for t, b in tps]
    if out[0][0] < 0:
        out[0] = (out[0][0] + 240 / out[0][1], out[0][1])
    return out, lag - ATTACK_LAG


def load_song(path):
    """int16 npy or any audio file -> float32 16 kHz mono, peak-normalised like v32 (normalize_audio)."""
    if str(path).endswith(".npy"):
        a = np.load(path).astype(np.float32)
    else:
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        a = np.frombuffer(pcm, np.int16).astype(np.float32)
    return a / max(1.0, float(np.abs(a).max()))


# ── build ───────────────────────────────────────────────────────────────

def note_tokens(n):
    toks = simai.notes_to_tokens([n])[1:]   # drop the T token
    return [f"D{min(int(t[1:]), DMAX)}" if re.fullmatch(r"D\d+", t) else
            f"W{min(int(t[1:]), WMAX)}" if re.fullmatch(r"W\d+", t) else t for t in toks]


def beat_grid(tps, end):
    """[(t, bpm)] BPM changes -> beat times + kind (0 beat, 1 measure, 2 timing point), 4/4 like most maimai."""
    bt, bk = [], []
    for i, (t0, bpm) in enumerate(tps):
        t1 = tps[i + 1][0] - 0.01 if i + 1 < len(tps) else end
        k = 0
        while t0 + k * 60 / bpm <= t1:
            bt.append(t0 + k * 60 / bpm)
            bk.append(2 if k == 0 else 1 if k % 4 == 0 else 0)
            k += 1
    return np.array(bt, np.float32), np.array(bk, np.int8)


def fit_grid(bt, bk, tol=0.015):
    """generated beats -> [(t, bpm)] for beat_grid: straight-line segments in beat index (a missing beat keeps its slot,
    a doubled one is dropped), a new segment where beats leave the line by > tol for 4 in a row, BPM rounded to
    0.5 when that still fits, start moved to the measure phase the model's MEASURE marks vote for."""
    bt, bk = np.asarray(bt, np.float64), np.asarray(bk)
    if len(bt) < 8:
        return None
    segs, i0 = [], 0
    while i0 < len(bt) - 4:
        P = float(np.median(np.diff(bt[i0:i0 + 9])))
        f = np.polyfit(np.round((bt[i0:i0 + 8] - bt[i0]) / P), bt[i0:i0 + 8], 1)
        off, j = [], len(bt)
        for jj in range(i0, len(bt)):
            off.append(abs(np.polyval(f, round((bt[jj] - f[1]) / f[0])) - bt[jj]) > tol)
            if sum(off[-6:]) >= 4:      # 4 of the last 6 beats left the line (a new tempo lines up now and then)
                j = jj - 5 + off[-6:].index(True)
                break
            if not off[-1] and jj - i0 >= 8 and (jj - i0) % 8 == 0:   # refit as the segment grows
                sel = slice(i0, jj + 1)
                f = np.polyfit(np.round((bt[sel] - f[1]) / f[0]), bt[sel], 1)
        segs.append((i0, j, f))
        i0 = max(j, i0 + 1)
    tps = []
    for i0, j, (period, off) in segs:
        bpm = 60 / period
        b2 = round(bpm * 2) / 2
        x = np.round((bt[i0:j] - off) / period)
        if np.abs(off + x * 60 / b2 - bt[i0:j]).max() <= tol or abs(b2 - bpm) < 0.02:
            bpm = b2
        p = 60 / bpm
        t0 = float(np.median(bt[i0:j] - x * p)) + x[0] * p       # least-absolute offset at the segment's first beat
        meas = bt[i0:j][bk[i0:j] > 0]
        if len(meas):     # measure phase: the beat offset (0..3) most MEASURE marks agree with
            ph = np.round((meas - t0) / p).astype(int) % 4
            t0 += int(np.bincount(ph, minlength=4).argmax()) * p
            t0 -= 4 * p * max(0, math.ceil((t0 - bt[i0] - 1e-6) / (4 * p)))
        if tps and abs(bpm - tps[-1][1]) < 0.01:
            continue
        tps.append((t0 if not tps else max(t0, tps[-1][0] + 1e-3), bpm))
    tps[0] = (tps[0][0] - math.floor(tps[0][0] / (240 / tps[0][1])) * 240 / tps[0][1], tps[0][1])   # back to before 0
    return tps


def snap_div(t, tps):
    """v32 rule: smallest divisor 1..16 putting t within 2 ms of the active timing point's grid, else 0."""
    t0, bpm = next(((a, b) for a, b in reversed(tps) if a <= t + 1e-6), tps[0])
    beats, mpb = (t - t0) * bpm / 60, 60 / bpm
    return next((i for i in range(1, 17) if abs(beats - round(beats * i) / i) * mpb < 0.002), 0)


def build():
    lv_off = official_levels()
    charts, other, stats = [], set(), dict(off_grid_bpm=0, misaligned=0)
    sources = [(p, "official") for p in sorted(glob.glob(str(DATA / "official/*/maidata.txt")))]
    sources += [(p, "fan") for p in sorted(glob.glob(str(HERE / "data/charts/*.txt")))]
    for i, (p, src) in enumerate(sources):
        text = Path(p).read_text(encoding="utf-8", errors="replace")
        timings = {}
        try:
            diffs, fields, _ = simai.parse_maidata(text, timings)
        except Exception:
            continue
        if src == "official":
            sid, audio = Path(p).parent.name, str(Path(p).parent / "audio.npy")
        else:
            sid = Path(p).stem
            audio = str(DATA / "fan" / f"{sid}.npy") if (DATA / "fan" / f"{sid}.npy").exists() else None
        on, song_len = None, None
        if audio:
            a = load_song(audio)
            on, song_len = onsets(a), len(a) / SR
        title_raw = fields.get("title", "").strip()
        ntitle = norm_title(title_raw) or f"__sid_{sid}"
        # For official songs, decide audio alignment at the song level from Master (if present): avoids dropping
        # sparse Basic/Adv charts on aligned songs AND catches misaligned songs whose Basic passed by chance.
        song_hit = None
        if src == "official" and audio and 5 in diffs and diffs[5]:
            song_hit = onset_hit([n.t for n in diffs[5]], on)
        for d, notes in diffs.items():
            tps = timings.get(d) or []
            if not notes or d < 2 or d > 6 or not tps:      # skip Easy and Utage
                continue
            if any(not 30 <= b <= 1000 for _, b in tps):     # stop/gimmick BPM tricks, the grid means nothing
                stats["off_grid_bpm"] += 1
                continue
            notes = sorted(notes, key=lambda n: (n.t, n.kind, n.pos))
            times = np.array([n.t for n in notes], np.float32)
            hit = onset_hit(times, on) if audio else None
            eff_hit = song_hit if song_hit is not None else hit
            use_audio = audio
            if audio and eff_hit < 0.6:                      # misaligned audio: keep the chart, songless
                stats["misaligned"] += 1
                use_audio = None
            if src == "official":
                lv = lv_off.get((title_raw, fields.get("type", "").strip(), d))
                ctype = fields.get("type", "").strip()
            else:
                lv = level_value(fields.get(f"lv_{d}"))
                ctype = "DX" if any(n.kind in ("touch", "thold") for n in notes) else "STD"   # fan: no type field
            end = max(n.t + max([n.dur] + [s.wait + s.dur for s in n.slides]) for n in notes)
            per = [note_tokens(n) for n in notes]
            for ts in per:
                other.update(ts)
            bt, bk = beat_grid(tps, end + 0.001)
            charts.append(dict(src=src, song=sid, title=ntitle, diff=d, lv=lv, type=ctype, audio=use_audio, hit=hit,
                               len=song_len if use_audio else end + 2.0, times=times,
                               snaps=np.array([snap_div(n.t, tps) for n in notes], np.int8),
                               toks=per, beat_t=bt, beat_k=bk))
        if i % 500 == 0:
            print(f"build {i}/{len(sources)}", flush=True)
    new = COND + [f"D{i}" for i in range(DMAX + 1)] + [f"W{i}" for i in range(WMAX + 1)] \
        + sorted(t for t in other if not re.fullmatch(r"[TDW]\d+", t))
    ix = {t: i for i, t in enumerate(new)}
    for c in charts:   # store new-token indices compactly
        c["off"] = np.cumsum([0] + [len(ts) for ts in c["toks"]]).astype(np.int32)
        c["toks"] = np.array([ix[t] for ts in c["toks"] for t in ts], np.int16)
    # Leak-free split by normalized title: STD/DX twins of the same song move together into held, and fan charts
    # sharing a held-out title are excluded from training via held_titles.
    off_titles = sorted({c["title"] for c in charts if c["src"] == "official" and c["audio"]})
    random.Random(0).shuffle(off_titles)
    held_titles = set(off_titles[:HELD_OUT])
    held = {c["song"] for c in charts if c["src"] == "official" and c["title"] in held_titles}
    tmp = CACHE.with_suffix(".tmp")
    pickle.dump(dict(new=new, charts=charts, held=held, held_titles=held_titles), open(tmp, "wb"))
    os.replace(tmp, CACHE)
    n = lambda f: sum(1 for c in charts if f(c))
    hits = [c["hit"] for c in charts if c["hit"] is not None]
    print(f"new tokens {len(new)}  charts {len(charts)}: official {n(lambda c: c['src'] == 'official')} "
          f"(levels known {n(lambda c: c['src'] == 'official' and c['lv'] is not None)}), "
          f"fan with audio {n(lambda c: c['src'] == 'fan' and c['audio'])}, songless {n(lambda c: not c['audio'])}, "
          f"held-out titles {len(held_titles)} ({len(held)} song ids), onset hit median {np.median(hits):.2f}, dropped {stats}")


# ── windows ─────────────────────────────────────────────────────────────

def rel(t, s):
    return min(NT, max(0, int((t - s) * 100 + 1e-3)))   # +1e-3 bins: float32 noise   # floor, like v32's int(ms * 0.1)


def prefix(c, s, audio, vocab=None):
    """v32 class tokens (get_class_vector order) + song_position, then our SRC/DIFF/TYPE/NO_AUDIO.
    Looks up condition ids in `vocab` (checkpoint's `new`, or current COND) so old and new vocabs both work."""
    tk, ms = otok(), max(1.0, c["len"] * 1000)
    from osuT5.osuT5.event import Event, EventType
    v = vocab if vocab is not None else COND
    cid = lambda name: IN0 + v.index(name)
    ids = [tk.encode_gamemode(0), cid(lv_token(c["lv"], v)), tk.mapper_unk, tk.year_unk,
           tk.encode(Event(EventType.HITSOUNDED, 1)), tk.encode_song_length(ms), tk.encode_global_sv(1.4),
           tk.cs_unk, tk.descriptor_unk, tk.encode_song_position(max(0.0, s) * 1000, ms),
           cid(f"SRC_{c['src']}"), cid(f"DIFF_{c['diff']}")]
    ids += [cid(f"TYPE_{c['type']}")] if c.get("type") and f"TYPE_{c['type']}" in v else []   # None: pre-TYPE checkpoint
    return ids + ([] if audio else [cid("NO_AUDIO")])


def window_seq(c, s, lb=0.0, audio=True, stop=None, d4=0, d4v=None, vocab=None):
    """input ids + target flags for the window at s. Notes before s + lb*WIN are unlabelled context.
    stop='timing' / 'map': return the prompt up to the end of that context's lookback part (for gen)."""
    cut = s + lb * WIN
    ids = prefix(c, s, audio, vocab=vocab) + [SOS, TSOS]
    tgt = [False] * (len(ids) - 1) + [True]
    lo, hi = np.searchsorted(c["beat_t"], [s, s + WIN])
    for k in range(lo, hi):
        t = float(c["beat_t"][k])
        if stop == "timing" and t >= cut:
            break
        ids += [T0 + rel(t, s), (BEAT, MEASURE, TPOINT)[c["beat_k"][k]]]
        tgt += [t >= cut] * 2
    if stop == "timing":
        return ids, tgt
    ids += [TEOS, MSOS]
    tgt += [True, True]
    lo, hi = np.searchsorted(c["times"], [s, s + WIN])
    if d4:
        assert d4v is not None
        k = lo
        while k < hi:
            t = float(c["times"][k])
            if stop == "map" and t >= cut:
                break
            j = k + 1
            while j < hi and float(c["times"][j]) == t:
                j += 1
            grp = [(int(c["snaps"][i]), d4v.map_note(c["toks"][c["off"][i]:c["off"][i + 1]], d4)) for i in range(k, j)]
            if len(grp) > 1:
                grp.sort(key=lambda x: d4v.sort_key(x[1]))   # match build()'s (t, kind, pos) order
            rt, is_t = T0 + rel(t, s), t >= cut
            for sn, mt in grp:
                nt = [rt, SNAP0 + sn] + [IN0 + x for x in mt]
                ids += nt
                tgt += [is_t] * len(nt)
            k = j
    else:
        for k in range(lo, hi):
            t = float(c["times"][k])
            if stop == "map" and t >= cut:
                break
            nt = [T0 + rel(t, s), SNAP0 + int(c["snaps"][k])] + (IN0 + c["toks"][c["off"][k]:c["off"][k + 1]]).tolist()
            ids += nt
            tgt += [t >= cut] * len(nt)
    if stop == "map":
        return ids, tgt
    return ids + [MEOS, EOS], tgt + [True, True]


def audio_window(a, s):
    i = int(round(s * SR))
    out = np.zeros(NSAMP, np.float32)
    lo, hi = max(0, i), min(len(a), i + NSAMP)
    if hi > lo:
        out[lo - i:hi - i] = a[lo:hi]
    return out


_PEAK = {}
def file_window(path, s):
    a = np.load(path, mmap_mode="r")
    if path not in _PEAK:
        _PEAK[path] = max(1.0, float(np.abs(a).max()))
    i = int(round(s * SR))
    lo, hi = max(0, i), min(len(a), i + NSAMP)
    out = np.zeros(NSAMP, np.float32)
    if hi > lo:
        out[lo - i:hi - i] = a[lo:hi] / _PEAK[path]
    return out


# ── model ───────────────────────────────────────────────────────────────

def load_model(new, ckpt=None):
    """v32-mini, decoder embedding = [pretrained 12505 | new], head = [pretrained 4097 | new]."""
    import torch, torch.nn as nn, torch.nn.functional as F
    sys.path.insert(0, str(M8R))
    from osuT5.osuT5.model.modeling_mapperatorinator import Mapperatorinator

    class Rows(nn.Module):
        def __init__(self, old, new, head):
            super().__init__()
            self.old, self.new, self.head = nn.Parameter(old), nn.Parameter(new), head
        def forward(self, x):
            w = torch.cat([self.old, self.new])
            return F.linear(x, w.to(x.dtype)) if self.head else F.embedding(x, w)

    m = Mapperatorinator.from_pretrained("OliBomby/Mapperatorinator-v32-mini")
    E, H = m.decoder_embedder.weight.data.clone(), m.transformer.proj_out.weight.data.clone()
    g = torch.Generator().manual_seed(0)
    def like(rows, n):   # new rows at the pretrained table's scale (mean + covariance), not std 0.02
        mu, C = rows.mean(0), torch.cov(rows.T) + 1e-4 * torch.eye(rows.shape[1])
        return mu + torch.randn(n, rows.shape[1], generator=g) @ torch.linalg.cholesky(C).T
    nE, nH = like(E[:OUT0], len(new)), like(H[:OUT0], len(new))
    offs = like(E[:OUT0], 2) - E[:OUT0].mean(0), like(H[:OUT0], 2) - H[:OUT0].mean(0)
    tk = otok()
    for k, name in enumerate(new):
        if re.fullmatch(r"[DW]\d+", name):   # durations/waits start as time rows + a per-kind offset
            j = int(name[0] == "W")
            nE[k] = E[T0 + int(name[1:])] + 0.5 * offs[0][j]
            nH[k] = H[T0 + int(name[1:])] + 0.5 * offs[1][j]
        elif name.startswith("LV_"):         # level sits in v32's difficulty slot: interpolate smoothly across 1..7*
            if name == "LV_unk":
                nE[k] = E[tk.diff_unk]
            else:
                stars = 1.0 + 6.0 * (min(15.0, max(1.0, lv_num(name))) - 1.0) / 14.0
                lo = math.floor(stars * 2) / 2
                hi = min(7.0, lo + 0.5)
                a = (stars - lo) / 0.5
                nE[k] = (1.0 - a) * E[tk.encode_diff(lo)] + a * E[tk.encode_diff(hi)]
    m.decoder_embedder = Rows(E, nE, False)
    m.transformer.proj_out = Rows(H, nH, True)
    m.no_audio = nn.Parameter(torch.zeros(1, 1, m.config.hidden_size))
    m._new = list(new)
    if ckpt:
        sd = torch.load(Path(ckpt) / "model.pt", map_location="cpu")
        old = json.loads((Path(ckpt) / "new.json").read_text())
        if old != list(new):   # vocab changed: carry rows over by token name (LV_x+ seeds from legacy LV_x.5 if present)
            oi = {t: i for i, t in enumerate(old)}
            for key, mod in (("decoder_embedder.new", m.decoder_embedder), ("transformer.proj_out.new", m.transformer.proj_out)):
                rows = mod.new.data.clone()
                for k, t in enumerate(new):
                    src_t = t if t in oi else (f"{t[:-1]}.5" if t.startswith("LV_") and t.endswith("+") and f"{t[:-1]}.5" in oi else None)
                    if src_t is not None:
                        rows[k] = sd[key][oi[src_t]]
                sd[key] = rows
        m.load_state_dict(sd)
    return m


def encode(m, wave, widx):
    """encoder on the unique windows; widx maps each sequence to its window (-1 = songless -> no_audio).
    Gradients only when some encoder weights train (MAI_ENC_LAYERS) and grad is on (not in gen / held-out eval)."""
    import torch
    na = m.no_audio.expand(1, FRAMES // 2, -1)
    if len(wave):
        grad = torch.is_grad_enabled() and any(p.requires_grad for p in m.transformer.model.encoder.parameters())
        with torch.set_grad_enabled(grad):
            x = m.spectrogram(wave).transpose(1, 2)
            if getattr(m, "compiled", False):
                torch._dynamo.maybe_mark_dynamic(x, 0)
            e = m.transformer.model.encoder(input_features=x).last_hidden_state
        table = torch.cat([e, na.to(e.dtype)])
    else:
        table = na
    return table[widx.where(widx >= 0, len(wave))]


def to_out(ids):
    """input id -> output id (new tokens shift down; T/SNAP/specials are the same in both)."""
    return ids.where(ids < IN0, ids - IN0 + OUT0) if hasattr(ids, "where") else (ids if ids < IN0 else ids - IN0 + OUT0)


def to_in(o):
    return o if o < OUT0 else o - OUT0 + IN0


# ── train ───────────────────────────────────────────────────────────────

class Sampler:
    """random windows. A unit = one audio window + up to `share` charts of that song at the same offset
    (one encoder pass serves all of them; the frozen encoder was 35% of a step)."""
    def __init__(self, charts, songless_share=0.1, share=2, lb_prob=0.5, seed=None, d4=False, audio_drop=0.0, new=None,
                 diff_weights=None, start0_prob=0.0):
        assert 0.0 <= audio_drop <= 1.0, audio_drop
        assert not d4 or new is not None, "d4=True requires new vocab"
        self.songed = [c for c in charts if c["audio"]]
        self.songless = [c for c in charts if not c["audio"]]
        self.by_song = {}
        for c in self.songed:
            self.by_song.setdefault(c["song"], []).append(c)
        self.songless_share, self.share, self.lb_prob = songless_share, share, lb_prob
        self.audio_drop = float(audio_drop)
        self.new = new
        self.d4v = simai.D4Vocab(new) if d4 else None
        self.diff_weights = dict(diff_weights) if diff_weights else None
        self.w_songed = [self.diff_weights.get(c["diff"], 1.0) for c in self.songed] if self.diff_weights else None
        self.w_songless = [self.diff_weights.get(c["diff"], 1.0) for c in self.songless] if self.diff_weights else None
        self.start0_prob = float(start0_prob)
        self.rng = random.Random(seed)

    def _pick(self, pool, weights):
        return self.rng.choices(pool, weights=weights, k=1)[0] if weights is not None else self.rng.choice(pool)

    def _pick_others(self, others, k):
        if len(others) <= k:
            return list(others)
        if not self.diff_weights:
            return self.rng.sample(others, k)
        rem = list(others)
        out = []
        for _ in range(k):
            w = [self.diff_weights.get(x["diff"], 1.0) for x in rem]
            ch = self.rng.choices(rem, weights=w, k=1)[0]
            out.append(ch); rem.remove(ch)
        return out

    def unit(self):
        r = self.rng
        at0 = self.start0_prob > 0 and r.random() < self.start0_prob
        lb = lambda: 0.0 if at0 else (0.2 if r.random() < self.lb_prob else 0.0)
        # only the D4 elements that keep the screen axes (same, rot180, mirrorH, mirrorV): official Masters have 8.3x
        # more vertical-axis (p+q = 9) than horizontal-axis doubles, the quarter turns would swap them (Neon review)
        g = lambda: r.choice((0, 2, 5, 7)) if self.d4v is not None else 0
        if not self.songless or r.random() >= self.songless_share:
            c = self._pick(self.songed, self.w_songed)
            s = 0.0 if at0 else r.uniform(0.0, max(0.0, c["len"] - 0.5 * WIN))
            others = [x for x in self.by_song[c["song"]] if x is not c]
            cs = [c] + self._pick_others(others, min(self.share - 1, len(others)))
            keep = [not (self.audio_drop and r.random() < self.audio_drop) for _ in cs]
            wv = file_window(c["audio"], s) if any(keep) else None
            return wv, [window_seq(x, s, lb(), kp, d4=g(), d4v=self.d4v, vocab=self.new) for x, kp in zip(cs, keep)]
        c = self._pick(self.songless, self.w_songless)
        s = 0.0 if at0 else r.uniform(0.0, max(0.0, c["len"] - 0.5 * WIN))
        return None, [window_seq(c, s, lb(), False, d4=g(), d4v=self.d4v, vocab=self.new)]

    def units(self, n):
        out = []
        while sum(len(u[1]) for u in out) < n:
            out.append(self.unit())
        return out

    def batches(self, bs, group=32):
        """group*bs sequences, length-bucketed into batches (less padding: group=32 adds +7-8% over group=8), shuffled."""
        us = sorted(self.units(bs * group), key=lambda u: max(len(s[0]) for s in u[1]))
        out, cur = [], []
        for u in us:
            cur.append(u)
            if sum(len(x[1]) for x in cur) >= bs:
                out.append(cur); cur = []
        self.rng.shuffle(out)
        return out


def to_tensors(units, augment=True, L=1536):
    """units -> (waves U x NSAMP, ids, labels, widx). Input-only augs: 50% of seqs get moment-grouped ±20 ms T jitter
    on map notes (keeps simultaneous doubles together and leaves the TSOS..TEOS beat grid clean), plus 25% random SNAP."""
    import torch
    na_id = IN0 + COND.index("NO_AUDIO")
    waves = [u[0] for u in units if u[0] is not None]
    seqs, widx, k = [], [], 0
    for wv, ss in units:
        for sq in ss:
            seqs.append(sq)
            has_audio = wv is not None and sq[0][sq[0].index(SOS) - 1] != na_id
            widx.append(k if has_audio else -1)
        k += wv is not None
    L = min(L, max(len(s) for s, _ in seqs))
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    for i, (s, t) in enumerate(seqs):
        s, t = torch.tensor(s[:L]), torch.tensor(t[:L])
        ids[i, :len(s)] = s
        lab[i, :len(s) - 1] = torch.where(t[1:], to_out(s[1:]), -100)
    if augment:
        for i in range(ids.shape[0]):
            if torch.rand(()).item() < 0.5:
                ms = (ids[i] == MSOS).nonzero(as_tuple=False)
                if ms.numel():
                    m0 = int(ms[0].item()) + 1
                    seg = ids[i, m0:]
                    tp = ((seg >= T0) & (seg <= T0 + NT)).nonzero(as_tuple=False)[:, 0]
                    if tp.numel():
                        tv = seg[tp]
                        new_m = torch.ones(tv.shape[0], dtype=torch.bool)
                        new_m[1:] = tv[1:] != tv[:-1]
                        mid = new_m.cumsum(0) - 1
                        jit = torch.randint(-2, 3, (int(mid[-1].item()) + 1,))
                        ids[i, m0 + tp] = (tv + jit[mid]).clamp(T0, T0 + NT)
        isS = (ids >= SNAP0) & (ids < SNAP0 + 17) & (torch.rand(ids.shape) < 0.25)
        ids = torch.where(isS, torch.randint(SNAP0, SNAP0 + 17, ids.shape), ids)
    w = torch.from_numpy(np.stack(waves)) if waves else torch.zeros(0, NSAMP)
    return w, ids, lab, torch.tensor(widx)


def to_dev(b, dev="cuda"):
    return tuple(x.to(dev, non_blocking=True) for x in b)


def compile_model(m):
    """torch.compile the decoder in place (Module.compile keeps state_dict keys, no _orig_mod prefix).
    Batch size and length vary per step, loss_fn marks them dynamic so it compiles once, not once per shape."""
    m.transformer.model.decoder.compile()
    m.transformer.model.encoder.compile()   # windows per step vary: encode() marks dim 0 dynamic
    m.compiled = True


def valid_out_tables(m, dev):
    """cached (valid_mask [V], out_to_valid [V]) on dev: excludes dead osu! and prefix-only COND output tokens
    so softmax and label smoothing only cover the ~2,769 valid maimai output classes."""
    import torch
    cache = getattr(m, "_vout_cache", None)
    if cache is not None and cache[0].device == dev:
        return cache
    new = getattr(m, "_new", None)
    V = m.transformer.proj_out.old.shape[0] + m.transformer.proj_out.new.shape[0]
    n0 = OUT0 + (new.index("D0") if new is not None and "D0" in new else len(COND))
    vmask = torch.zeros(V, dtype=torch.bool, device=dev)
    vmask[[EOS, TSOS, TEOS, MSOS, MEOS, BEAT, MEASURE, TPOINT]] = True
    vmask[T0:SNAP0 + 17] = True
    vmask[n0:] = True
    remap = torch.full((V,), -1, dtype=torch.long, device=dev)
    remap[vmask] = torch.arange(int(vmask.sum()), device=dev)
    m._vout_cache = (vmask, remap)
    return m._vout_cache


def loss_fn(m, w, ids, lab, widx, smooth=0.0, return_logits=True):
    """CE on target positions over valid maimai output classes only (dead osu!/COND tokens excluded from softmax and
    label smoothing). When return_logits=False (training), slices proj_out to valid rows before F.linear (+12% measured,
    exact same math). Returns (loss, masked_logits or None, labels)."""
    import torch, torch.nn.functional as F
    vmask, remap = valid_out_tables(m, ids.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        enc = encode(m, w, widx)
        x = m.decoder_embedder(ids)
        if getattr(m, "compiled", False):
            for t in (x, enc):
                torch._dynamo.maybe_mark_dynamic(t, 0)
            torch._dynamo.maybe_mark_dynamic(x, 1)
        h = m.transformer.model.decoder(inputs_embeds=x, encoder_hidden_states=enc).last_hidden_state
        keep = lab != -100
        hk = h[keep]
        if return_logits:
            logits = m.transformer.proj_out(hk)
        else:
            ho = m.transformer.proj_out
            n_old = ho.old.shape[0]
            wv = torch.cat([ho.old[vmask[:n_old]], ho.new[vmask[n_old:]]])
            logits_v = F.linear(hk, wv.to(hk.dtype))
    y = lab[keep]
    if return_logits:
        lf = logits.float()
        return F.cross_entropy(lf[:, vmask], remap[y], label_smoothing=smooth), lf.masked_fill(~vmask, -float("inf")), y
    return F.cross_entropy(logits_v.float(), remap[y], label_smoothing=smooth), None, y


def heldout(m, te, n=10):
    """teacher-forced loss on fixed held-out windows: (all targets, T tokens only)."""
    import torch, torch.nn.functional as F
    sp = Sampler(te, 0.0, 1, 0.0, seed=0)
    a, t = [], []
    with torch.no_grad():
        for _ in range(n):
            loss, logits, y = loss_fn(m, *to_dev(to_tensors(sp.units(8), augment=False)))
            isT = (y >= T0) & (y <= T0 + NT)
            a.append(loss.item()); t.append(F.cross_entropy(logits.float()[isT], y[isT]).item())
    return float(np.mean(a)), float(np.mean(t))


def train(minutes, ckpt=None, lp_steps=500, bs=8, share=2, lr_new=None, lr_ft=5e-5, songless_share=0.1):
    """LP-FT: first lp_steps train only the new rows + no_audio, then also the decoder (encoder stays frozen).
    minutes=0: no time limit, constant lr after warmup, Ctrl+C saves and exits."""
    import queue, threading, torch
    from tqdm import tqdm
    data = pickle.load(open(CACHE, "rb"))
    new = data["new"]
    d4 = os.environ.get("MAI_D4", "0").strip().lower() not in ("", "0", "false", "no")
    official_only = os.environ.get("MAI_OFFICIAL_ONLY", "0").strip().lower() not in ("", "0", "false", "no")
    audio_drop = float(os.environ.get("MAI_AUDIO_DROP") or 0)
    grad_acc = max(1, int(os.environ.get("MAI_GRAD_ACC", 1)))
    group = max(1, int(os.environ.get("MAI_GROUP", 32)))
    use_dw = os.environ.get("MAI_DIFF_WEIGHTS", "1").strip().lower() not in ("", "0", "false", "no")
    diff_weights = DIFF_WEIGHTS if use_dw else None
    assert 0.0 <= audio_drop <= 1.0, audio_drop
    held_titles = data.get("held_titles", set())
    tr = [c for c in data["charts"]
          if c["song"] not in data["held"] and c.get("title") not in held_titles
          and (not official_only or (c["src"] == "official" and c["audio"]))]
    if official_only:
        songless_share = 0.0
    te = [c for c in data["charts"] if c["song"] in data["held"] and c["audio"]]
    ckpt = None if ckpt in (None, "", "-", "none") else ckpt
    m = load_model(new, ckpt).cuda().train()
    lp_steps, bs, share = int(lp_steps), int(bs), int(share)
    lr_ft, songless_share = float(lr_ft), float(songless_share)
    if lr_new in ("", "-", "none"):
        lr_new = None
    if ckpt:
        lp_steps = 0
    # On resume, already-trained new rows use lr_ft (not 10x higher 5e-4); from scratch uses 5e-4 in LP -> 2*lr_ft in FT
    env_lr_new = os.environ.get("MAI_LR_NEW")
    if lr_new is not None or env_lr_new:
        lr_new_lp = lr_new_ft = float(env_lr_new if env_lr_new else lr_new)
    elif ckpt:
        lr_new_lp = lr_new_ft = float(lr_ft)
    else:
        lr_new_lp, lr_new_ft = 5e-4, 2.0 * float(lr_ft)
    fresh = [m.decoder_embedder.new, m.transformer.proj_out.new, m.no_audio]
    fresh_ids = {id(p) for p in fresh}
    enc_ids = {id(p) for p in m.transformer.model.encoder.parameters()}
    rest = [p for p in m.parameters() if id(p) not in enc_ids and id(p) not in fresh_ids]
    no_decay = {id(m.decoder_embedder.old), id(m.transformer.proj_out.old)}
    split_wd = lambda ps: ([p for p in ps if p.ndim >= 2 and id(p) not in no_decay],
                           [p for p in ps if p.ndim < 2 or id(p) in no_decay])
    for p in m.transformer.model.encoder.parameters():
        p.requires_grad_(False)
    # MAI_ENC_LAYERS=N: the top N encoder layers (+ final norm) train too, at MAI_LR_ENC: "listen better" (2026-11-16)
    enc, nl, lr_enc = m.transformer.model.encoder, int(os.environ.get("MAI_ENC_LAYERS", 0)), float(os.environ.get("MAI_LR_ENC", 1e-5))
    enc_train = [p for l in enc.layers[len(enc.layers) - nl:] for p in l.parameters()] if nl else []
    if nl and getattr(enc, "layer_norm", None) is not None:
        enc_train += list(enc.layer_norm.parameters())
    for p in enc_train:
        p.requires_grad_(True)
    if os.environ.get("MAI_COMPILE", "1") != "0":   # MAI_COMPILE=0 = eager (A/B, debugging)
        compile_model(m)   # -24% s/step in real training (252 -> 192 ms), same loss; ~1 min warmup total
    for p in rest:
        p.requires_grad_(lp_steps == 0)
    r_dec, r_nod = split_wd(rest)
    groups = [dict(params=fresh, lr=lr_new_lp, weight_decay=0.0, role="fresh"),
              dict(params=r_dec, lr=lr_ft, weight_decay=0.01, role="rest"),
              dict(params=r_nod, lr=lr_ft, weight_decay=0.0, role="rest")]
    if enc_train:
        e_dec, e_nod = split_wd(enc_train)
        if e_dec:
            groups.append(dict(params=e_dec, lr=lr_enc, weight_decay=0.01, role="enc"))
        if e_nod:
            groups.append(dict(params=e_nod, lr=lr_enc, weight_decay=0.0, role="enc"))
    opt = torch.optim.AdamW(groups, fused=True)   # fused: +5% measured
    opt_loaded = False
    if ckpt and (Path(ckpt) / "opt.pt").exists() and not os.environ.get("MAI_FRESH_OPT"):
        old_v = json.loads((Path(ckpt) / "new.json").read_text())
        if old_v == list(new):
            try:
                opt.load_state_dict(torch.load(Path(ckpt) / "opt.pt", map_location="cpu"))
                opt_loaded = True
            except ValueError:
                pass
    out = DATA / "runs" / time.strftime("%Y%m%d-%H%M")
    if (out / "model.pt").exists():
        out = DATA / "runs" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "new.json").write_text(json.dumps(new))
    logf = open(out / "log.txt", "a")
    def log(msg):
        tqdm.write(msg); logf.write(msg + "\n"); logf.flush()
    def save():
        torch.save(m.state_dict(), out / "model.tmp")
        os.replace(out / "model.tmp", out / "model.pt")   # Ctrl+C mid-save never leaves a broken model.pt
        torch.save(opt.state_dict(), out / "opt.tmp")
        os.replace(out / "opt.tmp", out / "opt.pt")

    q = queue.Queue(maxsize=32)
    def producer():   # CPU batch prep overlaps the GPU step (was 37 ms of ~280 ms, serial)
        sp = Sampler(tr, songless_share, share, d4=d4, audio_drop=audio_drop, new=new,
                     diff_weights=diff_weights, start0_prob=0.08)
        while True:
            for b in sp.batches(bs, group=group):
                q.put(tuple(x.pin_memory() for x in to_tensors(b)))
    threading.Thread(target=producer, daemon=True).start()

    budget = minutes * 60
    vmask, _ = valid_out_tables(m, torch.device("cuda"))
    if enc_train:
        log(f"encoder: top {nl} layers train at lr {lr_enc:g} ({sum(p.numel() for p in enc_train) / 1e6:.1f}M params)")
    flags = [f for f in (d4 and "d4", official_only and "official_only", audio_drop and f"audio_drop={audio_drop:g}",
                         use_dw and "diff_weights", grad_acc > 1 and f"grad_acc={grad_acc}",
                         ckpt and f"ckpt={Path(ckpt).name}" + ("+opt" if opt_loaded else "")) if f]
    log(f"train {len(tr)} charts, new tokens {len(new)} (valid out {int(vmask.sum())}/{len(vmask)}), LP {lp_steps} steps, "
        f"bs {bs}x{grad_acc}, grp {group}, share {share}, lr_new {lr_new_lp:g}->{lr_new_ft:g} lr_ft {lr_ft:g}"
        f"{', ' + ' '.join(flags) if flags else ''}, "
        f"{'no time limit (Ctrl+C to stop)' if not budget else f'{minutes} min'}, out {out}")
    t0, step, acc, nseq = time.time(), 0, None, 0
    bar = tqdm(unit="step", dynamic_ncols=True, smoothing=0.05)
    try:
        while not budget or (el := time.time() - t0) < budget:
            if step == lp_steps and lp_steps:
                for p in rest:
                    p.requires_grad_(True)
                torch._dynamo.reset()   # compiled graph does NOT guard requires_grad: without this the decoder never trains (measured)
                log(f"step {step}: LP done, decoder unfrozen at lr {lr_ft:g}, new rows at {lr_new_ft:g}")
            decay = 1.0 if not budget else 0.5 * (1 + math.cos(math.pi * el / budget))
            cur_new = (lr_new_lp if step < lp_steps else lr_new_ft) * min(1.0, (step + 1) / 100) * decay
            cur_ft = lr_ft * min(1.0, max(0, step - lp_steps + 1) / 200) * decay
            cur_enc = lr_enc * min(1.0, max(0, step - lp_steps + 1) / 200) * decay
            for pg in opt.param_groups:
                pg["lr"] = cur_new if pg["role"] == "fresh" else cur_ft if pg["role"] == "rest" else cur_enc
            opt.zero_grad(set_to_none=True)
            step_loss = None
            for _ in range(grad_acc):
                w, ids, lab, widx = to_dev(q.get())
                loss, _, _ = loss_fn(m, w, ids, lab, widx, smooth=0.1, return_logits=False)
                (loss / grad_acc).backward()
                step_loss = loss.detach() if step_loss is None else step_loss + loss.detach()
                nseq += ids.shape[0]
            torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            opt.step()
            acc = step_loss / grad_acc if acc is None else acc + step_loss / grad_acc   # no per-step sync
            step += 1
            bar.update(1)
            if step % 50 == 0:
                l = acc.item() / 50; acc = None
                win_s = nseq / (time.time() - t0)
                bar.set_postfix_str(f"loss {l:.3f}  {win_s:.1f} win/s  vram {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                logf.write(f"step {step} loss {l:.3f} {win_s:.1f} win/s {(time.time() - t0) / 60:.1f} min\n"); logf.flush()
            if step % 2000 == 0:
                m.eval(); ha, ht = heldout(m, te); m.train()
                save()
                log(f"step {step} ({(time.time() - t0) / 60:.0f} min): held-out loss {ha:.3f}, T-tokens {ht:.3f}, saved")
    except KeyboardInterrupt:
        log("Ctrl+C, saving")
    bar.close()
    save()
    log(f"DONE steps {step}, {(time.time() - t0) / 60:.0f} min, saved {out}\nnext: python mai.py eval {out}")


# ── generate ────────────────────────────────────────────────────────────

def partners(p):
    """screen-axis partners of button / A,B-ring position p (MAIMAI.md): vertical axis p+q=9, horizontal p+q=5 or 13."""
    return {9 - p, 5 - p if p <= 4 else 13 - p}


def continues(s):
    """positions that continue the pattern of singles s (oldest first): jack, ordered 2-4 button cycle, spin."""
    out = set()
    if len(s) >= 2 and s[-1] == s[-2]:
        out.add(s[-1])
    for per in (2, 3, 4):
        if len(s) > per and s[-1] == s[-1 - per] and s[-1] != s[-2]:
            out.add(s[-per])
    if len(s) >= 3:
        d = (s[-1] - s[-2] + 4) % 8 - 4
        if abs(d) == 1 and (s[-2] - s[-3] + 4) % 8 - 4 == d:
            out.add((s[-1] - 1 + d) % 8 + 1)
    return out


D4 = [lambda p, r=r: (p - 1 + 2 * r) % 8 + 1 for r in range(4)] + [lambda p, c=c: (c - p + 1) % 8 + 1 for c in (1, 3, 5, 7)]
D4_NAMES = ["same", "rot90", "rot180", "rot270", "diag1", "mirrorH", "diag5", "mirrorV"]   # mirrorV = left-right
D4_P = np.array([268, 27, 114, 19, 4, 54, 3, 521], float)   # transform of real measure reuses, 60 official Masters
D4_P /= D4_P.sum()
RING_P = np.array([[139, 364, 488,  89, 149, 279, 342, 345],
                   [313, 364, 197, 226, 212, 197, 465,  53],
                   [364, 106, 169, 195, 279, 412, 405, 310],
                   [428,  57,  29,  75, 496, 496, 135,  83],
                   [434, 150,  89, 460, 285,  60, 135,  51],
                   [372,  99, 178, 334, 391, 419, 458, 454],
                   [327, 369, 153, 286, 409,  89, 197,  71],
                   [433, 201, 209,  27, 283, 433,  15, 434]])   # ring-pair prior, per previous two buttons


def measure_sim(a, bt, bk):
    """measure starts + cosine similarity between measures' log-mel (16 slots x 64 bands, song mean removed).
    Real official Masters: best earlier match >= 0.9 -> that measure's pattern is reused (D4) 34%, random 1%."""
    import torch, torchaudio
    S = torch.log(torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, hop_length=160, n_mels=64)(torch.from_numpy(a)) + 1e-6)
    S = (S - S.mean(1, keepdim=True)).numpy()
    ms = np.asarray(bt, np.float64)[np.asarray(bk) > 0]
    fr = lambda x: min(S.shape[1] - 1, int(x * 100))
    F = []
    for m0, m1 in zip(ms, ms[1:]):
        sl = np.linspace(m0, m1, 17)
        v = np.concatenate([S[:, fr(x):max(fr(x) + 1, fr(y))].mean(1) for x, y in zip(sl, sl[1:])])
        F.append(v / (np.linalg.norm(v) + 1e-9))
    F = np.array(F).reshape(len(F), -1)
    return ms, F @ F.T


class Shape:
    """decode-time priors (GEN pos_temp / sym / pat / copy) as additive log-odds. Each row keeps its chain's moments
    (t, buttons, A/B ring touches): the whole chain so far + what the row samples; groups = token sets whose WHERE is
    sampled at pos_temp."""
    def __init__(self, new, bt, a=None, bk=None, k=1, busy=None):
        import torch
        ix = {t: OUT0 + i for i, t in enumerate(new)}
        self.V, self.bt, self.k = OUT0 + len(new), np.asarray(bt, np.float64), k
        self.btn = {ix[f"{kd}_{p}"]: p for kd in ("TAP", "HOLD", "SLIDE") for p in range(1, 9)}
        self.ring = {ix[t]: (t[6], int(t[7])) for t in ix if len(t) == 8 and t[:7] in ("TOUCH_A", "TOUCH_B")}
        self.name = {i: t for t, i in ix.items()}
        self.at = {}
        for i, p in self.btn.items():
            self.at.setdefault(p, []).append(i)
        for i, rp in self.ring.items():
            self.at.setdefault(rp, []).append(i)
        # (token ids, WHERE temperature): the model sets each group's total mass, biases only move mass inside a group
        self.groups = [(torch.tensor([ix[t] for t in new if t.startswith(g)], device="cuda"), "pos_temp")
                       for g in ("TAP_", "HOLD_", "SLIDE_", "TOUCH_")] + \
                      [(torch.tensor([ix[f"E{p}"] for p in range(1, 9)], device="cuda"), "pos_temp"),   # slide end
                       (torch.arange(T0, T0 + NT + 1, device="cuda"), "temp")]                         # time: WHEN
        self.style = torch.tensor([ix[f"S{sh}"] for sh in simai.SHAPES if f"S{sh}" in ix], device="cuda")
        self.osu = None
        if GEN["osu_rhythm"] and busy is not None and len(busy):   # absolute 10 ms bins, bin k = [k, k+1) x 10 ms
            idx = np.floor(np.asarray(busy) * 100).astype(int)
            self.osu = np.zeros(idx.max() + NT + 3, np.float32)
            for d in (-1, 0, 1):
                self.osu[np.clip(idx + d, 0, None)] = GEN["osu_rhythm"]
        self.src = None
        if GEN["copy"] and a is not None and len(self.bt) > 8:
            self.ms, sim = measure_sim(a, bt, bk)
            self.src = [int(np.argmax(sim[i, :i])) if i and sim[i, :i].max() >= GEN["copy_sim"] else -1
                        for i in range(len(sim))]
            self.tf, self.rng = {}, np.random.default_rng(int(torch.randint(1 << 30, (1,))))
        self.active = True

    def moments(self, chain_notes):
        """placed chain notes [(t, [names])] -> [(t, buttons, ring)]"""
        out = []
        for t, ts in chain_notes:      # every note has its own T: same time = same moment
            if not out or abs(out[-1][0] - t) > 1e-3:
                out.append((t, [], []))
            out[-1][1].extend(int(x[-1]) for x in ts if x[:-1] in ("TAP_", "HOLD_", "SLIDE_"))
            out[-1][2].extend((x[6], int(x[7])) for x in ts if len(x) == 8 and x[:7] in ("TOUCH_A", "TOUCH_B"))
        return out

    def start(self, hist):
        """hist = moments per row; self.s = window start (set by generate)"""
        self.rows = [list(h) for h in hist]
        self.times = [[x[0] for x in h] for h in self.rows]

    def feed_row(self, b, o):
        st = self.rows[b]
        if T0 <= o <= T0 + NT:
            t = self.s + (o - T0) * 0.01 + 0.005
            if not st or abs(st[-1][0] - t) > 0.007:     # every note has its own T: same bin = same moment
                st.append((t, [], []))
                self.times[b].append(t)
        elif st and o in self.btn:
            st[-1][1].append(self.btn[o])
        elif st and o in self.ring:
            st[-1][2].append(self.ring[o])

    def beat(self, t):
        k = min(len(self.bt) - 2, max(0, int(np.searchsorted(self.bt, t)) - 1))
        return self.bt[k + 1] - self.bt[k] if len(self.bt) > 1 else 0.5

    def source(self, b, mi):
        """measure mi's audio source: (moments of the source measure mapped onto mi, D4 map) or None."""
        if mi + 1 >= len(self.ms):
            return None
        if mi < 0 or mi >= len(self.src) or self.src[mi] < 0:
            return None
        j, ms = self.src[mi], self.ms
        lo, hi = np.searchsorted(self.times[b], [ms[j] - 0.005, ms[j + 1] - 0.005])
        if hi - lo < 2:                           # never copy an (almost) empty measure
            return None
        scale = (ms[mi + 1] - ms[mi]) / (ms[j + 1] - ms[j])
        key = (b // self.k, mi)
        if key not in self.tf:
            self.tf[key] = int(self.rng.choice(8, p=D4_P))
        return [(ms[mi] + (t - ms[j]) * scale, bu) for t, bu, _ in self.rows[b][lo:hi]], D4[self.tf[key]]

    def bias(self):
        out = np.zeros((len(self.rows), self.V), np.float32)
        if self.osu is not None:   # WHEN: time bins on the .osu's objects, same for every row
            k0 = int(round(self.s * 100))
            seg = self.osu[k0:k0 + NT + 1]
            out[:, T0:T0 + len(seg)] += seg
        for b, m in enumerate(self.rows):
            if not m:
                continue
            t, bu, ri = m[-1]
            if not bu:
                ctx = [min(b0) for _, b0, _ in m[:-1] if b0][-2:]
                if len(ctx) == 2:
                    for q in ring_pair(*ctx):
                        out[b, self.at[q]] += 1.0
            if GEN["sym"] and len(bu) == 1:
                for q in partners(bu[0]):
                    out[b, self.at[q]] += GEN["sym"]
            if GEN["sym"] and len(ri) == 1:
                for q in partners(ri[0][1]):
                    out[b, self.at.get((ri[0][0], q), [])] += GEN["sym"]
            if GEN["pat"] and not bu:
                s, prev = [], t
                for t0, b0, _ in reversed(m[:-1]):
                    if not b0:
                        continue
                    if len(b0) != 1 or prev - t0 > self.beat(t0) + 1e-3:
                        break
                    s.append(b0[0]); prev = t0
                for q in continues(s[::-1]):
                    out[b, self.at[q]] += GEN["pat"]
            if self.src is not None and t >= self.s:
                mi = int(np.searchsorted(self.ms, t + 0.006)) - 1
                got = self.source(b, mi)
                if got:                       # this moment's position: the source moment's, through the measure's D4 map
                    src, f = got
                    near = [x for x in src if abs(x[0] - t) <= 0.015]
                    want = {f(p) for p in (near[0][1] if near else [])} - set(bu)
                    for q in want:
                        out[b, self.at[q]] += GEN["copy"]
                    if want and bu:           # source is a double, this moment has its first note: same T again
                        out[b, T0 + int((t - self.s) * 100)] += GEN["copy"]
                        continue
                    nxt = [x[0] for x in src if x[0] > t + 0.012]
                    if not nxt:               # source measure is done: next note = the next copied measure's first
                        g2 = self.source(b, mi + 1)
                        nxt = [x[0] for x in g2[0]] if g2 else []
                    if nxt:                   # rhythm: the next source moment's time bins
                        k = int((min(nxt) - self.s) * 100)
                        out[b, T0 + max(0, k - 1):T0 + min(NT, k + 1) + 1] += GEN["copy"]
        return out


def sample_step(z, tp, kinds=None, kind_top_p=0.0, dur=None):
    """one token per row from logits z [B, V]: top-p tp over tokens. kind_top_p > 0 and kinds = (gid, ng) (gid [V]: note-kind
    group id per token, -1 = none, from kind_gid): on a row that picks a note kind (> 5% mass on the groups, not a dur_free step) each kind
    is ONE candidate with its summed mass, top-p kind_top_p over those + the other tokens, then the position inside the
    chosen kind uncut. Token top-p cuts kinds whose mass is spread over 8-33 positions (slides, touches) first."""
    import torch
    p = torch.softmax(z.float(), -1)
    ps, order = p.sort(-1, descending=True)
    ps = ps * (ps.cumsum(-1) - ps < tp)
    tok = order.gather(1, torch.multinomial(ps, 1))
    if kind_top_p <= 0 or kinds is None:
        return tok
    (gid, ng), V = kinds, p.shape[1]
    grouped = gid >= 0
    mass = torch.zeros(p.shape[0], ng, device=p.device).index_add_(1, gid.clamp(min=0), p * grouped)
    is_kind = mass.sum(-1, keepdim=True) > 0.05
    if dur is not None:
        is_kind &= ~dur
    cand = torch.cat([mass, p.masked_fill(grouped, 0)], -1)              # [B, ng + V]: kinds, then ungrouped tokens
    ps, order = cand.sort(-1, descending=True)
    ps = ps * (ps.cumsum(-1) - ps < kind_top_p)
    c = order.gather(1, torch.multinomial(ps, 1))
    keep = torch.where(c < ng, gid[None] == c, torch.arange(V, device=p.device)[None] == c - ng)
    return torch.where(is_kind, torch.multinomial(p * keep, 1), tok)


def kind_gid(groups, V, dev):
    """(gid, ng) for sample_step: [V] group id per token (-1 = none) over the note-kind groups"""
    import torch
    gid = torch.full((V,), -1, dtype=torch.long, device=dev)
    for i, g in enumerate(groups):
        gid[g] = i
    return gid, len(groups)


class Decoder:
    """batched decoding with a KV cache. Rows are left-padded (attention mask + position ids, so a row decodes exactly
    as it would alone); masks keep tokens to the allowed set and T monotonic per row."""
    def __init__(self, m, enc):
        self.m, self.enc = m, enc                         # enc [B, frames, hidden]

    def logits(self, ids, past, am, pos):
        from transformers.modeling_outputs import BaseModelOutput
        out = self.m.transformer(encoder_outputs=BaseModelOutput(last_hidden_state=self.enc), past_key_values=past,
                                 decoder_inputs_embeds=self.m.decoder_embedder(ids), decoder_attention_mask=am,
                                 decoder_position_ids=pos, use_cache=True)
        return out.logits[:, -1].float(), out.past_key_values

    def run(self, prompts, allowed, t_min, t_stop, end_ids, max_new=600, seed=None, shape=None, unc=None):
        """sample each row until an end token or a T at/after t_stop (that one is dropped).
        Returns (output ids per row, summed log-prob of each row's tokens under the untempered masked model).
        unc = the prompts again without audio (self.enc holds their no_audio rows after the audio rows): logits become
        no-audio + GEN cfg x (audio - no-audio), so the music decides more and the chain's own momentum less.
        seed=(out ids, k): their odds x k until one is in the window. Measured on held-out DX: with no touch in the
        window the model starts one at half the real rate and top-p halves it again; after one it is calibrated."""
        import torch
        rows = prompts + (unc or [])
        B, L, dev = len(prompts), max(map(len, rows)), allowed.device
        ids = torch.tensor([[PAD] * (L - len(p)) + p for p in rows], device=dev)
        am = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in rows], device=dev)
        pos = (am.cumsum(1) - 1).clamp(min=0)
        logits, past = self.logits(ids, None, am, pos)
        pos = pos[:, -1:]
        V = len(allowed)
        isT = torch.zeros(V, dtype=torch.bool, device=dev)
        isT[T0:T0 + NT + 1] = True
        tix = torch.arange(V, device=dev) - T0
        last_t = list(t_min)
        prev_tok = [to_out(p[-1]) if p else PAD for p in prompts]
        new, lp, done = [[] for _ in range(B)], [0.0] * B, [False] * B
        on = torch.tensor([seed is not None and not set(map(to_out, p)) & seed[0] for p in prompts], device=dev)
        bias = torch.zeros(V, device=dev)
        if seed is not None:
            bias[list(seed[0])] = math.log(seed[1])
        temp, top_p = GEN["temp"], GEN["top_p"]
        mv = getattr(self.m, "_new", None)
        dw0 = OUT0 + mv.index("D0") if mv is not None and "D0" in mv else DW0
        dw1 = OUT0 + mv.index(f"W{WMAX}") + 1 if mv is not None and f"W{WMAX}" in mv else DW1
        # kinds only: slide ends (E) and WHEN (T) keep token top-p, an uncut E can pick an invalid slide end
        kinds = kind_gid([g for g, _ in shape.groups[:4]], V, dev) if shape and GEN["kind_top_p"] else None
        for _ in range(max_new):
            if unc:
                logits = logits[B:] + GEN["cfg"] * (logits[:B] - logits[B:])
            lt = torch.tensor(last_t, device=dev)
            mask = allowed[None] & ~(isT[None] & (tix[None] < lt[:, None]))   # monotonic, never back into the lookback
            l = logits.masked_fill(~mask, -float("inf"))
            logp = torch.log_softmax(l, -1)
            z = l / temp
            if shape and shape.active:   # a group's total mass as at temp, WHERE inside it at pos_temp + the pattern bias
                sb = torch.from_numpy(shape.bias()).to(dev)
                for idx, gt in shape.groups:
                    zg = l[:, idx]
                    mass = torch.logsumexp(zg / temp, -1, keepdim=True)
                    z[:, idx] = torch.where(torch.isfinite(mass), mass + torch.log_softmax(zg / GEN[gt] + sb[:, idx], -1),
                                            -float("inf"))
            tp = torch.full((B, 1), top_p, device=dev)
            is_head = torch.tensor([SNAP0 <= t < SNAP0 + 17 for t in prev_tok], device=dev)[:, None]
            if shape and GEN["slide"] != 1:
                z[:, shape.groups[2][0]] += is_head * math.log(GEN["slide"])
            dur = None
            if GEN["dur_free"]:     # a step that picks a duration / wait / slide shape: untempered, wider top-p
                style = logp[:, dw0:dw1].exp().sum(-1, keepdim=True)
                if shape:
                    style = style + logp[:, shape.style].exp().sum(-1, keepdim=True)
                dur = style > 0.5
                z, tp = torch.where(dur, l, z), torch.where(dur, GEN["dur_free"], tp)
            nxt = sample_step(z + (on[:, None] & is_head) * bias, tp, kinds, GEN["kind_top_p"], dur)
            chosen_lp = logp.gather(1, nxt)[:, 0].tolist()
            nl = nxt[:, 0].tolist()
            for b, o in enumerate(nl):
                if done[b]:
                    continue
                is_t = T0 <= o <= T0 + NT
                if o in end_ids or (is_t and o - T0 >= t_stop[b]):
                    done[b] = True
                    continue
                new[b].append(o)
                lp[b] += chosen_lp[b]
                prev_tok[b] = o
                if is_t:
                    last_t[b] = o - T0
                if seed is not None and o in seed[0]:
                    on[b] = False
                if shape and shape.active:
                    shape.feed_row(b, o)
            if all(done):
                break
            am = torch.cat([am, torch.ones(len(am), 1, dtype=am.dtype, device=dev)], 1)
            pos = pos + 1
            feed = nxt.where(nxt < OUT0, nxt - OUT0 + IN0)
            logits, past = self.logits(torch.cat([feed, feed]) if unc else feed, past, am, pos)
        return new, lp


def osu_timing(path):
    """uninherited osu! timing points -> [(t s, bpm)], the first one moved back by whole measures towards 0."""
    tps, on = [], False
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if line.startswith("["):
            on = line == "[TimingPoints]"
        elif on and line:
            f = line.split(",")
            if len(f) >= 2 and (len(f) < 7 or f[6].strip() == "1") and float(f[1]) > 0:
                tps.append((float(f[0]) / 1000, 60000 / float(f[1])))
    if not tps:
        raise ValueError(f"no uninherited timing points in {path}")
    t0, bpm = tps[0]
    return [(t0 - (t0 // (240 / bpm)) * 240 / bpm, bpm)] + tps[1:]


# official charts, notes per second of the p90 chart per level (tools/nps.py): blast-beat metal made the model write
# 15 notes/s at lv14 (The Deceit), official lv14 p90 = 7.8. ponytail: fixed table, rerun nps.py if the data changes
NPS_LV = ((12, 5.1), (12.7, 5.3), (13, 5.9), (13.7, 6.7), (14, 7.8), (14.7, 8.3), (15, 8.8))


def quarter_share(notes, beat):
    """share of gaps between distinct note times that are a quarter beat (16ths at 4/4): a chain's burstiness"""
    ts = np.unique(np.round([x[0] for x in notes], 2))
    g = np.diff(ts) / beat
    return float(np.mean(np.abs(g - 0.25) < 0.08)) if len(g) else 0.0


def squeeze(plan, span, cap):
    """plan (notes per window) down to cap total, keeping the busiest window's rate: rate^g, g >= 1 by bisection"""
    r = plan / np.maximum(span, 0.1)
    top = r.max()
    f = lambda g: (top * (r / top) ** g * span).sum()
    lo, hi = 1.0, 30.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > cap else (lo, mid)
    return top * (r / top) ** hi * span


def thin(notes, want, bt, bk, slack=1.2):
    """window over plan: unsnapped notes first, then beat by beat, the 1st beat of each measure first and the last beat
    (into the next downbeat) last: a beat loses its notes finer than 8ths, then its 8ths, before the next beat is touched.
    Never on-beat notes.
    Until <= want x slack. The old rule dropped one snap class across the whole window: every 16th stream became a wall
    of 8ths (The Deceit lv14: 48% 8th gaps vs official 31%, streams 31% -> 11%); this keeps bursts that lead into the
    downbeat. ponytail: measure position only, a loudness / onset ranking of beats is the upgrade if bursts land wrong."""
    if len(notes) <= want * slack:
        return notes
    if not GEN["thin_beats"]:      # old rule: drop whole snap classes across the window, finest first
        for sn in (0, 16, 12, 8, 6, 4, 3, 2):
            if len(notes) <= want * slack:
                break
            notes = [x for x in notes if x[1] != sn]
        return notes
    notes = [x for x in notes if x[1]]
    if len(notes) <= want * slack or len(bt) < 2:
        return notes
    bt = np.asarray(bt, np.float64)
    beat = np.clip(np.searchsorted(bt, [x[0] + 0.005 for x in notes]) - 1, 0, len(bt) - 1)
    starts = np.maximum.accumulate(np.where(np.asarray(bk) > 0, np.arange(len(bt)), 0))
    order = sorted(set(beat.tolist()), key=lambda b: (b - starts[b], b))     # position in measure, then time
    keep = [True] * len(notes)
    for b in order:                 # one beat at a time, fully, so the leftover budget stays one intact burst
        for allowed in ((1, 2), (1,)):
            if sum(keep) <= want * slack:
                return [x for x, k in zip(notes, keep) if k]
            for i in np.flatnonzero(beat == b):
                keep[i] = keep[i] and notes[i][1] in allowed
    return [x for x, k in zip(notes, keep) if k]


def osu_objects(path):
    """osu! hit object start times (s): the .osu's idea of where the song is busy"""
    ts, on = [], False
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if line.startswith("["):
            on = line == "[HitObjects]"
        elif on and line.count(",") >= 4:
            ts.append(float(line.split(",")[2]) / 1000)
    return np.array(sorted(ts))


def generate(m, new, a, lv, diff=5, look=(0.5, 0.4), max_s=None, log=print, tps=None, kind="DX", n=1, k=1, pick=None,
             busy=None):
    """audio -> (beat times, [chain notes]) in two passes like v32: timing, then map. A chain's notes = [(t, snap, [names])].
    tps=[(t, bpm)] (e.g. from an .osu) skips pass 1 and maps on that exact beat grid.
    busy = .osu hit object times: with GEN["plan"] they, not the drafts, say WHERE the chart is busy (user idea 2026-11-12).
    n independent chains decode as one batch; each window is sampled k times per chain and
    pick(chain notes so far, [candidate notes], [log-probs]) -> index keeps one (default: the first)."""
    import torch
    song = len(a) / SR if max_s is None else min(len(a) / SR, max_s)
    c = dict(src="official", diff=int(diff), lv=float(lv), len=len(a) / SR, type=kind if "TYPE_DX" in new else None,
             beat_t=np.zeros(0, np.float32), beat_k=np.zeros(0, np.int8),
             times=np.zeros(0, np.float32), snaps=np.zeros(0, np.int8), toks=np.zeros(0, np.int16), off=np.zeros(1, np.int32))
    V, nix, n0 = OUT0 + len(new), {t: i for i, t in enumerate(new)}, OUT0 + new.index("D0")   # n0: first note token
    allow_t = torch.zeros(V, dtype=torch.bool, device="cuda")
    allow_t[T0:T0 + NT + 1] = True
    allow_t[[BEAT, MEASURE, TPOINT, TEOS]] = True
    allow_m = torch.zeros(V, dtype=torch.bool, device="cuda")
    allow_m[T0:SNAP0 + 17] = True
    allow_m[n0:] = True
    allow_m[[MEOS, EOS]] = True
    ok_touch = {"TOUCH_C"} | {f"TOUCH_{r}{p}" for r in "ABDE" for p in range(1, 9)}
    allow_m[[OUT0 + i for i, t in enumerate(new) if t.startswith("TOUCH_") and t not in ok_touch]] = False   # fan typos (A, C3)
    touch = {OUT0 + i for i, t in enumerate(new) if t.startswith("TOUCH_")}
    if kind == "STD":
        allow_m[list(touch)] = False
    # window starts, lookback and keep range on the 10 ms T grid: a kept range ends exactly where the next one starts
    # (off-grid they left a ~8 ms sliver per window where a note was generated and then dropped) and a chain note
    # lands in the same T bin in every later prompt
    lb_bins, keep_bins = round(look[0] * WIN * 100), round((1 - look[0] - look[1]) * WIN * 100)
    starts = [0.0]
    while starts[-1] + (lb_bins + keep_bins) / 100 < song:
        starts.append(round(starts[-1] + keep_bins / 100, 2))
    encs = {}
    def enc_at(s):
        if s not in encs:
            w = torch.from_numpy(audio_window(a, s))[None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                encs[s] = encode(m, w, torch.tensor([0], device="cuda"))
        return encs[s]
    def keep_range(i, s):
        lb = lb_bins / 100 / WIN if i else 0.0
        last = i == len(starts) - 1
        return s + lb * WIN, (NT + 1 if last else lb_bins + keep_bins), lb
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        # pass 1: beats
        bt, bk = [], []
        for i, s in enumerate(starts if not tps else []):
            cut, t_stop, lb = keep_range(i, s)
            c["beat_t"], c["beat_k"] = np.array(bt, np.float32), np.array(bk, np.int8)
            prompt, _ = window_seq(c, s, lb, stop="timing", vocab=new)
            (out,), _ = Decoder(m, enc_at(s)).run([prompt], allow_t, [rel(cut, s)], [t_stop], {TEOS, EOS, MEOS})
            t = None
            for o in out:
                if T0 <= o <= T0 + NT:
                    t = s + (o - T0) * 0.01
                elif o in (BEAT, MEASURE, TPOINT) and t is not None and t >= cut - 1e-6 and (not bt or t > bt[-1] + 0.05):
                    bt.append(t); bk.append((BEAT, MEASURE, TPOINT).index(o))
        if not tps and GEN["grid_fit"]:
            tps = fit_grid(bt, bk)
            log(f"grid fit: {[(round(t, 3), b) for t, b in tps or []]}")
        if tps:
            bt, bk = (x.tolist() for x in beat_grid(tps, song))
        c["beat_t"], c["beat_k"] = np.array(bt, np.float32), np.array(bk, np.int8)
        log(f"timing: {len(bt)} beats, median {60 / np.median(np.diff(bt)) if len(bt) > 2 else 0:.1f} BPM")
        # pass 2: notes, beats of the whole window given
        def map_pass(n, k, plan=None):
            """n chains x k candidates per window; plan[i] = notes wanted in window i's kept range: the candidate closest
            to it is kept (no plan: pick(), else the first). Returns chains, kept notes per window [windows, n]."""
            chains, counts = [[] for _ in range(n)], []
            shape = Shape(new, bt, a, bk, k, busy)
            for i, s in enumerate(starts):
                cut, t_stop, lb = keep_range(i, s)
                prompts, unc = [], []
                for ch in chains:
                    c["times"] = np.array([x[0] for x in ch], np.float64)
                    c["snaps"] = np.array([x[1] for x in ch], np.int8)
                    c["toks"] = np.array([nix[x] for nt in ch for x in nt[2]], np.int16)
                    c["off"] = np.cumsum([0] + [len(x[2]) for x in ch]).astype(np.int32)
                    prompts += [window_seq(c, s, lb, stop="map", vocab=new)[0]] * k
                    unc += [window_seq(c, s, lb, audio=False, stop="map", vocab=new)[0]] * k if GEN["cfg"] != 1 else []
                B = len(prompts)
                enc = enc_at(s).expand(B, -1, -1)
                if unc:     # audio guidance: the same rows again in the model's NO_AUDIO mode
                    enc = torch.cat([enc, m.no_audio.to(enc.dtype).expand(B, enc.shape[1], -1)])
                if shape and shape.active:
                    shape.s = s
                    shape.start([m_ for m_ in (shape.moments(place(bt, ch)) for ch in chains) for _ in range(k)])
                outs, lps = Decoder(m, enc).run(prompts, allow_m, [rel(cut, s)] * B, [t_stop] * B, {MEOS, EOS},
                                                seed=(touch, GEN["touch_seed"]) if kind != "STD" else None, shape=shape, unc=unc)
                cands = []
                for out in outs:
                    got, cur = [], None
                    for o in out:
                        if T0 <= o <= T0 + NT:
                            cur = [s + (o - T0) * 0.01, 0, []]
                            if cur[0] >= cut - 1e-6:
                                got.append(cur)
                        elif SNAP0 <= o < SNAP0 + 17 and cur is not None:
                            cur[1] = o - SNAP0
                        elif o >= n0 and cur is not None:
                            cur[2].append(new[o - OUT0])
                    cands.append([x for x in got if x[2]])   # a T with no note after it is noise
                counts.append([])
                for j, ch in enumerate(chains):
                    cs, ls = cands[j * k:(j + 1) * k], lps[j * k:(j + 1) * k]
                    if plan is not None:
                        best = min(range(k), key=lambda q: (cand_score(cs[q], plan[i], ch, bt, kind), -ls[q]))
                    else:
                        best = pick(ch, cs, ls) if pick and k > 1 else 0
                    got = thin(cs[best], plan[i], bt, bk) if plan is not None else cs[best]
                    ch += got
                    counts[-1].append(len(got))
                if i % 10 == 0:
                    log(f"map window {i + 1}/{len(starts)} at {s:.1f}s: {len(chains[0])} notes")
            return chains, np.array(counts, float)
        plan = None
        if GEN["plan"]:
            # where a chain gets busy or calm is mostly its own luck: one sample's section density matches the real
            # chart's at 0.51, the mean of 4 samples at 0.66. So draft chains first, their mean says WHERE the song is
            # busy, their pooled rates say HOW busy a window gets (same spread as any single chain)
            drafts, d = map_pass(int(GEN["plan"]), 1)
            span = np.array([min(song, s + keep_range(i, s)[1] / 100) - keep_range(i, s)[0] for i, s in enumerate(starts)])
            rate = d / np.maximum(span, 0.1)[:, None]
            where = rate.mean(1)
            if busy is not None and len(busy):
                lo = np.array([keep_range(i, s)[0] for i, s in enumerate(starts)])
                osu = (np.searchsorted(busy, lo + span) - np.searchsorted(busy, lo)) / np.maximum(span, 0.1)
                where = osu + 1e-3 * where             # drafts only break ties (breaks, equal osu density)
                log(f"plan WHERE from {len(busy)} .osu objects, HOW BUSY from the drafts")
            rank = np.argsort(np.argsort(where)) / max(1, len(where) - 1)
            plan = np.quantile(rate.ravel(), rank) * span
            cap = np.interp(lv, *zip(*NPS_LV)) * span.sum()
            if GEN["nps_cap"] and plan.sum() > cap:
                # NOT a uniform scale: that thinned The Deceit's spikes to 8ths ("mapped like 125 bpm"). The busiest
                # window keeps its draft rate (16th bursts stay), calmer ones pay: rate' = top x (rate / top) ^ g
                plan = squeeze(plan, span, cap)
                log(f"plan over the lv{lv:g} budget {cap:.0f} (official p90 notes/s): calm windows thinned, "
                    f"busiest kept at {plan.max() / span[plan.argmax()]:.1f} notes/s")
            k = max(k, int(GEN["plan_k"]))
            log(f"plan from {d.shape[1]} drafts: {plan.sum():.0f} notes (drafts {d.sum(0).mean():.0f})")
        nc = max(n, int(GEN["chains"])) if plan is not None else n
        chains, _ = map_pass(nc, k, plan)
        if nc > n:   # a chain's 8ths-vs-16ths mode is luck of its start: keep the one nearest the drafts' typical mode
            beat = float(np.median(np.diff(bt)))
            want = float(np.median([quarter_share(ch, beat) for ch in drafts]))
            got = [quarter_share(ch, beat) for ch in chains]
            order = sorted(range(nc), key=lambda j: abs(got[j] - want))
            log(f"chains 1/4-beat gap share {[round(x * 100) for x in got]}%, drafts' median {want * 100:.0f}%: kept {order[:n]}")
            chains = [chains[j] for j in order[:n]]
    return np.array(bt, np.float64), [[x for x in ch if x[0] < song] for ch in chains]


def place(bt, notes):
    """note time from its SNAP and the generated beats; unsnapped notes go to the 10 ms bin centre."""
    out = []
    for t, sn, ts in notes:
        t += 0.005
        k = np.searchsorted(bt, t) - 1
        if sn and 0 <= k < len(bt) - 1:
            b0, b1 = bt[k], bt[k + 1]
            f = round((t - b0) / (b1 - b0) * sn) / sn
            t = b0 + f * (b1 - b0)
        out.append((t, ts))
    return out


def item_notes(bt, items):
    """generated items [t, snap, tokens] -> simai notes as the chart gets them: snapped (place), malformed slides
    dropped, hold / slide durations and waits defaulted and quantized to 1/16 beat. Shared by to_chart + cand_score."""
    beat = float(np.median(np.diff(bt))) if len(bt) > 2 else 0.5
    q = lambda x: max(beat / 16, round(x / (beat / 16)) * beat / 16)
    res = []
    for t, ts in place(bt, items):
        try:
            ns = simai.tokens_to_notes(["T0"] + ts)
        except Exception:
            continue
        if not ns or not all(simai.valid_note(n) for n in ns):
            continue
        for n in ns:
            n.t = t
            if n.kind in ("hold", "thold"):
                n.dur = q(n.dur) if n.dur > 0 else beat / 4
            for sl in n.slides:
                sl.wait, sl.dur = (q(sl.wait) if sl.wait else beat), q(sl.dur)
        res += ns
    return res


def to_chart(bt, notes, bpm=None):
    """generated notes -> simai notes (well-formed, playable) + header BPM."""
    beat = float(np.median(np.diff(bt))) if len(bt) > 2 else 0.5
    bpm = float(bpm) if bpm else round(60 / beat, 2)
    return two_hands(item_notes(bt, notes)), bpm


def palms(zones):
    """minimum hands a moment's touches need: each palm covers a <= 67.5 deg ring arc (~1.5 zones), C joins anything."""
    ang = sorted({((int(z[1]) - (0.5 if z[0] in "AB" else 1)) * 45) % 360
                  for z in zones if z != "C" and len(z) >= 2 and z[1].isdigit()})
    if len(ang) < 2:
        return int(bool(zones))
    n, best = len(ang), len(ang)
    for s in range(n):
        cnt, i = 0, 0
        while i < n:
            a0 = ang[(s + i) % n]
            cnt += 1
            i += 1
            while i < n and (ang[(s + i) % n] - a0) % 360 <= 67.5:
                i += 1
        best = min(best, cnt)
    return best


def two_hands(notes, e=0.003):
    """playability, in time order: a note is dropped when its moment would need 3+ hands (new buttons + touch palms +
    holds still held + slides still sliding) or it lands on a button / zone still held (incl. on the hold's release).
    Official Masters: 3+ hands at 0.09% of moments, same-button note on its release 0 (tools/hands.py)"""
    kept, spans = [], []                      # spans: (start, end, pos or None for a slide's hand)
    for n in sorted(notes, key=lambda n: (n.t, n.kind in ("touch", "thold"))):
        here = [m for m in kept if abs(m.t - n.t) < e]
        if any(m.pos == n.pos for m in here) or any(p == n.pos and a < n.t - e and n.t <= b + e for a, b, p in spans):
            continue
        new = here + [n]
        touch = lambda m: m.kind in ("touch", "thold")
        busy = sum(a < n.t - e and n.t < b - e for a, b, _ in spans)
        if busy + sum(not touch(m) for m in new) + palms([m.pos for m in new if touch(m)]) > 2:
            continue
        kept.append(n)
        if n.kind in ("hold", "thold"):
            spans.append((n.t, n.t + n.dur, n.pos))
        spans += [(n.t + sl.wait, n.t + sl.wait + sl.dur, None) for sl in n.slides]
    return kept


REAL_MIX = {"DX": (0.703, 0.081, 0.128, 0.088), "STD": (0.777, 0.070, 0.153, 0.0)}   # official Masters tap / hold /
REAL_ASYM = 0.65                          # slide / touch share; share of official doubles off the axes (MAIMAI.md)


def cand_score(items, want, prev=(), bt=(), kind="DX"):
    """cost of a plan candidate (lower = better), every term in "notes off the plan" / want units:
    density |n - want| (the old pick when the weights are 0) + rerank_sym x off-axis share of 2-button doubles
    (none = official rate, so windows without doubles are not preferred) + rerank_mix x L1 of the chain's last 30 s
    + candidate note mix vs official + rerank_hands x notes two_hands would drop. Notes as to_chart writes them."""
    ws, wm, wh = GEN["rerank_sym"], GEN["rerank_mix"], GEN["rerank_hands"]
    n = max(want, 1.0)
    cost = abs(len(items) - want) / n
    if not (ws or wm or wh):
        return cost
    ns = item_notes(bt, items)
    t0 = min((x.t for x in ns), default=prev[-1][0] if prev else 0.0)
    tail = item_notes(bt, [x for x in prev if x[0] >= t0 - 30]) if (wm or wh) else []   # ponytail: 30 s of context
    if ws:
        g = {}
        for x in ns:
            if x.kind in ("tap", "hold", "slide"):
                g.setdefault(round(x.t, 3), set()).add(int(x.pos))
        d = [sum(p) for p in g.values() if len(p) == 2]
        cost += ws * (sum(s not in (5, 9, 13) for s in d) / len(d) if d else REAL_ASYM)
    kinds = [x.kind.replace("thold", "touch") for x in tail + ns]
    if wm and kinds:
        cost += wm * sum(abs(kinds.count(k) / len(kinds) - r) for k, r in zip(("tap", "hold", "slide", "touch"),
                                                                                  REAL_MIX.get(kind, REAL_MIX["DX"])))
    if wh and ns:   # holds / slides reach back at most DMAX + WMAX bins = 10 s
        mine = {id(x) for x in ns}
        kept = two_hands([x for x in tail if x.t >= t0 - 10] + ns)
        cost += wh * (len(ns) - sum(id(x) in mine for x in kept)) / n
    return cost


def level_text(v):
    """maimai notation: 14, 14+ (x.6 and up per zk.json), else one decimal (14.3)"""
    v = round(float(v), 1)
    i, f = int(v), round(v - int(v), 1)
    return f"{i}" if f == 0 else f"{i}+" if i >= 7 and f >= 0.6 else f"{v:.1f}"


def ring_pair(a, b):
    """buttons the ring-pair prior favours after button moments whose lowest buttons were a, b"""
    return {p + 1 for p in range(8) if RING_P[a - 1][b - 1] >> p & 1}


def _btn(p):
    return int(p[-1]) if p[-1].isdigit() else 8


def chord_order(notes):
    """notes in text order, each chord's members in a fixed order (notes_to_simai keeps input order)"""
    groups = {}
    for n in notes:
        groups.setdefault(simai._q(n.t), []).append(n)
    out = []
    for k in sorted(groups):
        g = sorted(groups[k], key=lambda n: n.pos)
        flip = len(g) > 1 and RING_P[_btn(g[0].pos) - 1][_btn(g[1].pos) - 1] >> 8 & 1
        out += g[::-1] if flip else g
    return out


def write_chart(notes, bpm, title, diff, level, out):
    body = simai.notes_to_simai(chord_order(notes), bpm)
    level = level_text(level_value(str(level)) or level)   # "14+" / 14.0 / "14.25" -> "14+" / "14" / "14.2"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"&title={title}\n&artist=maigen\n&wholebpm={bpm:g}\n&first=0\n&des=maigen (AI generated, not for public upload)\n&lv_{diff}={level}\n&inote_{diff}={body}\n")


def mix(notes):
    k = {x: 0 for x in ("tap", "hold", "slide", "touch", "thold")}
    for n in notes:
        k[n.kind] += 1
    return k


def pick_osu(folder):
    """pick the densest .osu in folder (preferring osu!std Mode: 0 if present), matching maigen-web."""
    osus = sorted(Path(folder).glob("*.osu"))
    if not osus:
        return None
    texts = {p: p.read_text(encoding="utf-8-sig", errors="replace") for p in osus}
    std = [p for p in osus if re.search(r"^Mode\s*:\s*0\s*$", texts[p], re.M) or not re.search(r"^Mode\s*:", texts[p], re.M)]
    return max(std or osus, key=lambda p: texts[p].split("[HitObjects]")[-1].count("\n"))


def gen(ckpt, audio_path, level, diff=5, bpm=None, out=None, kind="DX"):
    import torch
    new = json.loads((Path(ckpt) / "new.json").read_text())
    m = load_model(new, ckpt).cuda().eval()
    a = load_song(audio_path)
    t0 = time.time()
    osu_file = pick_osu(Path(audio_path).parent)   # osu! mapset next to the audio: use its densest diff timing
    tps = osu_timing(osu_file) if osu_file else None
    moved = None
    if tps:
        bpm = tps[0][1]
        print(f"timing from {osu_file.name}: {len(tps)} timing points, first {tps[0][0] * 1000:.1f} ms, {bpm:g} BPM")
        if GEN["align"]:
            # the MODEL hears the grid where official charts sit (else its 1/4+ notes land a tick late, tools/tickcheck),
            # the CHART goes back onto the .osu timing: user ear test 2026-11-12, the moved grid sounded "way more off"
            tps, moved = align_tps(a, tps)
            print(f"model hears the grid moved {moved:+.1f} ms ({ATTACK_LAG:+.1f} ms official alignment), "
                  f"chart written on the .osu timing" if moved is not None else "grid NOT moved: no clear attack peak")
    busy = osu_objects(osu_file) + (moved / 1000 if GEN["align"] and moved else 0) if osu_file and GEN["osu_plan"] else None
    bt, (raw,) = generate(m, new, a, level_value(str(level)) or float(level), int(diff), tps=tps, kind=kind, busy=busy)
    notes, bpm = to_chart(bt, raw, bpm)
    for n in notes if tps and GEN["align"] and moved else ():
        n.t -= moved / 1000
    # the model times a note by ear (tools/shift_probe.py: audio 10 ms off the chart -> T top-1 71% -> 13%), so where its
    # raw T bins sit against their grid positions says how far the grid still is from the alignment it learned
    res = [t + 0.005 - p for (t, sn, _), (p, _) in zip(raw, place(bt, raw)) if sn in (1, 2, 4)]
    if len(res) > 20:
        print(f"grid residual {np.median(res) * 1000:+.1f} ms (notes heard after (+) / before (-) their grid position; "
              f"beyond +-5 ms the grid is misaligned: shift it by this and generate again)")
    out = out or HERE / "out/gen/maidata.txt"
    write_chart(notes, bpm, f"{Path(audio_path).stem} (maigen)", int(diff), level, out)
    print(f"wrote {out} in {time.time() - t0:.0f}s: {len(raw)} generated, {len(notes)} kept {mix(notes)}, BPM {bpm:g}, "
          f"onset hit {onset_hit([n.t for n in notes], onsets(a)):.0%}")


# ── eval ────────────────────────────────────────────────────────────────

def f1(gen_t, real_t, tol=0.05):
    g, r = np.unique(np.round(gen_t, 2)), np.unique(np.round(real_t, 2))
    if not len(g) or not len(r):
        return 0.0, 0.0, 0.0
    near = lambda a, b: np.mean([np.min(np.abs(b - x)) <= tol for x in a])
    p, rc = near(g, r), near(r, g)
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0)


def evaluate(ckpt, n=6, max_s=60.0):
    """held-out official songs. ckpt='init' = fresh rows on the pretrained model (pipeline check)."""
    import torch
    data = pickle.load(open(CACHE, "rb"))
    new = data["new"]
    m = load_model(new, None if ckpt == "init" else ckpt).cuda().eval()
    te = [c for c in data["charts"] if c["song"] in data["held"] and c["audio"]]
    # 1) does the decoder use the audio? teacher-forced loss on held-out windows: real / other song / silence
    import torch.nn.functional as F
    sp = Sampler(te, 0.0, 1, 0.0, seed=0)
    res = {"real": [], "wrong": [], "silent": []}
    tres = {"real": [], "wrong": [], "silent": []}
    with torch.no_grad():
        for _ in range(12):
            w, ids, lab, widx = to_dev(to_tensors(sp.units(8), augment=False))
            for k, ww in (("real", w), ("wrong", w.roll(1, 0)), ("silent", torch.zeros_like(w))):
                loss, logits, y = loss_fn(m, ww, ids, lab, widx)
                isT = (y >= T0) & (y <= T0 + NT)
                res[k].append(loss.item())
                tres[k].append(F.cross_entropy(logits.float()[isT], y[isT]).item())
    print("held-out loss all / T-tokens: " + "  ".join(f"{k} {np.mean(res[k]):.3f}/{np.mean(tres[k]):.3f}" for k in res))
    # 2) generate the first max_s seconds of n held-out Master charts
    masters = sorted([c for c in te if c["diff"] == 5], key=lambda c: c["song"])[:int(n)]
    rows = []
    for c in masters:
        a = load_song(c["audio"])
        on = onsets(a)
        t0 = time.time()
        bt, (raw,) = generate(m, new, a, c["lv"] or 13.0, 5, max_s=max_s, log=lambda *_: None, kind=c["type"])
        notes, bpm = to_chart(bt, raw)
        real_t = c["times"][c["times"] < max_s]
        gen_t = np.array([x.t for x in notes])
        rb = c["beat_t"][(c["beat_t"] > 1) & (c["beat_t"] < max_s - 1)]
        beat_hit = np.mean([np.min(np.abs(bt - x)) <= 0.035 for x in rb]) if len(bt) and len(rb) else 0.0
        p, r, f = f1(gen_t, real_t)
        rows.append((onset_hit(gen_t, on), onset_hit(real_t, on), beat_hit, f, len(gen_t) / len(real_t) if len(real_t) else 0))
        real_mix = {}
        for k in range(len(c["times"])):
            if c["times"][k] < max_s:
                kind = new[c["toks"][c["off"][k]]].split("_")[0].lower()
                real_mix[kind] = real_mix.get(kind, 0) + 1
        print(f"song {c['song']} {c['type']} lv {c['lv']}: onset hit gen {rows[-1][0]:.0%} real {rows[-1][1]:.0%}, beats found "
              f"{beat_hit:.0%}, P/R/F1 {p:.2f}/{r:.2f}/{f:.2f}, notes gen/real {len(gen_t)}/{len(real_t)}, "
              f"mix {mix(notes)} real {real_mix}, BPM {bpm:g}, {time.time() - t0:.0f}s", flush=True)
        out = HERE / "out/eval" / (Path(ckpt).name if ckpt != "init" else "init") / c["song"] / "maidata.txt"
        write_chart(notes, bpm, f"{c['song']} (maigen eval)", 5, c["lv"], out)
    r = np.array(rows)
    print(f"MEDIAN onset hit gen {np.median(r[:, 0]):.0%} (real {np.median(r[:, 1]):.0%}), beats found "
          f"{np.median(r[:, 2]):.0%}, F1 {np.median(r[:, 3]):.2f}, density gen/real {np.median(r[:, 4]):.2f}")


def onsetcal(n=40):
    """the metric on real Master charts vs the same charts with shuffled times (chance level)."""
    data = pickle.load(open(CACHE, "rb"))
    cs = [c for c in data["charts"] if c["src"] == "official" and c["diff"] == 5 and c["audio"]]
    rng = random.Random(1)
    real, rnd = [], []
    for c in rng.sample(cs, min(int(n), len(cs))):
        on = onsets(load_song(c["audio"]))
        real.append(onset_hit(c["times"], on))
        rnd.append(onset_hit(np.sort(np.random.default_rng(0).uniform(c["times"][0], c["times"][-1], len(c["times"]))), on))
    print(f"real Master onset hit median {np.median(real):.0%} (p10 {np.percentile(real, 10):.0%}), random {np.median(rnd):.0%}")


# ── self-check ──────────────────────────────────────────────────────────

def selftest():
    tps = []
    notes = simai.parse_chart("(120){4}1,2/3,4h[4:1],5-1[8:1],{8}B4,C,1,8,{1},{1},{1},{1},{1},{1},{1},{1},2,(240){4}3,E", 0.5, tps)
    assert tps[0] == (0.5, 120.0) and len(tps) == 2 and tps[1] == (notes[-1].t, 240.0), tps
    assert snap_div(0.5 + 0.25, tps) == 2 and snap_div(0.5 + 1 / 3, tps) == 3 and snap_div(0.507, tps) == 0
    new = COND + [f"D{i}" for i in range(DMAX + 1)] + [f"W{i}" for i in range(WMAX + 1)] \
        + sorted({t for n in notes for t in note_tokens(n) if not re.fullmatch(r"[TDW]\d+", t)})
    per = [note_tokens(n) for n in notes]
    bt, bk = beat_grid(tps, 30.0)
    assert list(bk[:6]) == [2, 0, 0, 0, 1, 0] and abs(bt[1] - 1.0) < 1e-6
    c = dict(src="fan", diff=5, lv=13.7, type="DX", len=10.0, times=np.array([n.t for n in notes], np.float32),
             snaps=np.array([snap_div(n.t, tps) for n in notes], np.int8),
             toks=np.array([new.index(x) for ts in per for x in ts], np.int16),
             off=np.cumsum([0] + [len(ts) for ts in per]).astype(np.int32), beat_t=bt, beat_k=bk)
    ids, tgt = window_seq(c, 0.3, 0.2, audio=False)
    assert ids[-2:] == [MEOS, EOS] and IN0 + COND.index("NO_AUDIO") in ids and IN0 + COND.index("TYPE_DX") in ids
    i = ids.index(MSOS)
    assert ids[i + 1] == T0 + rel(notes[0].t, 0.3) and ids[i + 2] == SNAP0 + 1   # first note on the beat
    got = [t for t, _ in place(bt.astype(np.float64), [(c["times"][k] - 0.004, int(c["snaps"][k]), []) for k in range(len(notes))])]
    assert np.allclose(got[:len(notes)], c["times"], atol=1e-4), (got, c["times"])   # snap restores exact times
    a = np.zeros(SR * 4, np.float32)
    for t in (0.5, 1.25, 2.0, 3.1):
        a[int(t * SR):int(t * SR) + 400] = np.random.default_rng(0).standard_normal(400)
    on = onsets(a)
    assert onset_hit([0.5, 1.25, 2.0, 3.1], on) == 1.0 and onset_hit([0.8, 2.6], on) == 0.0, on
    assert lv_token(level_value("13+")) == "LV_13+" and lv_token(14.5) == "LV_14" and lv_token(14.6) == "LV_14+"
    assert lv_token(14.9) == "LV_14+" and lv_token(15.0) == "LV_15" and lv_token(None) == "LV_unk"
    assert lv_token(14.7, vocab=["LV_14.5"]) == "LV_14.5"     # legacy checkpoint compat
    assert level_value("0") is None and level_value("155555") is None and level_value("14+") == 14.7
    assert norm_title("脳漿炸裂ガール (TV Size)") == norm_title("脳漿炸裂ガール")
    assert abs(quarter_share([(0, 0, 0), (0.06, 0, 0), (0.12, 0, 0), (0.36, 0, 0)], 0.24) - 2 / 3) < 1e-9
    assert [level_text(x) for x in (14, 14.0, 14.6, 14.7, 14.9, 14.3, "13")] == ["14", "14", "14+", "14+", "14+", "14.3", "13"]
    click = np.zeros(SR * 12, np.float32)
    for t in np.arange(0.5, 11.5, 0.25):
        click[int(t * SR):int(t * SR) + 200] = np.random.default_rng(1).standard_normal(200)
    l0, l1 = attack_lag(click, np.arange(0.5, 11.5, 0.25)), attack_lag(click, np.arange(0.5, 11.5, 0.25) - 0.02)
    assert abs((l1 - l0) - 20) < 1.5, (l0, l1)                 # ticks 20 ms early -> the peak moves 20 ms later
    g_t, g_k = beat_grid([(0.31, 150.0), (40.31, 200.0)], 80.0)
    rng = np.random.default_rng(1)
    jit = g_t + rng.normal(0, 0.004, len(g_t))
    keep = np.ones(len(g_t), bool); keep[[10, 50, 200]] = False      # missing beats
    fit = fit_grid(jit[keep], g_k[keep])
    assert len(fit) == 2 and fit[0][1] == 150.0 and fit[1][1] == 200.0, fit
    f_t, _ = beat_grid(fit, 80.0)
    assert np.abs(f_t[f_t > 1][:20] - g_t[g_t > 1][:20]).max() < 0.005, (fit, f_t[:5], g_t[:5])
    assert to_in(to_out(IN0 + 5)) == IN0 + 5 and to_out(T0 + 3) == T0 + 3
    assert new[DW0 - OUT0] == "D0" and new[DW1 - 1 - OUT0] == f"W{WMAX}" and not re.fullmatch(r"[DW]\d+", new[DW1 - OUT0])
    assert partners(2) == {7, 3} and partners(6) == {3, 7} and partners(1) == {8, 4}   # MAIMAI.md: A2,3 / A6,7 / A8,1
    assert continues([1, 5, 1]) == {5} and continues([2, 3, 4, 2, 3]) == {4} and continues([6, 7, 8]) == {1}
    assert continues([3, 3]) == {3} and continues([1, 5]) == set()
    # D4 + Sampler flag checks (CPU-only)
    for g in range(8):
        for p in range(1, 9):
            assert D4[g](p) == simai.d4_btn(p, g), (g, p)
    full_new = COND + [f"D{i}" for i in range(DMAX + 1)] + [f"W{i}" for i in range(WMAX + 1)] + sorted({
        *(f"{k}_{p}" for k in ("TAP", "HOLD", "SLIDE") for p in range(1, 9)),
        *(f"TOUCH_{r}{p}" for r in "ABDE" for p in range(1, 9)), "TOUCH_C",
        *(f"E{p}" for p in range(1, 9)), *(f"M{p}" for p in range(1, 9)),
        *(f"S{sh}" for sh in simai.SHAPES), "SLIDE", "BRK", "EX", "FW", "SBRK", "F!", "F$", "F?", "F@"
    })
    d4v = simai.D4Vocab(full_new)
    n_d4 = sorted(simai.parse_chart("(120){4}1/8,2h[4:1],3>5[4:1]*-7[4:1],1V35>7[4:1]*V75<3[4:1],B4/B2h[4:1]/D2/C,E1h[4:1],E", 0.5),
                  key=lambda n: (n.t, n.kind, n.pos))
    mk_c = lambda ns, src="official", audio=None: dict(
        src=src, song="s1", diff=5, lv=13.5, type="DX", audio=audio, len=10.0,
        times=np.array([n.t for n in ns], np.float32), snaps=np.array([snap_div(n.t, [(0.5, 120.0)]) for n in ns], np.int8),
        toks=np.array([full_new.index(x) for n in ns for x in note_tokens(n)], np.int16),
        off=np.cumsum([0] + [len(note_tokens(n)) for n in ns]).astype(np.int32), beat_t=bt, beat_k=bk)
    c0 = mk_c(n_d4)
    for g in range(8):
        ng = sorted(simai.d4_notes(n_d4, g), key=lambda n: (n.t, n.kind, n.pos))
        assert window_seq(c0, 0.3, 0.2, audio=True, d4=g, d4v=d4v) == window_seq(mk_c(ng), 0.3, 0.2, audio=True), g
        assert window_seq(c0, 0.3, 0.1, audio=True, stop="map", d4=g, d4v=d4v) == window_seq(mk_c(ng), 0.3, 0.1, audio=True, stop="map"), g
    # audio_drop + NO_AUDIO + widx == -1 check via to_tensors (CPU)
    na_id = IN0 + COND.index("NO_AUDIO")
    u_keep = (np.zeros(NSAMP, np.float32), [window_seq(c0, 0.3, 0.0, audio=True), window_seq(c0, 0.3, 0.0, audio=False)])
    u_drop = (None, [window_seq(c0, 0.3, 0.0, audio=False)])
    w, ids_t, _, widx_t = to_tensors([u_keep, u_drop], augment=False)
    assert w.shape == (1, NSAMP) and widx_t.tolist() == [0, -1, -1], (w.shape, widx_t.tolist())
    assert na_id not in ids_t[0].tolist() and na_id in ids_t[1].tolist() and na_id in ids_t[2].tolist()
    # thin: a 4/4 measure of 16ths (16 notes) cut to 7: beats 1-3 become quarters, beat 4 keeps its 16th burst
    bt_ = np.arange(9) * 0.5
    bk_ = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1])
    m16 = [[b * 0.5 + j * 0.125, (1, 4, 2, 4)[j], ["TAP_1"]] for b in range(4) for j in range(4)]
    GEN["thin_beats"] = 1.0
    kept = thin(m16, 7, bt_, bk_, slack=1.0)
    assert [x[0] for x in kept] == [0.0, 0.5, 1.0, 1.5, 1.625, 1.75, 1.875], kept
    assert thin(m16, 16, bt_, bk_) == m16 and thin(m16 + [[0.06, 0, ["TAP_2"]]], 17, bt_, bk_)[-1][1] == 0
    GEN["thin_beats"] = 0.0
    assert [x[1] for x in thin(m16, 9, bt_, bk_, slack=1.0)] == [1, 2] * 4     # old rule: every beat -> 8ths
    # palms circular interval cover
    assert palms([]) == 0 and palms(["C"]) == 1 and palms(["C", "B1"]) == 1 and palms(["B1", "B2"]) == 1
    assert palms(["B8", "B1"]) == 1 and palms(["B1", "E1", "B2"]) == 1 and palms(["B1", "B3"]) == 2
    assert palms(["B1", "B2", "B3"]) == 2 and palms(["B1", "B2", "B3", "B4"]) == 2
    assert palms(["B1", "B2", "B3", "B4", "B5"]) == 3 and palms([f"B{i}" for i in range(1, 9)]) == 4
    # item_notes slide grammar + geometry validation
    assert item_notes(bt_, [[1.0, 1, ["SLIDE_1", "SLIDE", "SV", "E5", "W50", "D50"]]]) == []
    assert item_notes(bt_, [[1.0, 1, ["SLIDE_3", "SLIDE", "S-", "M7", "E5", "W50", "D50"]]]) == []
    assert item_notes(bt_, [[1.0, 1, ["SLIDE_7", "SLIDE", "S-", "E8", "W50", "D50"]]]) == []
    assert item_notes(bt_, [[1.0, 1, ["SLIDE_4", "SLIDE", "Sw", "E7", "W50", "D50"]]]) == []
    assert item_notes(bt_, [[1.0, 1, ["SLIDE_3"]]]) == []
    assert len(item_notes(bt_, [[1.0, 1, ["SLIDE_1", "SLIDE", "SV", "M3", "E5", "W50", "D50"]]])) == 1
    # moment-grouped beat-clean T-jitter: beat grid untouched, simultaneous double keeps identical T
    import torch
    sq_dbl = window_seq(c0, 0.3, 0.0, audio=False)
    ms_idx = sq_dbl[0].index(MSOS)
    ts_idx, te_idx = sq_dbl[0].index(TSOS), sq_dbl[0].index(TEOS)
    orig_beats = sq_dbl[0][ts_idx:te_idx + 1]
    saw_jit = False
    for seed_i in range(20):
        torch.manual_seed(seed_i)
        _, ids_j, _, _ = to_tensors([(None, [sq_dbl])], augment=True)
        row = ids_j[0].tolist()
        assert row[ts_idx:te_idx + 1] == orig_beats, "beat grid was jittered!"
        # first two notes in n_d4 are a simultaneous double (1/8 at t=0.5)
        t_pos = [j for j in range(ms_idx + 1, len(row)) if T0 <= row[j] <= T0 + NT]
        assert row[t_pos[0]] == row[t_pos[1]], f"double split by jitter: {row[t_pos[0]]} vs {row[t_pos[1]]}"
        if row[t_pos[0]] != sq_dbl[0][t_pos[0]]:
            saw_jit = True
    assert saw_jit, "T-jitter never triggered"
    print("selftest ok")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"build": build, "train": lambda m, *a: train(float(m), *a), "gen": gen, "selftest": selftest,
     "eval": evaluate, "onsetcal": onsetcal}[cmd](*args)
