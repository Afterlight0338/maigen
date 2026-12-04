"""scorecard per MAIMAI.md (the user's rules): real held-out official Masters vs the generator.

python tools/score.py LABEL [key=value ...]   generate N samples per song with mai.GEN[key]=value, save + print vs real
python tools/score.py paired BASE LABEL...   per-song paired diffs (* = beyond 2 se)
python tools/score.py show LABEL [LABEL ...]  print saved results side by side
Generation uses the real chart's timing (like an .osu next to the audio), full songs. Results: out/score/LABEL.json,
charts out/score/LABEL/<song>_<k>.txt. Env SONGS (default 12), SAMPLES (default 4), RUN (default best model).
"""
import os, sys, json, pickle, time, numpy as np
sys.path.insert(0, "/home/afterlight/maigen")
import mai, simai
from pathlib import Path

RUN = os.environ.get("RUN", "/mnt/linux-nvme0/maigen-data/runs/20261111-2033")
NSONG, NSAMP = int(os.environ.get("SONGS", 12)), int(os.environ.get("SAMPLES", 4))
OUT = mai.HERE / "out/score"
BUTTON = ("tap", "hold", "slide")
AX = lambda p, q: p + q in (5, 9, 13)        # symmetric about the vertical (9) or horizontal (5, 13) screen axis
D4 = mai.D4


def runs(flags):
    """(start, length) of maximal True runs."""
    out, n = [], 0
    for i, f in enumerate(list(flags) + [False]):
        if f:
            n += 1
        elif n:
            out.append((i - n, n)); n = 0
    return out


def selftest():
    assert runs([0, 1, 1, 0, 1]) == [(1, 2), (4, 1)]
    assert sorted({D4[k](1) for k in range(8)}) == list(range(1, 9)) and D4[7](1) == 8 and D4[5](1) == 4   # axis mirrors
    tps = [(0.0, 120.0)]
    mk = lambda seq, kind="tap": [simai.Note(i * 0.25, kind, str(p)) for i, p in enumerate(seq)]
    a = np.zeros(mai.SR * 20, np.float32)
    r = card(mk([1, 5, 1, 5, 1, 5, 2, 2, 2, 2, 3, 4, 5, 6, 7, 8, 1, 2, 5, 6, 7, 8, 7, 6, 5, 6, 7]), tps, a, 19.0)
    assert r["trill run length"] == 6 and r["jack run length"] == 4 and r["spin run length"] == 9, r
    assert r["sweep run length"] == 9, r      # 567876567: back and forth
    print("score selftest ok")


def card(notes, tps, a, end, ref=None):
    """ref = the real chart's note times: where is this chart dense / sparse compared to the mapper's own plan."""
    notes = sorted([n for n in notes if n.t < end], key=lambda n: n.t)
    bt, bk = mai.beat_grid(tps, end + 1)
    bt = bt.astype(np.float64)
    beat = lambda t: float(np.diff(bt)[min(len(bt) - 2, max(0, np.searchsorted(bt, t) - 1))])
    out = {}
    g, tch = {}, {}
    for n in notes:
        if n.kind in BUTTON:
            g.setdefault(round(n.t, 3), set()).add(int(n.pos))
        elif len(n.pos) == 2 and n.pos[0] == "B":
            tch.setdefault(round(n.t, 3), set()).add(int(n.pos[1]))
    ts = sorted(g)
    # symmetry (doubles): axis-symmetric, and the next double (<= 2 beats) stays axis-symmetric
    for name, gg in (("", g), ("touch B ", tch)):
        d = [(t, sorted(gg[t])) for t in sorted(gg) if len(gg[t]) == 2]
        out[f"{name}doubles axis-symmetric"] = np.mean([AX(*x) for _, x in d]) if d else np.nan
        nx = [AX(*b) for (t0, a_), (t1, b) in zip(d, d[1:]) if t1 - t0 <= 2 * beat(t0) + 1e-3 and AX(*a_)]
        out[f"{name}next double stays axis"] = np.mean(nx) if nx else np.nan
    out["doubles / moments"] = sum(len(g[t]) == 2 for t in ts) / max(1, len(ts))
    # singles: streams (<= 1 beat apart, no double in between), moves and pattern runs
    streams, cur, prev = [], [], None
    for t in ts:
        if len(g[t]) != 1 or (prev is not None and t - prev > beat(prev) + 1e-3):
            if len(cur) > 1:
                streams.append(cur)
            cur = []
        if len(g[t]) == 1:
            cur.append(next(iter(g[t])))
        prev = t
    if len(cur) > 1:
        streams.append(cur)
    step = lambda p, q: (q - p + 4) % 8 - 4      # -4..3, signed shortest move
    moves = [step(p, q) for s in streams for p, q in zip(s, s[1:])]
    mv = np.abs(moves)
    nsing = sum(map(len, streams))
    for k, name in enumerate(["jack", "adjacent", "skip 1", "skip 2", "opposite"]):
        out[f"move {name}"] = np.mean(mv == k) if len(mv) else np.nan
    out["move axis-mirror"] = np.mean([AX(p, q) for s in streams for p, q in zip(s, s[1:])]) if moves else np.nan
    cover = {k: 0 for k in ("trill", "jack", "spin", "sweep", "any pattern")}
    lens = {k: [] for k in ("trill", "jack", "spin", "sweep")}
    for s in streams:
        n = len(s)
        cov = {k: np.zeros(n, bool) for k in lens}
        for per in (2, 3, 4):        # trill: ordered cycle of 2-4 buttons (1515, 234234, 23432343)
            f = [i >= per and s[i] == s[i - per] and s[i] != s[i - 1] for i in range(n)]
            for i, L in runs(f):
                lo, hi = i - per, i + L     # notes lo..hi-1
                if hi - lo >= max(5, 2 * per) and len(set(s[lo:hi])) >= 2:
                    cov["trill"][lo:hi] = True; lens["trill"].append(hi - lo)
        st = [step(p, q) for p, q in zip(s, s[1:])]
        for key, ok in (("jack", lambda j: st[j] == 0),
                        ("spin", lambda j: j > 0 and abs(st[j]) == 1 and st[j] == st[j - 1]),
                        ("sweep", lambda j: abs(st[j]) == 1)):
            f = [ok(j) for j in range(len(st))]
            for j, L in runs(f):
                lo, hi = j - (key == "spin"), j + L + 1
                seg = st[lo:hi - 1]
                need = 3 if key == "jack" else 5
                sweep_ok = key != "sweep" or (any(x != y for x, y in zip(seg, seg[1:])) and
                                              any(x == y for x, y in zip(seg, seg[1:])))   # reverses AND runs on
                if hi - lo >= need and sweep_ok:
                    cov[key][lo:hi] = True; lens[key].append(hi - lo)
        for k in lens:
            cover[k] += cov[k].sum()
        cover["any pattern"] += np.any(list(cov.values()), 0).sum()
    for k, v in cover.items():
        out[f"singles in {k}"] = v / max(1, nsing)
    for k, v in lens.items():
        out[f"{k} run length"] = np.mean(v) if v else np.nan
    # phrases: measure-long chunks (same rhythm) repeated exactly / as a D4 image (rotation by 90 deg, axis mirror)
    ms = bt[bk > 0]
    chunks = []
    for m0, m1 in zip(ms, ms[1:]):
        b = (m1 - m0) / 4
        ch = tuple((int(round((t - m0) / b * 12)), tuple(sorted(g[t]))) for t in ts if m0 - 0.005 <= t < m1 - 0.005)
        chunks.append(ch)
    ok = [c_ for c_ in chunks if len(c_) >= 2]
    img = lambda c_, f: tuple((x, tuple(sorted(f(p) for p in ps))) for x, ps in c_)
    nxt = [(a_, b_) for a_, b_ in zip(chunks, chunks[1:]) if len(a_) >= 2 and [x for x, _ in a_] == [x for x, _ in b_]]
    out["next measure same rhythm"] = len(nxt) / max(1, len(ok))
    out["next measure identical"] = sum(a_ == b_ for a_, b_ in nxt) / max(1, len(ok))
    out["next measure D4 image"] = sum(a_ != b_ and any(img(a_, f) == b_ for f in D4[1:]) for a_, b_ in nxt) / max(1, len(ok))
    seen, reuse = set(), 0
    for c_ in ok:
        if any(img(c_, f) in seen for f in D4):
            reuse += 1
        seen.add(c_)
    out["measure reuses an earlier one (D4)"] = reuse / max(1, len(ok))
    # slides
    sl = [(n, x) for n in notes for x in n.slides]
    out["slides / notes"] = len(sl) / max(1, len(notes))
    db = [x.dur / beat(n.t) for n, x in sl]
    out["slide <= 0.5 beat"] = np.mean([d <= 0.5 + 1e-3 for d in db]) if sl else np.nan
    out["slide >= 2 beats"] = np.mean([d >= 2 - 1e-3 for d in db]) if sl else np.nan
    nt = np.array([n.t for n in notes])
    busy = [np.sum((nt > n.t + x.wait + 0.01) & (nt < n.t + x.wait + x.dur - 0.01)) for n, x in sl]
    out["slides with notes during travel"] = np.mean([b > 0 for b in busy]) if sl else np.nan
    out["notes during a slide (mean)"] = np.mean(busy) if sl else np.nan
    out["slides with a note before it starts"] = np.mean([np.any((nt > n.t + 0.01) & (nt < n.t + x.wait - 0.01)) for n, x in sl]) if sl else np.nan
    # density / build-ups: 4-measure sections
    sec = ms[::4]
    cnt = np.array([np.sum((nt >= s0) & (nt < s1)) for s0, s1 in zip(sec, sec[1:])], float)
    dens = cnt / np.maximum(1e-9, np.diff(sec))
    rms = np.array([20 * np.log10(np.sqrt(np.mean(a[int(s0 * mai.SR):int(s1 * mai.SR)] ** 2)) + 1e-6) for s0, s1 in zip(sec, sec[1:])])
    live = cnt > 0
    rk = lambda x: np.argsort(np.argsort(x))
    out["section density ~ loudness"] = np.corrcoef(rk(dens[live]), rk(rms[live]))[0, 1] if live.sum() > 3 else np.nan
    out["section density CV"] = dens[live].std() / dens[live].mean() if live.sum() > 2 else np.nan
    if ref is not None:      # one sample vs real 0.51, the mean of 4 samples 0.66: the music fixes more than a sample shows
        per = lambda edges: np.array([np.sum((ref >= s0) & (ref < s1)) for s0, s1 in zip(edges, edges[1:])], float)
        mc = np.array([np.sum((nt >= s0) & (nt < s1)) for s0, s1 in zip(ms, ms[1:])], float)
        out["section density ~ real chart"] = np.corrcoef(rk(cnt), rk(per(sec)))[0, 1] if len(cnt) > 3 else np.nan
        out["measure density ~ real chart"] = np.corrcoef(rk(mc), rk(per(ms)))[0, 1] if len(mc) > 3 else np.nan
        quiet = per(ms) <= 2
        out["notes in the real chart's quiet measures"] = mc[quiet].mean() if quiet.any() else np.nan
    jumps = [i for i in np.argsort(-np.diff(rms))[:2] + 1 if live[i - 1] and rms[i] - rms[i - 1] > 1.0]
    out["drop: density after / before"] = np.mean([dens[i] / dens[i - 1] for i in jumps]) if jumps else np.nan
    rel = dens / dens[live].mean() if live.any() else dens
    for d in (-2, -1, 0, 1):     # real 80 Masters: .61 .77 1.03 1.16, the chart prepares you, then kicks up
        v = [rel[i + d] for i in jumps if 0 <= i + d < len(rel)]
        out[f"density at drop{d:+d} / mean" if d else "density at drop / mean"] = np.mean(v) if v else np.nan
    # timing + mix
    moments = sorted({round(n.t, 3) for n in notes})
    sd = [mai.snap_div(t, tps) for t in moments]
    out["triplet moments (1/3, 1/6, 1/12)"] = np.mean([d in (3, 6, 12) for d in sd]) if sd else np.nan
    out["off-grid moments"] = np.mean([d == 0 for d in sd]) if sd else np.nan
    out["onset hit"] = mai.onset_hit(nt, mai.onsets(a[:int(end * mai.SR)]))
    out["notes"] = len(notes)
    for k in ("tap", "hold", "slide", "touch"):
        out[f"mix {k}"] = sum(n.kind == k or (k == "touch" and n.kind == "thold") for n in notes) / max(1, len(notes))
    return out


def songs():
    data = pickle.load(open(mai.CACHE, "rb"))
    te = sorted([c for c in data["charts"] if c["song"] in data["held"] and c["audio"] and c["diff"] == 5],
                key=lambda c: c["song"])[:NSONG]
    out = []
    for c in te:
        diffs, _, _ = simai.parse_maidata((mai.DATA / "official" / c["song"] / "maidata.txt").read_text(), tm := {})
        out.append((c, diffs[5], tm[5]))
    return data["new"], out


def show(labels):
    res = {l: json.loads((OUT / f"{l}.json").read_text()) for l in labels}
    keys = list(max(res.values(), key=lambda r: len(r["mean"]))["mean"])
    print(f"{'':38s}" + "".join(f"{l[:12]:>13s}" for l in labels))
    for k in keys:
        row = ""
        for l in labels:
            v, sd = res[l]["mean"].get(k, np.nan), res[l].get("sd", {}).get(k)
            row += f"{v:9.3f}" + (f"±{sd:.2f}" if sd is not None and k != "notes" else "    ") if v == v else f"{'-':>13s}"
        print(f"{k:38s}{row}")


def paired(base, labels):
    """per-song paired diffs vs base (samples averaged per song first): mean / se / wins. score.py show's +-sd is only
    sample-to-sample spread; songs differ ~2x more (Neon review), so judge knobs here."""
    def per_song(l):
        r = json.loads((OUT / f"{l}.json").read_text())
        return {k: np.nanmean([[s[j][k] for s in r["samples"]] for j in range(len(r["samples"][0]))], 1)
                for k in r["samples"][0][0]}
    b = per_song(base)
    for l in labels:
        o = per_song(l)
        print(f"{l} - {base}: {'':16s}{'mean':>9s}{'se':>8s}  wins")
        for k in b:
            if k in o:
                d = o[k] - b[k]
                d = d[~np.isnan(d)]
                if len(d):
                    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
                    flag = " *" if abs(d.mean()) > 2 * se else ""
                    print(f"  {k:38s}{d.mean():+9.3f}{se:8.3f}  {(d > 0).sum()}/{len(d)}{flag}")


def save(label, gen, run, samples):
    keys = samples[0][0].keys()
    per_sample = [{k: float(np.nanmean([r[k] for r in s])) for k in keys} for s in samples]   # mean over songs
    mean = {k: float(np.nanmean([p[k] for p in per_sample])) for k in keys}
    sd = {k: float(np.nanstd([p[k] for p in per_sample])) for k in keys}                      # spread between samples
    (OUT / f"{label}.json").write_text(json.dumps(dict(gen=gen, run=run, mean=mean, sd=sd, samples=samples), default=float))


def main():
    label, *kv = sys.argv[1:]
    if label == "show":
        return show(kv)
    if label == "paired":     # paired BASE LABEL...
        return paired(kv[0], kv[1:])
    if label == "selftest":
        return selftest()
    OUT.mkdir(parents=True, exist_ok=True)
    new, ss = songs()
    if not (OUT / "real.json").exists():
        rows = []
        for c, notes, tps in ss:
            a = mai.load_song(c["audio"])
            rows.append(card(notes, tps, a, len(a) / mai.SR))
        mean = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        (OUT / "real.json").write_text(json.dumps(dict(mean=mean, songs=rows), default=float))
    if label == "real":
        return show(["real"])
    if label == "rescore":     # re-card saved charts after a metric change
        for l in kv:
            r = json.loads((OUT / f"{l}.json").read_text())
            samples = [[] for _ in range(len(r["samples"]))]
            for c, _, tps in ss:
                a = mai.load_song(c["audio"])
                for k in range(len(samples)):
                    d, _, _ = simai.parse_maidata((OUT / l / f"{c['song']}_{k}.txt").read_text(), {})
                    samples[k].append(card(d[5], tps, a, len(a) / mai.SR, c["times"]))
            save(l, r["gen"], r["run"], samples)
        return show(["real"] + kv)
    for x in kv:
        k, v = x.split("=")
        mai.GEN[k] = type(mai.GEN[k])(v) if k in mai.GEN else float(v)
    import torch
    m = mai.load_model(new, RUN).cuda().eval()
    t0 = time.time()
    samples = [[] for _ in range(NSAMP)]
    for j, (c, _, tps) in enumerate(ss):
        a = mai.load_song(c["audio"])
        torch.manual_seed(j)
        bt, chains = mai.generate(m, new, a, c["lv"] or 13.0, 5, log=lambda *_: None, tps=tps, kind=c["type"], n=NSAMP)
        for k, raw in enumerate(chains):
            notes, bpm = mai.to_chart(bt, raw)
            samples[k].append(card(notes, tps, a, len(a) / mai.SR, c["times"]))
            samples[k][-1]["notes dropped as unplayable"] = len(mai.item_notes(bt, raw)) - len(notes)
            mai.write_chart(notes, bpm, f"{c['song']} {label} {k}", 5, c["lv"], OUT / label / f"{c['song']}_{k}.txt")
        print(f"  song {j + 1}/{len(ss)} {c['song']} {time.time() - t0:.0f}s", flush=True)
    save(label, dict(mai.GEN), RUN, samples)
    show(["real"] + (["base"] if (OUT / "base.json").exists() and label != "base" else []) + [label])


if __name__ == "__main__":
    main()
