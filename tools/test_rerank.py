"""CPU check for mai.cand_score (plan_k candidate reranking). python tools/test_rerank.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mai


def pick(cands, want, lps, prev=()):
    return min(range(len(cands)), key=lambda q: (mai.cand_score(cands[q], want, prev), -lps[q]))


def with_gen(**kw):
    old = {k: mai.GEN[k] for k in kw}
    mai.GEN.update(kw)
    return old


def main():
    r = random.Random(0)
    toks = [f"{k}_{p}" for k in ("TAP", "HOLD") for p in range(1, 9)]
    mai.GEN.update(rerank_sym=0.0, rerank_mix=0.0, rerank_hands=0.0)   # off = the old pick (defaults are on now)
    for _ in range(500):    # weights 0 = the old abs(len - plan) pick, ties to the higher logprob then the first
        k, want = r.choice([2, 4, 8]), r.uniform(0, 16)
        cands = [[[j * 0.25, 4, [r.choice(toks)]] for j in range(r.randint(0, 18))] for _ in range(k)]
        lps = [r.choice([-1.0, -2.0]) for _ in range(k)]
        assert pick(cands, want, lps) == min(range(k), key=lambda q: (abs(len(cands[q]) - want), -lps[q]))

    sym = [[0.0, 4, ["TAP_2", "TAP_7"]], [0.5, 4, ["TAP_1"]]]          # 2+7 = 9: vertical axis
    asym = [[0.0, 4, ["TAP_2", "TAP_6"]], [0.5, 4, ["TAP_1"]]]
    slide = [[0.0, 4, ["TAP_1"]], [0.5, 4, ["SLIDE_3", "SLIDE", "S-", "E7", "W100", "D50"]]]
    taps = [[0.0, 4, ["TAP_1"]], [0.5, 4, ["TAP_3"]]]
    clash = [[0.0, 4, ["TAP_1", "TAP_4", "TAP_6"]], [0.5, 4, ["TAP_2"]]]  # 3 hands at once
    for kw, good, bad in ((dict(rerank_sym=1.0), sym, asym), (dict(rerank_mix=1.0), slide, taps),
                          (dict(rerank_hands=1.0), taps, clash)):
        old = with_gen(**kw)
        prev = [[-4 + j * 0.5, 4, [f"TAP_{j % 8 + 1}"]] for j in range(8)]     # a tap-only chain so far
        assert pick([bad, good], 2, [0, 0], prev) == 1 and pick([good, bad], 2, [0, 0], prev) == 0, kw
        mai.GEN.update(old)

    bt = [0.0, 0.5, 1.0, 1.5, 2.0]
    old = with_gen(rerank_sym=1.0)
    # scored as the chart writes it: a 10 ms-off pair snaps onto one beat = an off-axis double (Neon finding 3)
    assert mai.cand_score([[0.49, 1, ["TAP_2"]], [0.50, 1, ["TAP_6"]]], 2, (), bt) == 1.0
    assert mai.cand_score([[0.5, 1, ["TAP_2"]]], 1, (), bt) == mai.REAL_ASYM   # no doubles = official rate, not free
    mai.GEN.update(old)
    old = with_gen(rerank_mix=1.0)      # STD charts have no touches: a touch costs there, a missing one does not
    prev = [[j * 0.5, 4, ["TAP_1"]] for j in range(6)] + [[3.0, 4, ["HOLD_2", "D50"]], [3.5, 4, ["SLIDE_3", "SLIDE", "S-", "E7", "W50", "D50"]]]
    tch, tap = [[4.0, 4, ["TOUCH_C"]]], [[4.0, 4, ["TAP_4"]]]
    assert mai.cand_score(tap, 1, prev, kind="STD") < mai.cand_score(tch, 1, prev, kind="STD")
    assert mai.cand_score(tch, 1, prev, kind="DX") < mai.cand_score(tap, 1, prev, kind="DX")
    assert mai.cand_score([], 0, []) == 0.0                                  # empty start: nothing to score
    mai.GEN.update(old)
    old = with_gen(rerank_hands=1.0)    # a hold from the chain's tail still held -> same-button tap is dropped
    prev = [[-0.5, 4, ["HOLD_5", "D200"]]]
    assert mai.cand_score([[0.0, 4, ["TAP_5"]]], 1, prev) == 1.0
    assert mai.cand_score([[0.0, 4, ["TAP_3"]]], 1, prev) == 0.0
    mai.GEN.update(old)
    print("test_rerank ok")


if __name__ == "__main__":
    main()
