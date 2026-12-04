"""CPU check for mai.sample_step (GEN kind_top_p). python tools/test_kind_top_p.py"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mai import sample_step, kind_gid


def old(z, tp):     # Decoder.run's sampler before sample_step
    ps, order = torch.softmax(z, -1).sort(-1, descending=True)
    ps = ps * (ps.cumsum(-1) - ps < tp)
    return order.gather(1, torch.multinomial(ps, 1))


def main():
    z, groups = torch.randn(4, 120), [torch.arange(0, 8), torch.arange(8, 16)]
    torch.manual_seed(1); a = old(z, 0.9)
    torch.manual_seed(1); b = sample_step(z, 0.9, kind_gid(groups, 120, 'cpu'), 0.0)
    assert torch.equal(a, b), "kind_top_p=0 must be the old sampler"

    # tap 0.30, slide 0.35 spread over 8 positions, others 0.25 / 0.10: token top-p cuts slide positions,
    # kind top-p keeps slide, tap, 0.25 (= 0.90) -> slide share 0.35 / 0.90
    z = torch.tensor([0.30] + [0.35 / 8] * 8 + [0.25, 0.10]).log().expand(20000, -1)
    torch.manual_seed(2)
    o = old(z, 0.9)
    s_old = ((o >= 1) & (o <= 8)).float().mean().item()
    torch.manual_seed(2)
    n = sample_step(z, 0.9, kind_gid([torch.arange(1, 9)], 11, 'cpu'), 0.9)
    s_new = ((n >= 1) & (n <= 8)).float().mean().item()
    assert s_old < 0.32 and abs(s_new - 0.35 / 0.90) < 0.015, (s_old, s_new)
    assert not (n == 10).any(), "the 0.10 singleton is outside kind top-p 0.9"

    z = torch.randn(3, 50)
    z[:, [2, 12, 33]] = -float("inf")       # masked tokens, inside and outside groups
    tp = torch.tensor([[0.9], [0.97], [0.9]])
    dur = torch.tensor([[False], [True], [False]])
    n = torch.cat([sample_step(z, tp, kind_gid([torch.arange(0, 10), torch.arange(10, 20)], 50, 'cpu'), 0.9, dur)
                   for _ in range(5000)])
    assert n.shape == (15000, 1) and not torch.isin(n, torch.tensor([2, 12, 33])).any()
    # a WHEN step (no mass on the kinds) keeps token top-p even when kind_top_p differs (Neon finding 1)
    z = torch.tensor([0.45, 0.25, 0.15, 0.10, 0.05, 1e-9]).log().expand(20000, -1)
    n = sample_step(z, 0.9, kind_gid([torch.tensor([5])], 6, 'cpu'), 0.5)
    assert set(n[:, 0].tolist()) == {0, 1, 2, 3}, set(n[:, 0].tolist())
    # a dur_free row samples by token top-p even with mass on a kind
    z = torch.tensor([0.51] + [0.49 / 8] * 8).log().expand(20000, -1)
    n = sample_step(z, 0.6, kind_gid([torch.arange(1, 9)], 9, 'cpu'), 0.9, torch.ones(20000, 1, dtype=torch.bool))
    assert ((n >= 1).float().mean() - 0.19).abs() < 0.02, (n >= 1).float().mean()
    print(f"test_kind_top_p ok (slide share old {s_old:.3f}, new {s_new:.3f}, want {0.35 / 0.9:.3f})")


if __name__ == "__main__":
    main()
