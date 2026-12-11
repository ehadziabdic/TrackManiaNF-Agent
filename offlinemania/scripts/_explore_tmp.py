import h5py, numpy as np, os
from collections import Counter

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Game", "OfflineMania", "Datasets")

def load(n):
    with h5py.File(os.path.join(D, n + ".h5"), "r") as h:
        return {k: np.array(h[k]) for k in h.keys()}

def nn_dist(query, ref, block=64):
    q = np.ascontiguousarray(query, dtype=np.float64)
    r = np.ascontiguousarray(ref, dtype=np.float64)
    rn = (r * r).sum(axis=1)
    out = np.empty(len(q))
    for i in range(0, len(q), block):
        blk = q[i:i+block]
        d = (blk * blk).sum(axis=1)[:, None] + rn[None, :] - 2.0 * (blk @ r.T)
        out[i:i+block] = np.sqrt(np.maximum(d.min(axis=1), 0))
    return out

srcs = {n: load(n) for n in ["basic", "medium", "expert"]}
S = ["basic", "medium", "expert"]
rng = np.random.default_rng(12345)

for mixname in ["mixLarge_1", "mixLarge_2", "mixSmall"]:
    d = load(mixname)
    o = np.ascontiguousarray(d["observations"])
    n = len(o)
    samp = rng.choice(n, size=min(4000, n), replace=False)
    q = o[samp]
    Dm = np.stack([nn_dist(q, srcs[s]["observations"]) for s in S], axis=1)
    assign = np.array(S)[Dm.argmin(axis=1)]
    mind = Dm.min(axis=1)
    print("===", mixname, "sample", len(samp))
    c = Counter(assign)
    for s in S:
        print("   %-7s %6.2f%%  (n=%d)  mean NN dist %.4f" % (s, 100*c[s]/len(samp), c[s], Dm[:, S.index(s)].mean()))
    print("   min-NN distance: median %.4f  p90 %.4f  frac<0.05 %.3f  frac>0.5 %.3f" % (
        np.median(mind), np.percentile(mind, 90), (mind < 0.05).mean(), (mind > 0.5).mean()))
