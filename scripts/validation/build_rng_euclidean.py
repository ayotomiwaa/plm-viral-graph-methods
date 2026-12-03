#!/usr/bin/env python3
"""Full exact-witness RNG (Euclidean) build + root-to-tip clock."""
import numpy as np, pandas as pd, time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr, pearsonr
from pathlib import Path

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

out = Path("analysis/cohort_validation/48_lamb_uk_euclidean")
D = np.load(out / "D_euclidean.npy", mmap_mode="r")
nodes = pd.read_csv("analysis/cohort_validation/39_lamb_uk_rng/nodes/nodes.csv")
n = D.shape[0]; w = 11272
days = (pd.to_datetime(nodes["collection_date"]) - pd.to_datetime(nodes["collection_date"]).min()).dt.days.to_numpy(float)[:w]

def symmetric_knn_edges(D, k):
    idx = np.argpartition(D, kth=k - 1, axis=1)[:, :k]
    row_ids = np.arange(n)[:, None]; dist = D[row_ids, idx]
    order = np.argsort(dist, axis=1)
    idx = np.take_along_axis(idx, order, axis=1); dist = np.take_along_axis(dist, order, axis=1)
    edges = {}
    for i in range(n):
        for j, dij in zip(idx[i], dist[i]):
            j = int(j)
            if j == i: continue
            a, b = (i, j) if i < j else (j, i)
            prev = edges.get((a, b))
            if prev is None or float(dij) < prev: edges[(a, b)] = float(dij)
    return edges

log("building kNN7000 candidates")
cand = symmetric_knn_edges(D, 7000)
log(f"candidates {len(cand):,}")

kept = {}; pruned = 0; t0 = time.time()
items = list(cand.items())
for pos, ((i, j), dij) in enumerate(items, 1):
    if np.any((D[i] < dij) & (D[j] < dij)): pruned += 1
    else: kept[(i, j)] = float(dij)
    if pos % 500000 == 0: log(f"  {pos:,}/{len(items):,} kept={len(kept):,} {time.time()-t0:.0f}s")

rows=[];cols=[];data=[]
for (i,j),wd in kept.items():
    rows += [i,j]; cols += [j,i]; data += [wd,wd]
adj = csr_matrix((data,(rows,cols)), shape=(n,n), dtype=np.float32)
dist = dijkstra(adj, directed=False, indices=[w]).ravel()[:w]
m = np.isfinite(dist)
res = dict(method="rng", n_edges=len(kept), n_unreachable=int((~m).sum()),
           spearman=float(spearmanr(dist[m], days[m]).statistic),
           pearson=float(pearsonr(dist[m], days[m]).statistic))
log(f"RNG n_edges={len(kept):,} spearman={res['spearman']:.4f} pearson={res['pearson']:.4f}")
np.save(out / "rng_edges.npy", np.array(sorted(kept.keys()), dtype=np.int64))
pd.DataFrame([res]).to_csv(out / "rng_euclidean_clock.csv", index=False)
log("done")
