#!/usr/bin/env python3
"""PHATE over a graph's geodesic distance matrix (precomputed_distance)."""
import numpy as np, pandas as pd, time, sys
import phate
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr, pearsonr
from pathlib import Path

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

out = Path("analysis/cohort_validation/48_lamb_uk_euclidean")
n = 11273; w = 11272
nodes = pd.read_csv("analysis/cohort_validation/39_lamb_uk_rng/nodes/nodes.csv")
days = (pd.to_datetime(nodes["collection_date"]) - pd.to_datetime(nodes["collection_date"]).min()).dt.days.to_numpy(float)[:w]

gname = sys.argv[1]
edges = np.load(out / f"{gname}_edges.npy")
D = np.load(out / "D_euclidean.npy", mmap_mode="r")

src, tgt = edges[:, 0], edges[:, 1]
wd = np.asarray(D[src, tgt]).ravel().astype(np.float32)
adj = csr_matrix((np.r_[wd, wd], (np.r_[src, tgt], np.r_[tgt, src])), shape=(n, n), dtype=np.float32)
log(f"{gname}: {edges.shape[0]:,} edges, computing all-pairs geodesics")

G = shortest_path(adj, method="D", directed=False).astype(np.float32)
np.fill_diagonal(G, 0.0)
log(f"geodesics G {G.shape}")

for knn in [5, 10]:
    op = phate.PHATE(n_components=2, knn=knn, decay=40, t="auto", knn_dist="precomputed_distance",
                     n_jobs=1, random_state=42)
    t0 = time.time(); Y = op.fit_transform(G); log(f"knn={knn} fit {time.time()-t0:.0f}s")
    d2 = np.linalg.norm(Y[:w] - Y[w], axis=1)
    sp = spearmanr(d2, days).statistic; pe = pearsonr(d2, days).statistic
    log(f"PHATE over {gname} knn={knn}: Spearman={sp:+.4f} Pearson={pe:+.4f}")
    np.save(out / f"phate_over_{gname}_knn{knn}_embedding.npy", Y.astype(np.float32))
log("done")
