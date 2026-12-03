#!/usr/bin/env python3
"""PHATE k2/k3/k4 sweep on raw embeddings (2D distance from Wuhan clock)."""
import numpy as np, pandas as pd, time
import phate
from scipy.stats import spearmanr, pearsonr
from pathlib import Path

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

emb = np.load("analysis/cohort_validation/39_lamb_uk_rng/embeddings/embeddings.npy").astype(np.float32)
nodes = pd.read_csv("analysis/cohort_validation/39_lamb_uk_rng/nodes/nodes.csv")
w = 11272
days = (pd.to_datetime(nodes["collection_date"]) - pd.to_datetime(nodes["collection_date"]).min()).dt.days.to_numpy(float)[:w]

rows = []
for knn in [2, 3, 4]:
    op = phate.PHATE(n_components=2, knn=knn, decay=40, t="auto", n_jobs=1, random_state=42)
    t0 = time.time(); Y = op.fit_transform(emb)
    d2 = np.linalg.norm(Y[:w] - Y[w], axis=1)
    m = np.isfinite(d2)
    sp = spearmanr(d2[m], days[m]).statistic; pe = pearsonr(d2[m], days[m]).statistic
    rows.append(dict(method=f"phate_k{knn}", spearman=float(sp), pearson=float(pe), secs=time.time()-t0))
    log(f"PHATE k{knn}: Spearman={sp:+.4f} Pearson={pe:+.4f} ({time.time()-t0:.0f}s)")

pd.DataFrame(rows).to_csv("analysis/cohort_validation/47_lamb_uk_phate/phate_k234.csv", index=False)
log("done")
