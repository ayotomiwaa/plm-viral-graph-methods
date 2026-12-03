#!/usr/bin/env python3
"""Unified Euclidean sweep. Run with ./phate_env/bin/python.

Columns: graph, candidate_k, n_edges, mean_degree, degree_std, degree_min, degree_max,
n_components, n_unreachable, coleman_h, observed_same_variant, pearson_clock,
spearman_clock, spearman_deg_mult, pearson_deg_mult, pearson_deg_logmult.

PHATE homophily counts positive off-diagonal edges in the full affinity kernel.
The homophily_basis column identifies the edge set, or a distance-only baseline.
"""
import numpy as np, pandas as pd
import graphtools
from collections import Counter
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import connected_components, dijkstra, shortest_path
from scipy.stats import pearsonr, spearmanr
from pathlib import Path

OUT = Path("analysis/cohort_validation/48_lamb_uk_euclidean")
D = np.load(OUT / "D_euclidean.npy", mmap_mode="r")
nodes = pd.read_csv("analysis/cohort_validation/39_lamb_uk_rng/nodes/nodes.csv")
n = D.shape[0]; w = 11272
labels = nodes["variant"].astype(str).str.strip().to_numpy()
dates = pd.to_datetime(nodes["collection_date"], errors="coerce")
days = (dates - dates.min()).dt.days.to_numpy(dtype=float)[:w]
mult = nodes["cluster_size"].astype(float).to_numpy()


def coleman_h(labels, src, tgt):
    s, t = labels[src], labels[tgt]
    valid = (s != "") & (s != "nan") & (t != "") & (t != "nan")
    s, t = s[valid], t[valid]
    m = len(s)
    if m == 0:
        return np.nan, np.nan
    observed = float((s == t).mean())
    stubs = Counter()
    for a, b in zip(s, t):
        stubs[a] += 1; stubs[b] += 1
    frac = {k: v / (2 * m) for k, v in stubs.items()}
    expected = sum(v * v for v in frac.values())
    h = (observed - expected) / (1.0 - expected) if expected != 1.0 else np.nan
    return float(h), observed


def score(adj):
    deg = np.diff(adj.indptr).astype(float)
    ncomp, lab = connected_components(adj, directed=False, return_labels=True)
    coo = adj.tocoo(copy=False)
    mm = coo.row < coo.col
    src, tgt = coo.row[mm].astype(np.int64), coo.col[mm].astype(np.int64)
    h, obs = coleman_h(labels, src, tgt)
    reachable = lab[:w] == lab[w]
    dist = dijkstra(adj, directed=False, indices=[w]).ravel()[:w]
    mask = np.isfinite(dist) & reachable & np.isfinite(days)
    p = pearsonr(dist[mask], days[mask]).statistic
    sp = spearmanr(dist[mask], days[mask]).statistic
    keep = np.arange(adj.shape[0]) != w
    d, mmu = deg[keep], mult[keep]
    return {
        "n_edges": int(adj.nnz // 2),
        "mean_degree": float(deg.mean()),
        "degree_std": float(deg.std()),
        "degree_min": int(deg.min()),
        "degree_max": int(deg.max()),
        "n_components": int(ncomp),
        "n_unreachable": int((~reachable).sum()),
        "coleman_h": h, "observed_same_variant": obs,
        "pearson_clock": float(p), "spearman_clock": float(sp),
        "spearman_deg_mult": float(spearmanr(d, mmu).statistic),
        "pearson_deg_mult": float(pearsonr(d, mmu).statistic),
        "pearson_deg_logmult": float(pearsonr(d, np.log10(np.maximum(mmu, 1.0))).statistic),
    }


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


def edges_to_csr(edges):
    rows=[];cols=[];data=[]
    for (i,j),wd in edges.items():
        rows += [i,j]; cols += [j,i]; data += [wd,wd]
    return csr_matrix((data,(rows,cols)), shape=(n,n), dtype=np.float32)


def prim_mst(D):
    in_tree = np.zeros(n, bool); in_tree[0]=True
    min_dist = D[0].astype(np.float64).copy(); min_dist[0]=np.inf
    parent = np.zeros(n, np.int64); edges=[]
    for _ in range(n-1):
        u = int(np.argmin(min_dist)); edges.append((int(parent[u]),u,float(min_dist[u])))
        in_tree[u]=True; min_dist[u]=np.inf
        du=D[u].astype(np.float64); upd=(~in_tree)&(du<min_dist); min_dist[upd]=du[upd]; parent[upd]=u
    return edges


def load_edges(path):
    e = np.load(path)
    wd = np.asarray(D[e[:,0], e[:,1]]).ravel().astype(np.float32)
    return {(int(i), int(j)): float(d) for (i,j),d in zip(e, wd)}


cols = ["graph","candidate_k","n_edges","mean_degree","degree_std","degree_min","degree_max",
        "n_components","n_unreachable","coleman_h","observed_same_variant","pearson_clock",
        "spearman_clock","spearman_deg_mult","pearson_deg_mult","pearson_deg_logmult","homophily_basis"]
rows = []

def add_graph(name, k, edges):
    r = score(edges_to_csr(edges))
    r.update(graph=name, candidate_k=k, homophily_basis="undirected graph edges")
    rows.append(r)

def add_clock(name, k, sp, pe, affinity_input=None, precomputed=None):
    r = {c: np.nan for c in cols}
    r.update(graph=name, candidate_k=k, pearson_clock=pe, spearman_clock=sp,
             homophily_basis="undefined (distance only)")
    if affinity_input is not None:
        # PHATE 2.0.0 fit settings; landmark compression happens after this kernel.
        graph = graphtools.Graph(
            affinity_input, n_pca=100 if precomputed is None else None,
            precomputed=precomputed, knn=k, decay=40, thresh=1e-4,
            random_state=42, n_jobs=1, verbose=False,
        )
        edges = triu(graph.K, k=1, format="coo")
        edges.eliminate_zeros()
        h, observed = coleman_h(labels, edges.row, edges.col)
        r.update(n_edges=edges.nnz, coleman_h=h, observed_same_variant=observed,
                 homophily_basis="PHATE node-level affinity edges")
    rows.append(r)

# graph rows
add_graph("mst", np.nan, { (a,b):wd for a,b,wd in prim_mst(D) })
for k in [2,5,10,50,100]:
    add_graph(f"knn{k}", k, symmetric_knn_edges(D, k))
add_graph("rng_full", -1, load_edges(OUT/"rng_edges.npy"))
add_graph("rng_of_knn100", 100, load_edges(OUT/"rng_of_knn100_edges.npy"))

# distance and PHATE rows
add_clock("euclidean_raw", np.nan, 0.7320, 0.6259)
add_clock("hamming_aa", np.nan, 0.6945, 0.4307)
ph = {2:(0.4180,0.4487),3:(0.4314,0.6073),4:(0.6535,0.7106),5:(0.7109,0.8199),
      10:(0.8976,0.9068),25:(0.8957,0.9029),50:(0.8958,0.9057),100:(0.8990,0.9039)}
embeddings = np.load("analysis/cohort_validation/39_lamb_uk_rng/embeddings/embeddings.npy")
for k, (sp, pe) in ph.items():
    add_clock(f"phate_k{k}", k, sp, pe, embeddings)

for base, clocks in [
    ("rng", [(5, 0.8447, 0.8135), (10, 0.8335, 0.8088)]),
    ("rng_of_knn100", [(5, 0.8898, 0.8800), (10, 0.8998, 0.8972)]),
]:
    adjacency = edges_to_csr(load_edges(OUT / f"{base}_edges.npy"))
    geodesics = shortest_path(adjacency, method="D", directed=False).astype(np.float32)
    for k, sp, pe in clocks:
        add_clock(f"phate_over_{base}_k{k}", k, sp, pe, geodesics, "distance")

df = pd.DataFrame(rows)[cols]
df.to_csv(OUT/"unified_sweep_euclidean.csv", index=False)
print(df.round(4).to_string(index=False))
print(f"\nwrote {OUT/'unified_sweep_euclidean.csv'}")
