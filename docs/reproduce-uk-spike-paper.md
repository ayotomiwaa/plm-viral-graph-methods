# Reproduce the UK spike graph paper

*Neighborhood graphs capture variant structure and temporal ordering in SARS-CoV-2 spike embeddings*

The analysis compares Euclidean neighborhood graphs on 11,272 UK spike haplotype representatives and a separate Wuhan-Hu-1 reference. Readers can verify the panel size from the published metadata. Rebuilding the graphs also requires the ESM-2 vectors listed below.

## Check the published panel

Download the [Figure 7 archive](https://static.observableusercontent.com/files/02a3bbe05b0b1211f1d4f4b0acee4f430ee4a4fb65758065013267b61243215454cc4ed1618a5570ed340d78240d80cfc976b850866a498ec0924b9f04fa82bb) from [Lamb et al.'s Observable notebook](https://observablehq.com/@cvr-bioinfo/from-a-singlesequence-nature-communications). Extract `updated_90_proper_Mafft_Haplotype_Spikes_Annotated.tsv`. From the directory containing that file, run:

```bash
python3 - <<'PYTHON'
import csv

with open("updated_90_proper_Mafft_Haplotype_Spikes_Annotated.tsv", encoding="utf-8-sig", newline="") as table:
    rows = csv.DictReader(table, delimiter="\t")
    print(sum(1 for row in rows), "haplotype representatives")
PYTHON
```

Expected output: `11272 haplotype representatives`. The public table contains collection dates, variant labels, and cluster sizes. Its accessions match all 11,272 representatives used in the paper. [Original study](https://doi.org/10.1038/s41467-026-69569-9).

## Inputs for the graph analysis

| Input in the Figure 7 reproduction bundle | Role |
|---|---|
| `06_embeddings.npy` | 11,272 haplotype embeddings, each with 2,560 coordinates |
| `09_wuhan_embeddings.npy` | One 2,560-coordinate Wuhan-Hu-1 reference embedding |
| `06_ids.csv` | Metadata in the same row order as the haplotype embeddings |

The two local arrays and accession order were verified against the graph inputs. A public download or generation procedure for the exact arrays remains to be verified. The scalar scores in the published TSV cannot reconstruct the vectors. A full run from a fresh clone also needs the preprocessing steps that produce the cached Euclidean distance matrix and restricted RNG edge list.

## Code used for the paper

- [Panel loader](../scripts/graph_construction/reproduce_lamb_uk_rng.py) reads the Figure 7 inputs and appends the reference. This older script also builds Manhattan-distance graphs. The paper uses Euclidean edge weights.
- [Euclidean RNG construction](../scripts/validation/build_rng_euclidean.py) applies the relative neighborhood test to the cached Euclidean distance matrix.
- [PHATE on graph distances](../scripts/validation/phate_over_graph.py) computes all-pairs Euclidean-weighted shortest paths before running PHATE.
- [Unified sweep builder](../scripts/validation/build_unified_sweep_euclidean.py) scores the graphs and assembles the comparison table. Some PHATE time correlations are stored results in this script.

## Checks against the paper

| Result | Expected value |
|---|---|
| Restricted RNG, using the symmetrized 100-nearest-neighbor graph | 17,305 edges, 16,884 joining matching variant labels, Coleman's assortativity 0.9638 |
| Restricted RNG distance from Wuhan-Hu-1 versus collection date | Pearson 0.8336, Spearman 0.8476 |
| Full RNG, ratio of degree-five to degree-one trimmed mean multiplicity | 1.65 after trimming the upper 5% within each degree class |
