# Authorization-Aware LightRAG

Permission-scoped retrieval for graph RAG, built on LightRAG 1.5.7. AMS 691.01 Group 4, Stony Brook University.

**Repository:** https://github.com/ArnavDesai235/AMS691

Graph RAG merges every mention of an entity into one description, even when the mentions come from documents with different permissions. Filtering which items a user receives does not remove restricted text already inside a description. This project measures that leak and tests a fix.

## Results

Tuned run, one corpus (seed 42, cross-tier fraction 0.3). Leakage is the share of the 840 non-executive query-user rows.

| Config | Mechanism | Unreadable item served | Contamination in context | Canary in answer | Recall@10 |
|---|---|---|---|---|---|
| C1 | No access control | 98.1% | 46.9% | 51.9% | 0.754 |
| C2 | Post-retrieval filter | 0 | 47.4% | 10.2% | 0.806 |
| C3 | Pre-filter | 0 | 49.0% | 9.5% | 0.776 |
| C4 | C3 + per-user descriptions | 0 | 0 | 0 | 0.774 |

C4's zero means no leak was detected by string matching, not that none is possible.

![Leakage by configuration](reports/figures/fig1_leakage_cluster_ci.png)

## Layout

| Path | Contents |
|---|---|
| `corpus_gen/`, `corpus/` | Corpus generator and generated corpora |
| `acl_rag/` | Ingestion, enforcement (C1 to C4), runner, metrics and leakage detectors |
| `configs/` | Corpus, retrieval and cluster settings |
| `rag_storage/` | Built LightRAG indexes |
| `results/` | Per-run answers, metrics and leakage scores |
| `reports/` | Written reports and figures |
| `scripts/` | Figures, clustered intervals and the SLURM job |
| `tests/` | Offline tests |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q tests          # offline, no GPU or model needed
```

On the cluster, use `conda env create -f environment.yml` and follow [DESIGN_backend.md](DESIGN_backend.md) to install Ollama and the models.

## Reproducing the results

Scoring and figures use the committed result files and need no GPU. Run from the repository root.

```bash
python -m acl_rag.leakage --rag-config configs/rag_full_tuned.yaml
python -m acl_rag.metrics --rag-config configs/rag_full_tuned.yaml
python -m acl_rag.check_c4_index --rag-config configs/rag_full.yaml
python scripts/make_plots.py
python scripts/cluster_ci.py       # clustered 95% intervals and report figures
```

Leakage scoring can take several minutes per configuration. Re-running the experiments needs a GPU:

```bash
STEPS="C1 C2 C3 C4 metrics leakage" RAG_CONFIG=configs/rag_full_tuned.yaml sbatch scripts/run_ollama_job.sbatch
```

The job script defaults to an 8 hour limit. The full tuned run took 1 day 15 hours, so raise it with `--time`.

## Documentation

- [Corpus and ground truth](DESIGN_corpus.md) (Arnav)
- [C1 to C3, cache keys, runner and metrics](DESIGN_enforcement.md) (Bala)
- [C4 fragment filtering and validation](DESIGN_c4.md) (Sai)
- [Backend, models and cluster](DESIGN_backend.md)
- [Full-corpus generation and ingestion](REPORT_qwen_corpus_and_ingest.md)
- [Results report](reports/REPORT_results.md)

## Team

Arnav Desai, Bala Ramya Gudivaka, Sai Sony Malapati. See [LICENSE](LICENSE).
