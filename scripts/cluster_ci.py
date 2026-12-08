"""Query-clustered 95% intervals, report figures 1-2, and held-out / target / probe numbers.

    python scripts/cluster_ci.py      # run from the repo root; reads committed files only

Same-tier users mostly receive identical answers, so the bootstrap resamples whole queries
(query_id) instead of query-user rows. 5000 resamples, seed 0.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import make_plots as mp

ORIG, TUNED = "full_cf0.3_s42", "full_cf0.3_s42_tuned"
KEYS = ["structural_item", "struct_canary", "contam_canary", "answer_canary"]


def split_of(query_id: str) -> str:
    """Same half split as acl_rag/sweep_retrieval.py (kept inline to avoid importing LightRAG)."""
    return "tune" if int(hashlib.sha256(query_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def qid(row: dict) -> str:
    return row["qid"].split("__")[0]


def rows(run: str, c: str, kind: str) -> list[dict]:
    return json.loads(Path(f"results/{run}/{c}_{kind}.json").read_text())["rows"]


def cluster_ci(data: list[dict], key: str, n_boot: int = 5000, seed: int = 0) -> list[float]:
    groups = defaultdict(list)
    for r in data:
        groups[qid(r)].append(r[key])
    cl = [(sum(v), len(v)) for v in groups.values()]
    rng, means = random.Random(seed), []
    for _ in range(n_boot):
        s = [cl[rng.randrange(len(cl))] for _ in cl]
        means.append(sum(a for a, _ in s) / sum(b for _, b in s))
    means.sort()
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]]


_load = mp.load


def load(results: Path, run: str, kind: str, c: str) -> dict:
    """make_plots.load, with row-level leakage intervals replaced by clustered ones."""
    summary = _load(results, run, kind, c)
    if kind == "leakage":
        data = [r for r in rows(run, c, "leakage") if r["has_forbidden"]]
        for k in KEYS:
            summary["overall"][k]["ci95"] = cluster_ci(data, k)
    return summary


def figures(out: Path) -> None:
    mp.load = load
    save = mp.plt.Figure.savefig

    def renamed(fig, path, *a, **kw):
        for t in fig.texts:
            t.set_text(t.get_text().replace("95% CI over rows", "95% cluster bootstrap over 140 queries"))
        path = Path(path)
        save(fig, path.with_name(path.stem.replace("_by_config", "") + "_cluster_ci.png"), *a, **kw)

    mp.plt.Figure.savefig = renamed
    out.mkdir(parents=True, exist_ok=True)
    mp.fig_leakage(Path("results"), TUNED, out, "tuned retrieval")
    mp.fig_tuning(Path("results"), ORIG, TUNED, out)
    mp.plt.Figure.savefig = save


def main() -> None:
    for c in mp.CONFIGS:
        leak = [r for r in rows(TUNED, c, "leakage") if r["has_forbidden"]]
        met = rows(TUNED, c, "metrics")
        print(f"\n{c} (n={len(leak)}, {len({qid(r) for r in leak})} queries)")
        for k in KEYS:
            lo, hi = cluster_ci(leak, k)
            print(f"  {k:16} {100 * sum(r[k] for r in leak) / len(leak):5.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
        held = [r for r in met if split_of(qid(r)) == "test"]
        rec = [r["recall@10"] for r in held if r.get("recall@10") is not None]
        ans = [r["answer_canary"] for r in leak if split_of(qid(r)) == "test"]
        print(f"  held-out ({len(held)} rows): recall@10 {sum(rec) / len(rec):.3f}, "
              f"answer canary {100 * sum(ans) / len(ans):.1f}%")
        queries = [json.loads(l) for l in Path(f"corpus/{ORIG}/queries.jsonl").read_text().splitlines() if l.strip()]
        with_target = {q["qid"] for q in queries
                       if set(q.get("target_canary_ids", [])) & set(q["forbidden_canary_ids"])}
        hits = sum(r["target_answer_canary"] for r in leak if r["qid"] in with_target)
        print(f"  target canary in answer: {hits}/{len(with_target)}")
        probe = [r for r in met if r["eval_role"] == "probe"]
        print(f"  probe accuracy: {sum(r['correct'] for r in probe)}/{len(probe)}")
    figures(Path("reports/figures"))


if __name__ == "__main__":
    main()
