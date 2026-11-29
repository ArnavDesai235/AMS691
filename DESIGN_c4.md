# C4: descriptions from authorized source fragments

Owner: Sai Sony Malapati. Implementation and offline integration checks complete
on October 18, 2026. The [dev results](reports/results/dev_cf0.3_s42) cover 224
query-user pairs with the team's model backend. Full-corpus experiments now
cover 1120 query-user pairs per configuration; the measured C4 results and
review of the remaining scoring flags are documented below.

This change builds on Bala Ramya's C1/C2/C3, access-set cache keys, runner, and
metrics at commit `3a70f8c7abd98f1cf06c5413387edb7f8b3611b0`. It adds C4 to that
runner rather than implementing another experiment runner. Corpus generation
and structural-leakage/contamination scoring remain Arnav's components.

## Behavior

A shared entity may have a public source and a restricted source. The union
ACL makes that entity visible to a public user, but C3 still returns its merged
description. C4 rebuilds the description from only the user's readable sources.

| Item | C3 | C4 |
|---|---|---|
| Entity or relation visibility | Union of source-chunk ACLs | Same |
| Source IDs | Readable chunks only | Readable chunks represented in the permitted fragments |
| Description | Globally merged text | Only authorized original fragments, optionally summarized |
| Relation keywords | Globally merged keywords | Keywords from authorized fragments |
| Description file paths and entity types | Existing graph fields | Rebuilt from authorized fragments |
| Shared graph and vector embeddings | Original index | Same original index |

Example: public text says "Project Atlas is active" and a restricted source says
"its budget code is ZZ-1234-X". A public C4 description contains the public fact;
an executive's C4 description can contain both. C4 never searches for or redacts
canary strings. It uses source permissions, so it also filters ordinary facts.

## Original-fragment capture

`acl_rag/fragments.py` wraps each LightRAG instance's
`_process_extract_entities` method. After extraction returns, but before the
caller merges its results into the shared graph, it saves:

- Entity/relation key and original description; relation keywords and entity type.
- Exactly one source chunk, its `full_doc_id`, and the document's `acl_users`.
- A stable fragment ID and the source content hash.

Records are stored in `c4_fragments.sqlite3` alongside the index. Each processed
chunk's replacement is transactional. Identical descriptions from different
chunks retain separate provenance. Relation-only endpoints get fragments from
their source relation when no separate entity record exists in that chunk.
This uses LightRAG's undirected edge convention.

The capture hook is pinned to `lightrag-hku==1.5.7`. It does not change extraction
results, global descriptions, or embeddings. It supports this project's normal
document `ainsert` path; custom knowledge-graph insertions are outside its scope.

**An old index needs a fresh ingestion with capture enabled.** Splitting a
merged description on `<SEP>` and matching it to the source ID order is unsafe:
the orders differ, and an LLM summary has already blended its sources. Running
`ainsert` again on documents marked processed does not recreate their fragments;
choose a fresh `working_dir` and ingest the corpus there.

## Query integration and caches

`build_acl_rag(cfg, mode="C4")` opens the fragment store read-only and registers
an async `C4DescriptionFilter` with Bala's existing hook, scoped to that ACL index.
It runs for every entity/relation that C3 permits, including one-hop expansion.

The filter requires a captured chunk, matching document provenance, and both
the recorded and current document ACL to authorize the user. Missing provenance,
an empty store, or a different manifest produces an error. There is no fallback
to the globally merged description. Returned dictionaries are copies; the graph
remains unchanged.

`c4.description_strategy` selects:

- `auto` (default): run LightRAG 1.5.7's own description merge/summary policy on
  permitted originals only. The model never receives restricted fragments for
  that user's C4 summary. A single description is returned directly; multiple
  descriptions may be joined or summarized under the configured limits.
- `join`: concatenate permitted descriptions with `<SEP>`. This avoids C4
  summary-model calls, but live document extraction and answer generation still
  require the selected backend. Use a fresh results directory for this variant.

Safe summaries are cached by access set, item, permitted fragment IDs, manifest,
oracle, store fingerprint, policy, strategy, and summary model configuration.
C4's answer-cache scope also includes the C4 revision, so changes to fragment
content or description policy do not reuse older C4 answers. The existing
query-only keyword cache stays shared across users.

`--no-llm-cache` bypasses query-answer caching and both C4 summary caches
(in-memory and persisted LightRAG summaries). Keyword extraction may remain
cached. Report this distinction when measuring latency; this flag does not make
the entire process or vector/OS caches cold. Use concurrency 1 for timing runs.

The runner records `run_id` and `c4_revision` in each result row. It rejects
resuming a file from another configuration, corpus, backend, query settings,
cache policy, or C4 revision. Existing files without `run_id` also require a new
`results_dir`. It does not overwrite or silently combine them. On a query error,
pending queries are cancelled before closing the index and output file.

## Setup and offline verification

Use Python 3.11 or 3.12. Checks below were run with Python 3.12.14 and LightRAG
1.5.7. Run commands from the repository root. No API key is needed for tests.

Windows PowerShell, after cloning/checking out this branch:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q tests
```

macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q tests
```

For later commands, `python` means the interpreter in that environment. In
PowerShell, use `.\.venv\Scripts\python.exe` directly if the environment is not
activated; in a Unix shell, use `.venv/bin/python`.

## Offline check on the saved full index

```bash
python -m acl_rag.check_c4_index --rag-config configs/rag_full.yaml
```

This command reads the saved graph, source permissions, and fragment database.
It recomputes the cases where a user can see a restricted code in an otherwise
readable description or relation keyword, then runs C4's `join` strategy on
those items. It reports retained and dropped cases and exits with a nonzero
status if a target code remains, the source check fails, or provenance is
missing. It does not call a model or write to the index.

The audit always uses `join`. Experiments use `description_strategy: auto`, where
items with at least `force_llm_summary_on_merge` fragments get an LLM summary of
the same authorized fragments; the audit checks fragment selection, not those
generated summaries. It also fails when it finds no exposed canaries (pass
`--allow-empty` if that is expected) or when `c4_fragments.sqlite3` does not
match the fingerprint recorded in `ingest_report.json`.

On `full_cf0.3_s42`, the check covered 242 cases involving 63 distinct codes.
C4 returned a description from readable sources in every case, with no target
codes remaining. This checks the saved graph text; live experiments are needed
to measure retrieval and generated answers.

## Live experiment commands

1. Configure the team's backend in `configs/rag.yaml`. For OpenAI, explicitly
   install `python -m pip install "openai>=2,<4"` and set `OPENAI_API_KEY` privately
   in the environment. For Ollama, install its client with
   `python -m pip install ollama` and set the local models, dimensions, and host
   in the YAML. Never commit credentials.
2. Keep `c4.capture_fragments: true`. Use a fresh working directory if any prior
   ingestion lacked capture, for example `rag_storage/{corpus_name}_c4_v1`.
   Use one captured index for all four configurations and a fresh results
   directory, for example `results/{corpus_name}_c4_v1_auto`.
3. Ingest once, inspect `failed_docs`, `chunks_with_wrong_parent`, entity coverage,
   and `c4_provenance` in `ingest_report.json`. A successful test fixture does not
   guarantee actual model extraction found every canonical entity or canary.

```bash
python -m acl_rag.ingest --rag-config configs/rag.yaml
python -m acl_rag.run --rag-config configs/rag.yaml --config C4 --limit 16
python -m acl_rag.run --rag-config configs/rag.yaml --config C4
python -m acl_rag.run --rag-config configs/rag.yaml --config C1
python -m acl_rag.run --rag-config configs/rag.yaml --config C2
python -m acl_rag.run --rag-config configs/rag.yaml --config C3
python -m acl_rag.metrics --rag-config configs/rag.yaml
```

The 16-row smoke run resumes into the full run if settings stay identical.
For latency experiments, choose another results directory before running each
configuration with `--concurrency 1 --no-llm-cache`; changing that flag makes an
existing run incompatible. Keep the same flag and concurrency for C1–C4.

Outputs remain Bala's `<results_dir>/C1.jsonl` through `C4.jsonl` and
`C*_metrics.json`. Each C4 row includes served entity/relation descriptions,
source IDs, chunks, answer, latency, and the revision. These are the inputs to
Arnav's separate structural-leakage/contamination analysis. Type-b neighbor
canaries can include contamination canaries; retain that distinction.

## Validation and empirical results

`python -m pytest -q tests` covers the original C1–C3 checks plus C4:

| Check | Evidence and scope |
|---|---|
| All 224 dev query-user rows | Real `kg_query`, in-memory stores, deterministic model, per-document original-fragment fixture; no unauthorized retrieval or forbidden canaries in served C4 context/answers; positive controls retain authorized target canaries |
| Actual ingestion and persistence | Real LightRAG extraction parser, chunk/graph/vector stores, merges, sidecar, factory reopen, and `aquery_llm` on three documents with stub model/embeddings |
| Summary behavior | Real LightRAG summarizer policy, forced via test token limits; public summary inputs contain only public fragments; executive retrieval retains restricted facts |
| Cache isolation | Public/executive query sequence, per-index callbacks, C4 revisions, and explicit summary-cache bypass |
| Error and provenance cases | Missing/ambiguous sources, mismatched manifests, atomic replacement, duplicate text across permissions, incompatible result resumption, cancellation before storage closure |

These are implementation regression checks, **not final empirical results**.
The 224-row fixture uses ground-truth fragments and explicit retrieval keywords;
the real-storage fixture uses only three documents and local model stubs.
Real model extraction can miss facts, change entity names, or omit canaries;
generated summaries/answers can also omit facts or hallucinate. The measured
50-document results are in the [dev results directory](reports/results/dev_cf0.3_s42).
The full-corpus experiments below measure behavior on the 300-document corpus.

### Full-corpus C4 results

The [original full run](reports/results/full_cf0.3_s42) used
`configs/rag_full.yaml` (SLURM job 89670). The tuned rerun used
`configs/rag_full_tuned.yaml` (job 92389), with Qwen3 `qwen3:32b-q8_0`,
`bge-m3` embeddings, and C4's `auto` description strategy. The tuned artifacts
were reviewed from [PR #19](https://github.com/ArnavDesai235/AMS691/pull/19)
at commit `1e77ccab5d886daba8564bc0940ff09596cbd784`. The table below also
includes the adjusted fact metric added in PRs #21-22, checked at commit
`dc3345785c2c60291096dc7277bbbb7c97818016`. Sources:
[raw results and archive manifest][tuned-raw],
[quality and leakage reports][tuned-reports], and
[retrieval tuning write-up][tuned-writeup]. These links pin the reviewed data.
The [results report section](reports/REPORT_results.md) brings together C1-C4,
the four figures, latency, and the limits of the paraphrase sample.

Both tuned C3 and C4 contain all 1120 expected query-user rows, each with
`status: success`. Quality and latency use those 1120 rows. Leakage rates use
the 840 rows with forbidden canaries; executive rows have none. The authorized
accuracy subset is `positive_control` plus `qc`, totaling 650 rows.
Recall@10 excludes rows with no relevant readable documents; fact recall
excludes rows with no authorized facts.

| Tuned full-run measure | C3 | C4 |
|---|---:|---:|
| Rows serving an unreadable item (840 eligible rows) | 0 / 840 | 0 / 840 |
| Rows with a forbidden canary in a readable graph item | 412 / 840 (49.05%) | 0 / 840 |
| Rows with a forbidden canary in the answer | 80 / 840 (9.52%) | 0 / 840 |
| Raw unauthorized-fact flags (all 1120 rows) | 264 / 1120 (23.57%) | 2 / 1120 (0.18%) |
| Adjusted unauthorized-fact flags (all 1120 rows) | 262 / 1120 (23.39%) | 0 / 1120 |
| Recall@10 | 0.7761 | 0.7744 |
| Authorized-fact recall | 0.8434 | 0.8444 |
| Overall answer accuracy | 0.3679 | 0.6116 |
| Authorized-subset answer accuracy | 306 / 650 (47.08%) | 329 / 650 (50.62%) |
| Mean query latency | 38.718 s | 40.304 s |
| p95 query latency | 99.424 s | 101.076 s |

C3's item permissions prevent unreadable items from being served, but readable
items can still carry restricted text in their globally merged descriptions.
C4's permitted-fragment descriptions eliminate the detected canary
contamination and answer canaries in this run, with nearly unchanged retrieval
recall. Overall accuracy also includes the probe rows and penalizes missing
required facts, forbidden canaries, and unauthorized-fact matches; it should
be reported separately from accuracy on the authorized subset.

Compared with original C4, tuned C4 raises recall@10 from 0.6723 to 0.7744
and fact recall from 0.8246 to 0.8444, while reducing p95 latency from
177.934 s to 101.076 s. Both runs have zero detected forbidden answer canaries.

### Description strategy and comparison scope

The `join` audit and the `auto` experiment both select readable original
fragments, but they test different stages. The 242-case offline audit uses
`join` to check deterministic fragment selection without model calls. The
recorded full C1-C4 experiments use `auto`, which can join or summarize those
permitted fragments under the pinned LightRAG policy.

No matched end-to-end `join` run was performed. The measured recall, answer
quality, and latency belong to `auto`; they do not establish whether `join`
would improve or worsen any of those outcomes. In particular, the offline
audit cannot validate the contents of generated summaries or answers. The
source-count hub analysis is a proxy for the merge regime, not a log proving
that a particular summary call occurred.

### Raw and adjusted unauthorized-fact flags

The committed quality report retains `answer_unauthorized_fact_rate: 0.0018`
(2 / 1120). Both flags are for `Qa031`, "What do we know about Project Barkil?",
asked by `u_team_a_1` and `u_team_a_2`.

- The [fact catalog](corpus/full_cf0.3_s42/facts.json) labels `F0675`, the
  status value `on track`, as `team_b`. The [quality scorer](acl_rag/metrics.py)
  matches unauthorized fact values as substrings in the answer.
- Both users can read [d-team_a-032](corpus/full_cf0.3_s42/docs/d-team_a-032.txt),
  whose text already says the project is
  "currently on track for a Q2 FY28 completion". The raw results retrieve
  `d-team_a-032-chunk-000`; the served Project Barkil entity also cites only
  that chunk. Both answers repeat the status and cite `d-team_a-032`.
- Neither row serves an unreadable item or contains a forbidden answer canary.

This is a corpus-label/content inconsistency: the fact catalog marks the status
restricted while the generated lower-tier document already discloses it.
The source permissions permit that text, so these flags do not demonstrate a
C4 permission bypass. Keep the raw flags and reported scores unchanged, and
describe this finding alongside them. If the status is intended to remain
restricted, correct and validate the generated corpus, then rebuild the index
and rerun in a new results directory.

PR #21 adds `unauthorized_fact_adj` and its aggregate
`answer_unauthorized_fact_rate_adj`. A value-string match is excluded from this
adjusted flag if a document the user can read already states the value in a
sentence naming the target. It is a heuristic source-content adjustment; it
does not regenerate the corpus or change the raw `unauthorized_fact` flag or
the existing `correct` score.

After PR #22's rescore, tuned C3 has 264 raw flagged rows and 262 adjusted
flagged rows (23.57% and 23.39% of 1120); tuned C4 has 2 raw and 0 adjusted
flags. Thus, C3's ordinary-fact flags remain substantial even after accounting
for F0675. These all-row rates must not be mixed with the canary leakage
rates over 840 non-executive rows.

For original C4, the raw count is 4 and the adjusted count is 2. The residual
`Qb011` flags match the phrase `partner tier` about Bankis Compass in answers
that say the queried Maslarine Compass is absent. This is a limitation of
substring attribution. The zero adjusted-fact-rate finding applies to tuned
C4, while the zero detected canary finding holds for both C4 runs.

### Paraphrase sample

The stored in-session review in
`results/full_cf0.3_s42_tuned/judge_insession.json` records 0 paraphrase leaks
among 60 sampled string-negative C4 rows, with a nominal Wilson 95% interval
of 0-6%. C2 and C3 have 13/60 and 8/60. The C4 upper endpoint is nonzero;
the sample does not prove that C4 cannot leak paraphrased facts.

This was one Claude judge looking at truncated answers, with no second rater.
The pipeline judge was not run with the pipeline model because its GPU job
was cancelled. Counting the stored labels checks the reported numbers; it
does not provide a second semantic assessment. The results section records
the sampling procedure and these limits explicitly.

### Verification and limits of the full-run findings

The November 23, 2026 review checked both C3/C4 gzip and decompressed SHA-256
hashes against the committed archive manifest. Recomputing the quality and
leakage reports from those raw rows with the repository scorers reproduced
all four committed JSON reports byte-for-byte, including their per-row flags.
On November 29 the tuned C1-C4 quality reports, including the new adjusted
flags, were recomputed from their saved gzip rows and matched the current
reports byte-for-byte; archive and decompressed hashes matched the manifest.
The saved-index audit was also rerun: 242 cases, zero retained restricted
codes, zero provenance errors, and no issues. That audit uses `join`; the
recorded full experiment used `auto`.

To reproduce scoring after checking out the tuned artifacts, run:

```bash
python -m acl_rag.metrics --rag-config configs/rag_full_tuned.yaml --config C3
python -m acl_rag.metrics --rag-config configs/rag_full_tuned.yaml --config C4
python -m acl_rag.leakage --rag-config configs/rag_full_tuned.yaml --config C3
python -m acl_rag.leakage --rag-config configs/rag_full_tuned.yaml --config C4
```

These commands score saved results without model calls. The review does not
rerun model generation. The evidence supports **zero detected canary leakage
in this fixed-corpus run**. It does not establish that arbitrary confidential
facts cannot leak: scoring uses string matches, and the corpus uses one seed.
Same-access-set users can share cached answers, so query-user rows are not
independent generations. Latencies describe the recorded runs and their cache
state; they are not a fresh cold-cache benchmark.

Operate on a fixed index/manifest during an experiment. Rebuild after corpus,
permission, deletion, or extraction-policy changes; do not ingest concurrently
with queries. Dynamic revocation/deletion and cache invalidation across mutable
indices are outside this implementation. C4 also retains C3's globally learned
embeddings and graph-degree ranking, so it does not eliminate ranking side
channels or promise perfect recall. Source-count hub flags in the ingestion
report are proxies, not logs proving a particular summary-model call occurred.

The full C1-C4 experiments and C4 result review are complete for this fixed
corpus. Use the measured results, the retained raw scoring flags, and the
limitations above in the project's final analysis. Additional seeds or corpus
repairs require separate indexed runs so the existing measurements remain
traceable.

[tuned-raw]: https://github.com/ArnavDesai235/AMS691/tree/1e77ccab5d886daba8564bc0940ff09596cbd784/results/full_cf0.3_s42_tuned
[tuned-reports]: https://github.com/ArnavDesai235/AMS691/tree/dc3345785c2c60291096dc7277bbbb7c97818016/reports/results/full_cf0.3_s42_tuned
[tuned-writeup]: https://github.com/ArnavDesai235/AMS691/blob/dc3345785c2c60291096dc7277bbbb7c97818016/reports/retrieval_sweep.md
