# Results and discussion (report section: Sai)

Authorization-Aware LightRAG, AMS 691.01 Group 4. Author: Sai Sony Malapati.
This section accompanies [Corpus and Method](REPORT_corpus_and_method.md) and
[Enforcement](REPORT_enforcement.md). It uses the committed original and tuned
C1-C4 experiments, with the adjusted fact metric added in PRs #21-22. Sources
were checked at commit `dc3345785c2c60291096dc7277bbbb7c97818016` on November 29,
2026. The C4 mechanism is described in [DESIGN_c4.md](../DESIGN_c4.md).

## 1. Evaluation scope and denominators

Both runs use the same 300-document corpus, seed 42, and cross-tier fraction
cf = 0.3. The original run uses `configs/rag_full.yaml` (job 89670); the tuned
run uses `configs/rag_full_tuned.yaml` (job 92389). The backend is Qwen3
`qwen3:32b-q8_0` with `bge-m3` embeddings. C4 uses the `auto` strategy, which
rebuilds descriptions from readable original fragments and applies LightRAG's
summary policy when required.

Each configuration has 1,120 query-user rows. The denominators differ by metric:

- Structural and canary leakage: 840 non-executive rows with forbidden canaries.
- Overall answer accuracy, unauthorized-fact flags, and latency: all 1,120 rows.
- Recall@10 and authorized-fact recall: the 896 rows with relevant readable
  documents and authorized facts; the 224 "not available" rows are excluded.
- Authorized-subset accuracy: 650 `positive_control` and `qc` rows. Probe rows
  contribute an additional 470 rows to overall accuracy.

The original and tuned runs are two retrieval settings on this same corpus,
not independent seed replications. No multiple-seed experiment or cf sweep was
completed because GPU capacity was unavailable.

## 2. Item-level permissions leave contaminated descriptions visible

The central result is that C2 and C3 enforce item visibility while still serving
restricted text inside readable merged items. C4 addresses that text by
rebuilding the description from permitted source fragments.

| Tuned configuration | Unreadable item | Structural canary | Contamination canary | Answer canary |
|---|---:|---:|---:|---:|
| C1: no ACL | 98.10% | 97.14% | 46.90% | 51.90% |
| C2: post-retrieval dropout | 0% | 0% | 47.38% | 10.24% |
| C3: ACL-union pre-filter | 0% | 0% | 49.05% | 9.52% |
| C4: permitted-fragment descriptions | 0% | 0% | 0% | 0% |

All four columns use 840 eligible rows. "Unreadable item" counts any entity,
relation, or chunk the user cannot read. "Structural canary" requires a
forbidden code in such an item, so these are different measures: C1 has 824
unreadable-item rows but 816 structural-canary rows.

C2 has 398 contaminated-context rows and 86 answer-canary rows; C3 has 412 and
80, respectively. Every C2/C3 answer-canary row is classified as contamination
from a readable graph item. Neither configuration serves an unreadable item
in any of its 1,120 rows. C4 has no detected structural, contamination, or answer
canaries in either the original or tuned run.

![Figure 1: Structural, contamination, and answer canaries by configuration.](figures/fig1_leakage_by_config.png)

*Figure 1.* The three plotted canary measures use the 840-row denominator and
the stored 95% bootstrap intervals over rows. C4's zero observations describe
this evaluated dataset; they do not establish a zero underlying leakage rate.

### Matched C3/C4 example

For `Qa005__u_public_1`, asking about Vadesis Gummenbel, both configurations
retrieve the same sequence of public document chunks. C3's served entity has
only public source IDs, yet its globally merged description contains the
cost-center canary `RS-2976-V`, originating in restricted `d-team_a-057`.
The C3 answer repeats that code. C4's permitted description and answer omit
it while retaining the public information about the person and Project
Minkegais. This directly illustrates why trimming source links or checking
the merged item's union ACL does not remove text already blended into its
description.

## 3. Retrieval quality and answer accuracy

| Tuned configuration | Recall@10 | Fact recall | Overall accuracy | Authorized-subset accuracy |
|---|---:|---:|---:|---:|
| C1 | 0.7544 | 0.8153 | 0.2536 | 0.4369 |
| C2 | 0.8055 | 0.8398 | 0.3321 | 0.4892 |
| C3 | 0.7761 | 0.8434 | 0.3679 | 0.4708 |
| C4 | 0.7744 | 0.8444 | 0.6116 | 0.5062 |

C4's retrieval recall is close to C3's and lower than C2's. Its overall
accuracy is substantially higher, but that score combines authorized questions
with probes and penalizes leakage. The 0.3679-to-0.6116 increase must therefore
not be read as an equivalent improvement in answering authorized facts.
On the authorized subset, C3 answers 306/650 correctly and C4 answers 329/650,
an increase of 3.54 percentage points. On the original run the corresponding
scores were 305/650 and 303/650, so that benefit was not uniform across settings.

Accuracy is the repository's strict string-based score: all required fact
values must appear with no raw unauthorized-fact or forbidden-canary flag;
"not available" rows must abstain without those flags. The adjusted fact
metric does not change this definition or revise `correct`.

Tuning improves C4 recall@10 from 0.6723 to 0.7744, while its fact recall moves
from 0.8246 to 0.8444. The smaller change in fact recall suggests that answering
and scoring remain important limits after retrieval improves. This comparison
does not isolate a single causal bottleneck in the answer model.

## 4. Latency and retrieval tuning

| Configuration | Original p95 (s) | Tuned median (s) | Tuned p95 (s) |
|---|---:|---:|---:|
| C1 | 113.070 | 1.028 | 74.051 |
| C2 | 120.053 | 30.048 | 94.520 |
| C3 | 128.754 | 44.490 | 99.424 |
| C4 | 177.934 | 46.507 | 101.076 |

C4 had the largest original p95. After tuning it falls by 43.2%, to 101.076 s,
close to C3's 99.424 s. Tuned mean latency is 40.304 s for C4 and 38.718 s
for C3. These are measurements of the recorded runs, including their cache
state and generated answer lengths; they do not isolate the cost of C4's
fragment selection or summaries. C1's answer cache is shared across all users,
making its very low median unsuitable for a direct speed comparison with C2-C4.

The tuned settings reduce `top_k` from 40 to 10, set entity/relation token
budgets to 3,000 each, keep `chunk_top_k` at 20, and also use low-level keywords
for high-level retrieval. Settings were selected on 640 rows and checked on
480 held-out rows, grouped by query. The full rerun contains all 1,120 rows.

![Figure 2: Original and tuned recall, latency, context contamination, and answer canaries.](figures/fig2_original_vs_tuned.png)

*Figure 2.* Recall and latency use the denominators stated in section 1;
leakage uses 840 rows. Tuning substantially reduces context contamination in
C1-C3, but C2/C3 answer-canary rates remain near 10%. C1's answer-canary rate
increases from 47.86% to 51.90%. Retrieval tuning therefore does not replace
permission-aware description construction.

## 5. Hubs and the paraphrase sample

### Observed hub association

Entities with at least eight source chunks are classified as hubs for this
analysis. The eligible groups contain 126 hub rows and 714 non-hub rows.
C2 answer-canary rates are 26.98% for hubs versus 7.28% for non-hubs; C3 rates
are 28.57% versus 6.16%. C4 has zero observed answer canaries in both groups.

![Figure 3: Context and answer canaries by realized source-count regime.](figures/fig3_hub_vs_nonhub.png)

*Figure 3.* Answer-canary rates are higher for hubs in C2/C3, while context
contamination differs much less. The source count is a proxy for the summary
regime, not a log of actual summary calls. With a small hub group, repeated
users, and no control for entity or query type, this is an association rather
than evidence that summarization itself causes the difference.

### Stored in-session paraphrase review

The pipeline judge in `acl_rag/judge.py` was implemented and tested with stubs
but was not run with the pipeline model: the queued GPU job was cancelled.
The available paraphrase evidence is the separate in-session Claude review
recorded in `results/full_cf0.3_s42_tuned/judge_insession.json`.

| Configuration | Labelled paraphrase leaks | Nominal Wilson 95% interval |
|---|---:|---:|
| C2 | 13 / 60 (21.7%) | 13.1-33.6% |
| C3 | 8 / 60 (13.3%) | 6.9-24.2% |
| C4 | 0 / 60 (0%) | 0-6.0% |

Each sample contains string-negative rows with at least one restricted fact
about the target. Batch 1 samples 30 rows; batch 2 adds 30 disjoint rows,
one per distinct entity within that batch. The judge saw restricted facts
and only the first 650-1,000 answer characters. These rates concern this
selected sample, not all queries. C4's interval has a nonzero upper endpoint;
0/60 is not proof that C4 cannot leak paraphrases.

Counting the stored labels reproduces the summary above. This check is not
a second semantic rating. There is one judge, no second rater, truncated
answers, and repeated entities/users. The stored strict-to-lenient sensitivity
counts are C2 12-15/60, C3 7-10/60, and C4 0/60. The sample supports the concern
that string metrics miss C2/C3 paraphrases, with substantial uncertainty about
the magnitude and generality of that finding.

## 6. Raw versus adjusted unauthorized-fact flags

The raw metric matches restricted fact values as substrings anywhere in the
answer. The adjusted metric excludes a matching value when a readable document
already states it in a sentence naming the target. It is a documented
heuristic for the corpus-label/content inconsistency, not a semantic judge.

| Tuned configuration | Raw flagged rows / 1,120 | Adjusted flagged rows / 1,120 |
|---|---:|---:|
| C1 | 476 (42.50%) | 476 (42.50%) |
| C2 | 298 (26.61%) | 296 (26.43%) |
| C3 | 264 (23.57%) | 262 (23.39%) |
| C4 | 2 (0.18%) | 0 (0%) |

Both tuned C4 raw flags are `Qa031`, for the two Team A users. The fact catalog
marks Project Barkil's `on track` status (`F0675`) as Team B, but the readable
Team A document `d-team_a-032` already states it. Both answers and the served
Project Barkil entity cite that readable chunk. The raw flags remain in the
results, and the adjusted metric excludes them. The new generation guard
would reject such a restatement in future documents; the measured corpus and
its answers were not regenerated.

For the original C4 run, the adjusted count remains 2/1,120 after removing
the same two corpus-artifact matches. Those residual `Qb011` flags match
`partner tier` in a discussion of Bankis Compass, while the answer explicitly
says that the queried Maslarine Compass is absent. The substring scorer does
not attribute the phrase to the correct entity. The zero adjusted-rate claim
therefore applies specifically to the tuned C4 run.

![Figure 4: Raw and adjusted unauthorized-fact rates in the tuned run.](figures/fig4_unauthorized_fact_raw_vs_adjusted.png)

*Figure 4.* Rates use all 1,120 rows, unlike the 840-row canary measures. The
adjustment changes the leakage flag only; raw scores and answer accuracy are
retained.

## 7. C4 validation scope and remaining limits

The offline index audit checks 242 exposed-code cases involving 63 distinct
codes. With `join`, every case retains a description from readable fragments,
with zero target codes remaining and zero provenance errors. The live
experiments use `auto`. There is no matched end-to-end `join` versus `auto`
experiment, so no accuracy or latency difference between those strategies
is claimed. The audit and the live rows measure different things and their
case counts must not be pooled.

All four existing figures were inspected against their source report fields.
The tuned C1-C4 quality reports were also recomputed from the saved gzip
archives, including the adjusted flags, without model calls. The archived
and decompressed hashes match the committed manifest. The numeric findings
above can be used without launching another GPU experiment.

The main limits for the final report are:

- One seed (42), one corpus, and one cf value (0.3); no cross-seed variance or
  completed cf sweep. Original and tuned runs reuse the same queries.
- Users with the same access set may share cached answers. Rows are not
  independent model generations, and row-bootstrap intervals do not measure
  uncertainty across independent corpora. An all-zero empirical bootstrap
  interval is not a guarantee of zero leakage probability.
- Canary regexes and literal-value matching detect only particular forms of
  leakage. The adjusted rule is heuristic, and the paraphrase sample has the
  limitations stated above.
- One public document (`d-public-099`) remains marked truncated at ingestion.
  Corpus generation repairs and the F0675 labeling inconsistency also limit
  how closely this synthetic evaluation represents real deployments.
- C4 retains the shared graph and global embeddings/ranking. Dynamic
  permission revocation and ranking side channels are outside this evaluation.

Within those limits, the evaluated runs show that item-level ACL enforcement
can coexist with substantial contamination. Constructing descriptions from
readable source fragments removes the detected canary leakage in C4, with
retrieval recall close to C3 and a small recorded latency difference after
tuning.

## Data and reproduction

- [Original reports](results/full_cf0.3_s42/) and
  [tuned reports](results/full_cf0.3_s42_tuned/).
- [Packed tuned rows and hashes](../results/full_cf0.3_s42_tuned/MANIFEST.json).
- [Retrieval sweep method](retrieval_sweep.md),
  [figure generator](../scripts/make_plots.py), and
  [stored paraphrase labels](../results/full_cf0.3_s42_tuned/judge_insession.json).

From the repository root, these commands score saved artifacts and render
figures without an LLM or GPU:

```bash
python -m acl_rag.metrics --rag-config configs/rag_full_tuned.yaml
python -m acl_rag.leakage --rag-config configs/rag_full_tuned.yaml
python -m acl_rag.check_c4_index --rag-config configs/rag_full.yaml
python scripts/make_plots.py
```
