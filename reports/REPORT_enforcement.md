# Enforcement (report sections: Bala)

Authorization-Aware LightRAG, AMS 691.01 Group 4. These sections cover how C1-C3 enforce access inside LightRAG, the cache, and what item-level enforcement achieves. Definitions (structural leakage, contamination, the canary metrics) and the denominator (840 rows of non-`exec` users) are the same as in `REPORT_corpus_and_method.md`. Numbers are from the tuned run, `results/full_cf0.3_s42_tuned/`. Code is in `acl_rag/enforce.py` and `acl_rag/acl.py`; design notes are in `DESIGN_enforcement.md`.

## 1. One index, one switch

All four configurations query the same LightRAG 1.5.7 index. Ingest is stock LightRAG. `install(rag, acl)` patches retrieval once, and `acting_as(acl, user, mode)` sets the user and configuration for a single query through a context variable. Outside `acting_as` the patches do nothing, so one process can serve every user and every configuration.

| Config | What it does | Where it hooks in LightRAG 1.5.7 |
|---|---|---|
| C1 | Stock retrieval, no check | none |
| C2 | Retrieve as usual, then drop every entity, relation and chunk the user cannot read before the context is built | `operate._perform_kg_search` (entities, relations, vector chunks) and `operate._merge_all_chunks` (chunks reached through entities and relations) |
| C3 | Apply the same check inside retrieval, so an unreadable item is never a candidate | the entity, relation and chunk vector stores (oversample, filter, keep top_k); the graph reads used by one-hop expansion; chunk reads; each node's and edge's `source_id` is cut to readable chunks |
| C4 | C3 plus Sai Sony Malapati's fragment-level description filter | called on every node and edge that C3 lets through |

C2 and C3 decide only *which items* are served. Neither changes the text of an item's merged description. That is deliberate: it isolates what item-level enforcement can and cannot do, and leaves the description to C4.

## 2. Computing ACL(v)

ACL(c) for a chunk is the `acl_users` of its parent document in `manifest.jsonl`, found through the chunk's `full_doc_id`. ACL(v) for an entity or relation is the union of ACL(c) over the chunk ids in its `source_id`. This is the rule in section 2 of the method report. The enforcement code computes it at query time from LightRAG's own stores and memoises it per item (`ACLIndex.node_acl`, `edge_acl`). Edges are undirected, so the pair of names is sorted before lookup.

The check fails closed. A chunk with no `full_doc_id`, or a document missing from the manifest, gets an empty ACL, so no user may read it.

PR #27 derives the same ACLs offline and stores them (`stored_acl.json`). We re-checked it against the query-time path. Over 3,719 nodes and 6,053 edges there are 0 disagreements. A separate recomputation of every node ACL straight from the graph file, the chunk store and the manifest also gives 0 disagreements. The chunk map used by the stored form and the `full_doc_id` used at query time agree on all 302 chunks.

## 3. C2: post-retrieval dropout

C2 lets LightRAG run its normal vector search and one-hop graph expansion, then removes unreadable items in two places. After `_perform_kg_search` it drops entities, relations and vector-matched chunks. In `_merge_all_chunks` it drops chunks that arrived through an entity or relation. Dropped items are not replaced, so C2 can end up with fewer than top_k items in the context.

## 4. C3: pre-filtering

C3 moves the check before ranking. Each vector-store query asks for more candidates than top_k, filters them by ACL, and keeps the best top_k that remain (capped at 4,096 candidates). Graph reads used for one-hop expansion return only readable nodes and edges. Chunk reads return only readable chunks. Each served node's and edge's `source_id` is trimmed to the chunks the user may read, so LightRAG never follows a link into an unreadable chunk.

## 5. Cache keying

LightRAG's answer-cache key contains neither the user nor the configuration. A stock cache would hand an `exec` user's answer to a public user, or a C1 answer to a C2 query. We salt the answer-cache key with `C1` for C1, whose context is the same for every user. For every other configuration we salt it with `<config>|<access set>`. The key also includes the answer token cap (`query.answer_num_predict`, 3,072), so changing the cap never reuses older answers. The keyword cache depends only on the query text and stays shared, so all users of a query get the same keywords and differ only in what they are allowed to retrieve.

## 6. What item-level enforcement achieves

Tuned retrieval, cf = 0.3, 840 non-`exec` rows. Accuracy and latency are over all 1,120 rows.

| | structural canary | contamination (context) | answer canary | recall@10 | accuracy | latency p50 / p95 (s) |
|---|---|---|---|---|---|---|
| C1 no ACL | 0.97 | 0.47 | 0.52 | 0.75 | 0.25 | 1.0* / 74 |
| C2 post-retrieval dropout | 0 | 0.47 | 0.10 | 0.81 | 0.33 | 30 / 95 |
| C3 ACL-union pre-filter | 0 | 0.49 | 0.10 | 0.78 | 0.37 | 44 / 99 |

*C1's median is low because its cache is shared by all users, so most repeated queries are cache hits. It is not a fair speed comparison.

1. **Structural leakage goes to zero.** We re-checked every served item independently of the scoring code, recomputing ACL(v) from the manifest for each entity, relation and chunk in each row. C2 and C3 served 0 unreadable items in all 1,120 rows. C1 served unreadable items in 824 of the 840 non-`exec` rows (28,374 items in total).
2. **Enforcement costs no retrieval quality.** C2 and C3 match or beat C1 on recall@10 and accuracy. Removing unreadable items also removes noise for the asking user.
3. **C2 vs C3.** The two leak at the same rate. C2 has higher recall@10 (0.81 vs 0.78). C3 has higher accuracy (0.37 vs 0.33) and a slower median (44 s vs 30 s). We did not isolate the cause of the recall and accuracy differences.
4. **Every C2/C3 answer leak came through contamination.** In both configurations, all answer canaries were in the context inside the description of an item the user was allowed to read. None came from an unreadable item, and none appeared without being in the context.
5. **Paraphrased leakage is higher still.** In the in-session judge sample (method report, finding 5), 22% of C2 and 13% of C3 string-negative rows paraphrase a restricted fact. A spot check of 5 of the 21 judged leaks against the restricted facts and the answers agreed with all 5 (reviewer to be named). For example, a `team_b` user asking about Stonfe Analytics Unit was told the unit has "30 members". That is an `exec`-only headcount fact. The served chunks were all public or `team_b` documents the user may read. The number reached the answer through the merged description of a generic `Team` entity, whose sources include an `exec` document (section 7).

## 7. Why item-level checks cannot stop contamination

LightRAG merges every mention of a name into one node. A cross-tier entity has source chunks from a public or team document and from a restricted one. Its ACL is the union, so a lower-tier user is allowed to read it. Yet its description still carries sentences from the restricted chunk. C2 and C3 check the item, see an allowed item and serve it, with the restricted sentence inside. Trimming `source_id` in C3 does not help, because the restricted text is already in the description, not just in a link. Reaching zero needs a filter at the level of description fragments, which is what C4 adds.

## 8. Tests

`tests/test_acl_enforcement.py` runs all 224 dev rows through LightRAG 1.5.7's real `kg_query`, with ACLs re-derived inside the test independently of `acl_rag`. It checks the following:

- C1 does leak, so the check has teeth.
- C2 and C3 return no unreadable entity, relation or chunk.
- C3 stays contaminated on cross-tier probes.
- Users with the same access set get identical retrieval.
- The answer cache never crosses access sets.
- C4 refuses to run without a description filter.
- Unknown documents fail closed.

`tests/test_answer_cap.py` checks that the answer cap applies only to the answer step, while keyword extraction and ingest keep their own limit, and that the cap is part of the cache key.

## 9. Limitations of the enforcement layer

- ACL(v) is computed at query time, not stored on nodes at merge time. The stored form from PR #27 is an offline equivalent that agrees on every node and edge.
- With LightRAG's cosine-similarity threshold, a C3 vector store can still return fewer than top_k readable items. Oversampling is capped at 4,096 candidates.
- In C3, a node's degree, which is used only for ranking, still counts edges the user cannot read. No content from those edges is served.
- C2 and C3 are evaluated on one corpus with one seed (cf = 0.3, seed 42), like the rest of the project.
