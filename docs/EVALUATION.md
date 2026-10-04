# Evaluation

## Update Dashboard Checks

- Every displayed item has a publication time and canonical URL.
- Window queries exclude out-of-range releases.
- Tool, category, and source facets match stored metadata.
- Recollection does not duplicate unchanged entries.
- Ranking is deterministic for the same database snapshot.

## Retrieval Checks

- Retrieved chunks fall inside the requested publication range.
- Retrieved tools and categories respect active filters.
- Exact release terms are recoverable through keyword or hybrid search.
- Several results do not merely repeat chunks from one release when alternatives exist.

## Answer Checks

- Factual claims cite retrieved evidence.
- Returned citations are actually referenced in the answer.
- Unknown citation IDs produce warnings.
- The answer identifies insufficient evidence rather than using ungrounded model knowledge.
- Statements about recency are supported by publication dates in context.

## Retrieval Results

Search is scored against the golden set (`backend/data/golden/`) on a frozen corpus snapshot
(`backend/data/snapshots/`), with `backend/scripts/evaluation/evaluate_retrieval.py`. Each
question is searched the way the Ask box searches it: its time window (this week, this month,
all time) measured back from the snapshot date. Scores are per article, top 6 results.

- **nDCG@6** (headline): are the most important articles near the top? 1.0 = best possible order.
- **Recall@6**: share of the relevant articles that reach the top 6.
- **MRR**: how high the first relevant article ranks.
- **p**: paired t-test on nDCG against the row being compared; with ~40 questions only clear
  differences reach p < 0.05.

Golden set `questions_2026-10-03` (39 questions: 24 what's-new, 10 problem, 5 lookup), snapshot
corpus_hash `3822c7c6`. Judgments are by Claude. Spot-check: the 5 lowest-scoring questions were reviewed by a
human (no changes), 5 random ones re-checked by Claude (one question gained two partly-relevant
articles); the remaining 29 are drafts. Scores after the spot-check moved by at most 0.01.

| Date | Commit | Config | nDCG@6 | Recall@6 | MRR | Notes |
|---|---|---|---|---|---|---|
| 2026-10-03 | `a5c76b5` | hybrid (0.60 vector + 0.25 keyword + 0.15 recency), app default | 0.59 | 0.48 | 0.85 | Baseline |
| 2026-10-03 | `a5c76b5` | vector only | 0.65 | 0.54 | 0.90 | Better than hybrid, p < 0.05 |
| 2026-10-03 | `a5c76b5` | keyword only (in-Python term matching) | 0.51 | 0.45 | 0.73 | |
| 2026-10-03 | experiment | hybrid, recency weight 0 | 0.63 | 0.53 | 0.89 | All-time questions 0.62 → 0.72; week and month unchanged |
| 2026-10-03 | experiment | hybrid, time words ("this month", "this week") removed from the query | 0.60 | 0.51 | 0.85 | Month questions 0.52 → 0.56; no effect on vector search |
| 2026-10-03 | experiment | hybrid, both of the above | 0.65 | 0.55 | 0.89 | Better than baseline, p < 0.05; ties vector only |
| 2026-10-03 | `082d48f` | hybrid without recency (0.60 vector + 0.25 keyword), new app default | 0.62 | 0.52 | 0.89 | Recency removed from ranking |
| 2026-10-03 | experiment | keyword only, Postgres full-text search (any word, `ts_rank_cd`) | 0.40 | | | Hybrid with it: 0.62, same as the old scorer |
| 2026-10-03 | experiment | keyword only, BM25 (title + content) | 0.48 | | | Hybrid with it: 0.65; not adopted |
| 2026-10-03 | `4c5f0f7` | keyword only, Postgres full-text search, title weight A, content weight D | 0.43 | 0.40 | 0.62 | Stored `search_vector` column: 9 ms per query vs ~550 ms computing vectors per query |
| 2026-10-03 | `4c5f0f7` | hybrid with title-weighted full-text search | 0.65 | 0.54 | 0.89 | Ties vector only (0.65) |
| 2026-10-03 | experiment | hybrid, RRF (k=60), vector and keyword equal | 0.65 | 0.55 | 0.89 | Week 0.60 → 0.63; problem questions 0.63 → 0.60 |
| 2026-10-03 | experiment | hybrid, RRF, vector rank weighted 2× / 3× | 0.66 / 0.66 | 0.56 / 0.55 | 0.90 / 0.90 | |
| 2026-10-03 | `c249d84` | hybrid, RRF, vector rank weighted 1.5× | 0.67 | 0.56 | 0.91 | Best of the sweep; not significant vs weighted sum or vector only |
| 2026-10-03 | `4c982ea` | hybrid, 1 chunk per article (was 2) | 0.72 | 0.64 | 0.91 | Better than 2 per article, p < 0.001 (16 questions up, 0 down); vector 0.69, keyword 0.49 |
| 2026-10-03 | experiment | hybrid + LLM reranker, prompt caps roundups at grade 1 | 0.77 | 0.69 | 0.91 | Demoted a relevant roundup (q12) yet promoted one elsewhere (q23) |
| 2026-10-03 | `c5e11f2` | hybrid + LLM reranker (gpt-4.1-mini grades the top 30 articles 0–3), new app default | 0.78 | 0.69 | 0.93 | Better than without, p < 0.05; 2 runs: 0.780, 0.777. ~1.7 s and ~5.3k tokens per search |
| 2026-10-03 | experiment | reranked hybrid, time words removed from the query | 0.80 | 0.70 | 0.94 | Not significant; without the reranker it hurts (0.72 → 0.71). Not adopted, experiment removed |

**Findings from the baseline**
- Lookups are easy for every mode (nDCG 0.88–0.97). Broad what's-new and problem questions are
  where search is weak (0.49–0.62).
- Vector and keyword search win on different questions (vector best on 16, keyword on 8), but the
  hybrid score mix scores below both on 7 questions: the fusion is the weak link (steps 7c, 7d).
- Roundup posts act as hubs: "New in LangSmith: Engine v2…" is returned for 12 of 39 questions and
  relevant for 3.
- Six chunks with at most two per article show only 4.2 articles on average; 47 of 105 "answers
  it" articles never appear.

**Findings from the recency and time-word experiments**
- Recency only hurts: inside a week or month window every article is recent, and over all time it
  ranks recent off-topic posts above older answers (e.g. q34, databases).
- Time words in the query hurt only the keyword side, which matched "month" and "week" literally
  and favored roundup posts.

**Findings from the keyword-search experiments**
- The old in-Python scorer did best on its own (0.51), but every keyword component gives hybrid
  0.62–0.66: none beats vector search alone by a meaningful margin.
- Weighting title words lifts both keyword only (0.40 → 0.43) and hybrid (0.62 → 0.65), mostly by
  reordering: every article it moved into the keyword top 6 has a title matching the question, and
  31% of them are relevant vs 17% of those pushed out (hybrid: 45% vs 25%). Recall barely moves,
  4 relevant articles without a matching title dropped out, and per question it is up 14 / down 11
  (keyword), so the gain is modest.
- The keyword side is not the bottleneck; the weighted-sum fusion is (step 7d, RRF).

**Findings from the fusion experiments (RRF)**
- The weighted sum let the keyword side set the order: vector similarities differ by ~0.12 across
  a question's 30 candidates, normalized keyword scores by ~0.43, so 0.25 × keyword moved ranks
  more than 0.60 × vector. RRF uses ranks, which are on the same scale.
- Equal-weight RRF only ties (0.65): on problem questions, where keyword search is weak, chunks
  found by both lists push out good vector-only results. Weighting vector rank 1.5× recovers them.
- Every fusion scores 0.65–0.67, none significantly apart: how the lists are merged barely
  matters. The limit is what the lists hold and the ~4.2 distinct articles in the top 6.

**Findings from one chunk per article**
- Six results now show six articles instead of ~4.2, so more relevant articles reach the top 6:
  recall 0.56 → 0.64. No question got worse.
- With article slots no longer wasted, hybrid pulls ahead of vector only (0.72 vs 0.69), most on
  problem (0.71 vs 0.63) and all-time questions (0.79 vs 0.73).
- Not measured: the answer model now sees one chunk per article instead of up to two.

**Findings from the reranker**
- 75% of relevant articles are already in the ~19-article candidate pool but only 54% reach the top
  6; the reranker reorders that pool, it cannot find new articles.
- It fixes topic-match-without-intent cases (q06 business use of agents 0.26 → 0.43, q33 agents
  verifying their work 0.25 → 0.42). It barely reduces roundup posts (in the top 6 for 13 → 10
  questions); a prompt rule against roundups hurt where the roundup was relevant.
- Some questions drop (q12, q23, q05, q08): coarse 0–3 grades leave many ties, and an off-topic
  post sometimes gets promoted.
- Caveat: the golden set was judged by an LLM (Claude) and the reranker is an LLM (gpt-4.1-mini);
  a shared view of relevance may inflate the gain.
