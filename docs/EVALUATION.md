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

## Answer Results

The Ask flow is scored on the same golden set with `backend/scripts/evaluation/evaluate_answers.py`.
Each question is asked the way the frontend asks it (top 8, min similarity 0.3, 500 completion
tokens) within its time window. `--rejudge` re-scores a saved run without asking again.

- **Key in context**: share of grade-2 articles that reach the answer model (at most 8 can).
- **Key cited**: of the grade-2 articles it was given, the share the answer cites.
- **Citation precision**: share of cited articles the golden set marks relevant (1 or 2).
- **Grounded**: share of the answer's claims supported by the passages they cite (partial = 0.5),
  judged by DeepSeek V3.2, a different model family from the answerer (gpt-4.1-mini).
- **Helpful (1–5)**: does it answer the question, given the key articles' stored summaries and
  the question's period; same judge.

Judge reliability (spot-check of 7 answers, 2026-10-04): within one grade of a human-style read on
most, but noisy. Judging the same answers twice changed the helpfulness grade on 10 of 39 questions
(means 4.54 vs 4.44); groundedness means moved 0.01. Use helpfulness only as an average and only
for changes above ~0.2; the citation metrics are deterministic.

| Date | Commit | Config | Helpful | Grounded | Key in context | Key cited | Citation precision | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-10-04 | (this commit) | app default (reranked hybrid, 3,500 context tokens ≈ 5 passages) | 4.4–4.5 | 0.94–0.95 | 0.81 | 0.94 | 0.71 | Baseline; ~5 s per answer |
| 2026-10-04 | experiment | context budget 6,000 tokens (all 8 passages) | 4.46 | 0.96 | 0.85 | 0.91 | 0.68 | Same share of key articles cited overall (0.77 vs 0.76); answer cost ×2.4. Not adopted |

**Findings from the answer baseline**
- Answers stick to their sources (94% of claims supported) and use what they are given: a key
  article in the context is cited 94% of the time. The answer step is not the bottleneck.
- The gap is retrieval: 19% of key articles never reach the answer model. Hub articles take
  context slots (q24: two roundups and two Bedrock region posts; the GPT-6.1 Sol release it
  needed was not in the top 8).
- 29% of citations go to articles the golden set does not mark relevant: padding or golden-set
  gaps, not yet checked.
- Not measured: whether the app admits when it does not know (no unanswerable questions yet).

**Unanswerable questions (2026-10-05, ad hoc, read by hand).** Five questions the corpus cannot
answer, asked through the Ask flow with the frontend's settings:

| Question | Kind | Result |
|---|---|---|
| Price per million input tokens for GPT-6.1 Sol on Bedrock? | exact number not in the article | ✅ Says the price is not provided |
| What's new this week for voice agents and speech-to-speech? | nothing in the window | ✅ Says nothing covers it, but pads with 5 irrelevant articles |
| Best recipe for kimchi fried rice? | off topic | ✅ Skipped by the similarity threshold (technical message) |
| What did OpenAI announce at DevDay? | event barely covered | ⚠️ Grounded in a 2023 post about DevDay, but never says it is from 2023 |
| What's new in Gemini 4 for building agents? | product not in the corpus | ❌ Attributes LangChain's Managed Deep Agents 0.8 to "Gemini 4" |

The answer prompt refuses well when a *metric* is missing, but substitutes a related article when
the question names a product or event the context never mentions. The app's phrase-based
insufficient-evidence check also missed the voice-agents refusal. Both point to step 8a
(structured answers with an `insufficient_evidence` flag and a rule for unnamed subjects).
