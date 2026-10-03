"""Score search against the golden set: recall, nDCG and MRR per window and question type.

Run from backend/:  .venv/bin/python -m scripts.evaluation.evaluate_retrieval [--configs hybrid vector ...]
Each question is searched the way the app's Ask box searches it: the question's time window,
measured back from the snapshot date. Results are scored per article (a document's chunks
count once, at its best rank). Reports go to data/eval/runs/ (gitignored).
"""

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from ranx import Qrels, Run, compare, evaluate
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.db.models import Document
from app.db.session import SessionLocal
from app.schemas.search import SearchRequest
from app.serving.search import SearchService
from scripts.evaluation.freeze_snapshot import corpus_hash, document_record

BACKEND = Path(__file__).resolve().parents[2]
RUNS_DIR = BACKEND / "data" / "eval" / "runs"
REPORT_TEMPLATE = Path(__file__).with_name("retrieval_report.html")
WINDOW_DAYS = {"week": 7, "month": 30}
TOP_K = 6
METRICS = [f"recall@{TOP_K}", f"ndcg@{TOP_K}", "mrr"]

# Search configurations to compare; the first one listed is the baseline.
CONFIGS = {
    "hybrid": {"mode": "hybrid"},
    "vector": {"mode": "vector"},
    "keyword": {"mode": "keyword"},
    "hybrid-no-recency": {"mode": "hybrid", "recency_weight": 0.0},
    "hybrid-no-time-words": {"mode": "hybrid", "strip_time_words": True},
    "hybrid-no-recency-no-time-words": {"mode": "hybrid", "recency_weight": 0.0, "strip_time_words": True},
    "vector-no-time-words": {"mode": "vector", "strip_time_words": True},
}
# The window filter already scopes the dates, so these words only add noise to the search text.
TIME_WORDS = re.compile(
    r"\b(?:(?:this|last|past) (?:week|month|year)(?:'s)?|today|lately|recently|currently)\b,?", re.I
)


def strip_time_words(question: str) -> str:
    return re.sub(r"\s+([?.,])", r"\1", " ".join(TIME_WORDS.sub("", question).split()))


def check_snapshot(expected_hash: str) -> None:
    """Refuse to score a database that differs from the snapshot the judgments were made on."""
    with SessionLocal() as db:
        documents = db.scalars(select(Document).options(selectinload(Document.chunks)).order_by(Document.id)).all()
        actual = corpus_hash([document_record(document) for document in documents])
    if actual != expected_hash:
        raise SystemExit(f"Database corpus_hash {actual[:12]} does not match the golden set's {expected_hash[:12]}")


def search_articles(service: SearchService, question: dict, config: dict, as_of: datetime) -> list[str]:
    days = WINDOW_DAYS.get(question["window"])
    query = question["question"]
    if config.get("strip_time_words"):
        query = strip_time_words(query)
    response = service.search(
        SearchRequest(
            query=query,
            top_k=TOP_K,
            search_mode=config["mode"],
            # The golden set judged core and contextual articles alike.
            include_contextual=True,
            published_after=as_of - timedelta(days=days) if days else None,
            published_before=as_of,
        )
    )
    return list(dict.fromkeys(result.document_id for result in response.results))


def subset(qrels_dict: dict, run_dict: dict, ids: set[str]) -> tuple[Qrels, Run]:
    return (
        Qrels({q: r for q, r in qrels_dict.items() if q in ids}),
        Run({q: r for q, r in run_dict.items() if q in ids}),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golden", type=Path, default=BACKEND / "data" / "golden" / "questions_2026-10-03.yml")
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=["hybrid", "vector", "keyword"])
    args = parser.parse_args()

    golden = yaml.safe_load(args.golden.read_text())
    check_snapshot(golden["corpus_hash"])
    as_of = datetime.fromisoformat(golden["as_of"].replace("Z", "+00:00"))
    questions = golden["questions"]
    qrels_dict = {q["id"]: {r["document_id"]: r["grade"] for r in q["relevant"]} for q in questions}

    runs: dict[str, dict] = {}
    returned: dict[str, dict[str, list[str]]] = {}
    with SessionLocal() as db:
        for mode in args.configs:
            config = CONFIGS[mode]
            service = SearchService(db, as_of=as_of, recency_weight=config.get("recency_weight", 0.15))
            returned[mode] = {q["id"]: search_articles(service, q, config, as_of) for q in questions}
            # ranx ranks by score; give each article a score that keeps its search order.
            runs[mode] = {
                qid: {doc_id: 1 / (rank + 1) for rank, doc_id in enumerate(doc_ids)} or {"none": 0.0}
                for qid, doc_ids in returned[mode].items()
            }

    groups = {"all questions": {q["id"] for q in questions}}
    for key in ("window", "type"):
        for value in dict.fromkeys(q[key] for q in questions):
            groups[f"{key}={value}"] = {q["id"] for q in questions if q[key] == value}

    report = {"golden": args.golden.name, "as_of": golden["as_of"], "top_k": TOP_K, "scores": {}}
    print(f"\nRetrieval baseline · {len(questions)} questions · top {TOP_K} · as of {golden['as_of'][:10]}\n")
    print(f"{'group':22} {'n':>3}  " + "  ".join(f"{mode:>24}" for mode in args.configs))
    print(f"{'':22} {'':>3}  " + "  ".join(f"{'recall  nDCG   MRR':>24}" for _ in args.configs))
    for name, ids in groups.items():
        row = []
        for mode in args.configs:
            scores = evaluate(*subset(qrels_dict, runs[mode], ids), METRICS)
            report["scores"].setdefault(mode, {})[name] = scores
            row.append("  ".join(f"{scores[m]:.2f}" for m in METRICS).rjust(24))
        print(f"{name:22} {len(ids):>3}  " + "  ".join(row))

    if len(args.configs) > 1:
        significance = str(compare(Qrels(qrels_dict), [Run(runs[m], name=m) for m in args.configs],
                                   metrics=[f"ndcg@{TOP_K}"], max_p=0.05))
        report["significance"] = significance
        print("\nSignificance (paired t-test, nDCG):")
        print(significance)

    baseline = args.configs[0]
    per_question = evaluate(Qrels(qrels_dict), Run(runs[baseline]), f"ndcg@{TOP_K}", return_mean=False)
    titles = {r["document_id"]: r["title"] for q in questions for r in q["relevant"]}
    with SessionLocal() as db:
        for doc_id, title in db.execute(select(Document.id, Document.title)):
            titles.setdefault(str(doc_id), title)
    ordered = sorted(zip(questions, per_question), key=lambda pair: pair[1])
    print(f"\nWorst questions ({baseline}, nDCG):")
    for question, score in ordered[:8]:
        found = set(returned[baseline][question["id"]])
        missed = [r["title"][:60] for r in question["relevant"] if r["document_id"] not in found and r["grade"] == 2]
        print(f"  {question['id']} {score:.2f}  [{question['window']}] {question['question']}")
        print(f"      returned: {'; '.join(titles.get(d, d)[:45] for d in returned[baseline][question['id']][:4])}")
        if missed:
            print(f"      missed:   {'; '.join(missed[:3])}")

    report["per_question"] = {
        mode: {
            q["id"]: {"returned": returned[mode][q["id"]], f"ndcg@{TOP_K}": score}
            for q, score in zip(questions, evaluate(Qrels(qrels_dict), Run(runs[mode]), f"ndcg@{TOP_K}", return_mean=False))
        }
        for mode in args.configs
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    output = RUNS_DIR / f"retrieval_{stamp}.json"
    output.write_text(json.dumps(report, indent=2, default=float))

    # A readable page for the same run: the questions, judgments and titles the JSON only references.
    page_data = {
        **report,
        "questions": questions,
        "titles": {d: titles.get(d, d) for mode in returned.values() for ids in mode.values() for d in ids},
    }
    print(f"\nReport: {output}")
    if REPORT_TEMPLATE.exists():  # the page template is local-only tooling
        payload = json.dumps(page_data, ensure_ascii=False, default=float).replace("</", "<\\/")
        html = output.with_suffix(".html")
        html.write_text(REPORT_TEMPLATE.read_text().replace("__REPORT_DATA__", payload))
        print(f"Page:   {html}")


if __name__ == "__main__":
    main()
