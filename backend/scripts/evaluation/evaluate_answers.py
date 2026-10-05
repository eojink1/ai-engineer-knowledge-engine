"""Score the Ask flow's answers to the golden questions: citations, groundedness, helpfulness.

Run from backend/:  .venv/bin/python -m scripts.evaluation.evaluate_answers [--only q01 q06]
Re-judge a saved run without re-asking:  ... evaluate_answers --rejudge data/eval/runs/answers_X.json
Each question is asked the way the frontend asks it (top 8, min similarity 0.3, 500 completion
tokens), with the question's time window measured back from the snapshot date. Two judge calls
per answer, by a model from another family than the answerer:
- groundedness: each claim checked against the passages it cites (or all context if uncited)
- helpfulness: does it answer the question, given the key articles' stored summaries
Plus citation metrics from the golden judgments, no model needed. Costs ~$0.30 a run.
Reports go to data/eval/runs/ (gitignored).
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationError
from sqlalchemy import select

from app.core.llm import openai_client
from app.db.models import Document
from app.db.session import SessionLocal
from app.schemas.ask import AskRequest
from app.serving.answer import AnswerService
from scripts.evaluation.evaluate_retrieval import BACKEND, RUNS_DIR, WINDOW_DAYS, check_snapshot

JUDGE_MODEL = "deepseek/deepseek-v3.2"
JUDGE_WORKERS = 8
# The frontend's Ask request (frontend/src/App.tsx).
ASK_SETTINGS = {"top_k": 8, "min_similarity": 0.3, "max_completion_tokens": 500, "search_mode": "hybrid"}

GROUNDEDNESS_PROMPT = """You check whether an answer is supported by its sources.
Split the answer into its factual claims (skip framing like "Here are the updates").
For each claim, list the passage numbers it cites, and judge it against those passages
(against all passages if it cites none):
- supported: the passages state it
- partial: the passages state part of it, or something close but less specific
- unsupported: the passages do not state it, or contradict it
Judge only against the passages, never your own knowledge."""

HELPFULNESS_PROMPT = """You grade how well an answer serves the user's question.
You get the question, the answer, and summaries of the key articles a good answer should draw on.
First explain your reasoning in `reason`, then list in `missing` the key points from the key
articles the answer leaves out (empty if none), then give the grade:
5 = answers the question directly and covers the main points of the key articles
4 = answers it well but misses a notable key point
3 = partly answers it, or pads it with loosely related material
2 = mostly off target, or says it lacks evidence when the key articles were available to it
1 = does not answer the question
Judge against the key articles, not your own knowledge: dates and facts in them are correct.
The search already limited articles to the question's period (given below), so "this week" or
"this month" framing is correct for them. Material that is not about the question is padding and
counts against the answer: grade 3 or lower if a large part of it is off topic."""


class Claim(BaseModel):
    claim: str
    cited: list[int]
    verdict: Literal["supported", "partial", "unsupported"]


class Groundedness(BaseModel):
    claims: list[Claim]


class Helpfulness(BaseModel):
    # Reason first, so the grade follows from it.
    reason: str
    missing: list[str]
    grade: Literal[1, 2, 3, 4, 5]


def judge(prompt: str, content: str, schema: type[BaseModel]) -> BaseModel | None:
    """The judge's verdict, or None if it never returns valid JSON. DeepSeek occasionally
    replies in prose despite the schema, so a reply that fails to parse is retried."""
    for _ in range(3):
        try:
            response = openai_client().chat.completions.parse(
                model=JUDGE_MODEL,
                messages=[{"role": "system", "content": prompt}, {"role": "user", "content": content}],
                response_format=schema,
                temperature=0,
                max_completion_tokens=2000,
                # Route only to providers that honor structured outputs.
                extra_body={"provider": {"require_parameters": True}},
            )
        except ValidationError:
            continue
        if response.choices[0].message.parsed is not None:
            return response.choices[0].message.parsed
    return None


def ask(service: AnswerService, question: dict, summaries: dict, as_of: datetime) -> dict:
    """The app's answer, the judges' inputs, and the citation metrics."""
    days = WINDOW_DAYS.get(question["window"])
    response = service.answer(AskRequest(
        question=question["question"],
        include_contextual=True,  # The golden set judged core and contextual articles alike.
        published_after=as_of - timedelta(days=days) if days else None,
        published_before=as_of,
        **ASK_SETTINGS,
    ))
    grades = {r["document_id"]: r["grade"] for r in question["relevant"]}
    key = {doc_id for doc_id, grade in grades.items() if grade == 2}
    context_docs = {chunk.document_id for chunk in response.context_chunks}
    chunk_docs = {chunk.chunk_id: chunk.document_id for chunk in response.context_chunks}
    cited_docs = {chunk_docs[citation.chunk_id] for citation in response.citations}
    return {
        "id": question["id"], "type": question["type"], "window": question["window"],
        "question": question["question"], "answer": response.answer,
        "skipped": response.retrieval_warning is not None,
        # Retrieval: key articles that reached the answer model (at most top_k can).
        "key_in_context": len(key & context_docs) / min(len(key), ASK_SETTINGS["top_k"]) if key else None,
        # Generation: of the key articles it was given, how many the answer cites.
        "key_cited": len(key & cited_docs) / len(key & context_docs) if key & context_docs else None,
        "citation_precision": len(cited_docs & set(grades)) / len(cited_docs) if cited_docs else None,
        "total_ms": response.metrics.total_ms,
        "answer_cost_usd": response.metrics.estimated_cost_usd,
        "passages": "\n\n".join(
            f"[{index}] {chunk.document_title}\n{chunk.content}"
            for index, chunk in enumerate(response.context_chunks, start=1)
        ),
        "key_articles": "\n\n".join(summaries[doc_id] for doc_id in key) or "(none)",
    }


def period(window: str, as_of: datetime) -> str:
    days = WINDOW_DAYS.get(window)
    if not days:
        return "any time"
    return f"published {(as_of - timedelta(days=days)).date()} to {as_of.date()}"


def judged(row: dict, as_of: datetime) -> dict:
    if row["skipped"]:
        return row | {"grounded": None, "claims": [], "helpfulness": 1, "reason": "generation skipped", "missing": []}
    grounded = judge(GROUNDEDNESS_PROMPT, f"Passages:\n\n{row['passages']}\n\nAnswer:\n{row['answer']}", Groundedness)
    helpful = judge(
        HELPFULNESS_PROMPT,
        f"Question: {row['question']}\nPeriod: {period(row['window'], as_of)}\n\nAnswer:\n{row['answer']}\n\nKey articles:\n\n{row['key_articles']}",
        Helpfulness,
    )
    points = {"supported": 1, "partial": 0.5, "unsupported": 0}
    claims = grounded.claims if grounded else []
    return row | {
        "grounded": mean(points[c.verdict] for c in claims) if claims else None,
        "claims": [c.model_dump() for c in claims],
        "helpfulness": helpful.grade if helpful else None,
        "reason": helpful.reason if helpful else "judge failed",
        "missing": helpful.missing if helpful else [],
    }


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def average(rows: list[dict], field: str) -> str:
    values = [row[field] for row in rows if row[field] is not None]
    return f"{mean(values):.2f}" if values else "-"


def report(rows: list[dict], as_of: str) -> None:
    fields = ["helpfulness", "grounded", "key_in_context", "key_cited", "citation_precision"]
    print(f"\nAnswers · {len(rows)} questions · judge {JUDGE_MODEL} · as of {as_of}\n")
    print(f"{'group':18} {'n':>3}  {'helpful':>7} {'grounded':>8} {'key in ctx':>10} {'key cited':>9} {'cite prec':>9}")
    groups = {"all questions": rows}
    for key in ("window", "type"):
        for value in dict.fromkeys(row[key] for row in rows):
            groups[f"{key}={value}"] = [row for row in rows if row[key] == value]
    for name, group in groups.items():
        print(f"{name:18} {len(group):>3}  " + " ".join(f"{average(group, f):>{w}}" for f, w in zip(fields, [7, 8, 10, 9, 9])))
    failed = [r["id"] for r in rows if not r["skipped"] and (r["helpfulness"] is None or not r["claims"])]
    if failed:
        print(f"\nJudge failed (excluded from averages): {' '.join(failed)}")
    print(f"\nAnswer latency {mean(r['total_ms'] for r in rows) / 1000:.1f} s · "
          f"answer cost ${sum(r['answer_cost_usd'] for r in rows):.3f} (reranker and judge not included)")
    print("\nWeakest answers:")
    for row in sorted(rows, key=lambda r: (r["helpfulness"] or 0, r["grounded"] or 0))[:6]:
        print(f"  {row['id']} helpful {row['helpfulness']} grounded {fmt(row['grounded'])}  {row['question']}")
        print(f"      {row['reason'][:300]}")
        for claim in [c["claim"] for c in row["claims"] if c["verdict"] == "unsupported"][:2]:
            print(f"      unsupported: {claim}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golden", type=Path, default=BACKEND / "data" / "golden" / "questions_2026-10-03.yml")
    parser.add_argument("--only", nargs="+", help="question ids to run, e.g. q01 q06")
    parser.add_argument("--rejudge", type=Path, help="a saved answers_*.json: judge its answers again")
    args = parser.parse_args()

    golden = yaml.safe_load(args.golden.read_text())
    as_of = datetime.fromisoformat(golden["as_of"].replace("Z", "+00:00"))
    if args.rejudge:
        rows = json.loads(args.rejudge.read_text())["rows"]
    else:
        check_snapshot(golden["corpus_hash"])
        questions = [q for q in golden["questions"] if not args.only or q["id"] in args.only]
        with SessionLocal() as db:
            summaries = {
                str(doc.id): f"{doc.title}\n{doc.summary or ''}\n" + "\n".join(f"- {p}" for p in doc.key_points or [])
                for doc in db.scalars(select(Document))
            }
            # One shared database session, so answers are asked one at a time.
            service = AnswerService(db)
            rows = [ask(service, question, summaries, as_of) for question in questions]
    with ThreadPoolExecutor(JUDGE_WORKERS) as pool:
        rows = list(pool.map(lambda row: judged(row, as_of), rows))

    report(rows, str(as_of.date()))
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    output = RUNS_DIR / f"answers_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json"
    output.write_text(json.dumps({"golden": args.golden.name, "judge": JUDGE_MODEL, "rows": rows}, indent=2))
    print(f"\nReport: {output}")


if __name__ == "__main__":
    main()
