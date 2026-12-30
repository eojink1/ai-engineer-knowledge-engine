"""Second-stage ranking: a chat model reads the question with each search result and grades it.

Vector and keyword search compare the question with each chunk separately; a model reading
both together can tell a post that answers the question from one that only shares its words.
"""

from pydantic import BaseModel

from app.core.llm import openai_client
from app.core.settings import settings

PROMPT = """You rank search results for a search engine over AI-engineering articles (agents, LLM tooling, releases).
For each numbered result, grade how well it serves the user's question:
3 = directly answers it, or is important news on exactly what is asked
2 = partly answers it, or is clearly related and useful
1 = same broad area but does not address the question
0 = not relevant
Judge what the article is about, not shared words: a post that only mentions the topic in passing is a 1."""

# Characters of each result the model reads; the best chunk's opening carries its gist.
RESULT_CHARACTERS = 1200


class Grade(BaseModel):
    id: int
    grade: int


class Grades(BaseModel):
    grades: list[Grade]


def grade_results(question: str, results: list[tuple[str, str]]) -> list[int]:
    """One grade (0-3) per (title, text) result, in order; 0 for any the model skipped.
    Raises when the model call fails."""
    listing = "\n\n".join(
        f"[{index}] {title}\n{text[:RESULT_CHARACTERS]}" for index, (title, text) in enumerate(results)
    )
    response = openai_client().chat.completions.parse(
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nResults:\n\n{listing}"},
        ],
        response_format=Grades,
        temperature=0,
        max_completion_tokens=800,
        timeout=15,
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned no grades.")
    grades = {grade.id: grade.grade for grade in parsed.grades}
    return [grades.get(index, 0) for index in range(len(results))]
