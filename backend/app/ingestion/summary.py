"""Generate an article's feed card with the model."""

import json
from dataclasses import dataclass

from app.core.llm import openai_client
from app.core.model_usage import ModelUsage
from app.core.settings import settings
from app.domain import EVENT_TYPES, PRIMARY_TOPICS
from app.ingestion.content_detail import classify_content_detail
from app.ingestion.prompts import (
    ARTICLE_SUMMARY_RESPONSE_FORMAT,
    summary_system_prompt,
    summary_user_prompt,
)
from app.ingestion.text import clean_text, clean_text_list



@dataclass(frozen=True)
class ArticleSummary:
    display_headline: str
    summary: str
    why_it_matters: str
    key_points: list[str]
    primary_topic: str
    event_types: list[str]
    generated_by: str

    def fields(self) -> dict:
        return {
            "display_headline": self.display_headline,
            "summary": self.summary,
            "why_it_matters": self.why_it_matters,
            "key_points": self.key_points,
            "primary_topic": self.primary_topic,
            "event_types": self.event_types,
            "summary_generated_by": self.generated_by,
        }


class ArticleSummaryService:
    def __init__(self, usage: ModelUsage | None = None, model: str | None = None) -> None:
        self.client = openai_client()
        self.usage = usage
        self.model = model or settings.chat_model

    def summarize(
        self,
        *,
        title: str,
        raw_text: str,
        organization: str,
        tool: str,
        source_type: str,
    ) -> ArticleSummary:
        """The article's feed card. Raises when the model call fails or returns an unusable card."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": summary_system_prompt()},
                {
                    "role": "user",
                    "content": summary_user_prompt(
                        title=title,
                        raw_text=raw_text,
                        organization=organization,
                        tool=tool,
                        source_type=source_type,
                        detail_level=classify_content_detail(title, raw_text),
                    ),
                },
            ],
            response_format=ARTICLE_SUMMARY_RESPONSE_FORMAT,
            temperature=0.1,
            max_completion_tokens=450,
        )
        if self.usage and response.usage:
            self.usage.record_chat(response.usage.prompt_tokens, response.usage.completion_tokens)
        payload = json.loads(response.choices[0].message.content or "{}")
        return self._validated(payload, source_type)

    def _validated(self, payload: dict, source_type: str) -> ArticleSummary:
        primary_topic = str(payload.get("primary_topic") or "").strip().lower()
        event_type = str(payload.get("event_type") or "").strip().lower()
        headline = clean_text(payload.get("display_headline"), "", 90)
        summary = clean_text(payload.get("summary"), "", 600)
        if primary_topic not in PRIMARY_TOPICS or event_type not in EVENT_TYPES or not headline or not summary:
            raise ValueError("Model returned an incomplete article summary.")

        return ArticleSummary(
            display_headline=headline,
            summary=summary,
            why_it_matters=clean_text(payload.get("why_it_matters"), "", 320),
            key_points=clean_text_list(payload.get("key_points"), [], 4, 180),
            primary_topic=primary_topic,
            event_types=[event_type],
            generated_by=f"{self.model}:{source_type}",
        )
