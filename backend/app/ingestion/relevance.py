import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel

from app.core.llm import openai_client
from app.core.model_usage import ModelUsage
from app.core.settings import settings
from app.core.structured_logging import get_logger, log_event
from app.domain import RelevanceTier, shorten


logger = get_logger("relevance")

RELEVANCE_POLICY_VERSION = "2026-09-25-agent-engineering-v3"
QUOTE_TOKEN_COVERAGE = 0.8


class RelevanceOutput(BaseModel):
    """The model's reply for one relevance decision."""

    relevance_tier: RelevanceTier
    relevance_reason: str
    agent_focus: Literal["central", "supporting", "absent"]
    agent_evidence_quote: str


@dataclass(frozen=True)
class RelevanceDecision:
    tier: str
    reason: str
    generated_by: str
    status: str = "classified"
    agent_focus: str = "absent"

    def fields(self) -> dict[str, str]:
        return {
            "relevance_tier": self.tier,
            "relevance_reason": self.reason,
            "relevance_policy_version": RELEVANCE_POLICY_VERSION,
        }


class ArticleRelevanceService:
    def __init__(self, usage: ModelUsage | None = None, model: str | None = None) -> None:
        self.client = openai_client()
        self.usage = usage
        self.model = model or settings.chat_model

    def classify(self, *, title: str, raw_text: str) -> RelevanceDecision:
        """The article's relevance tier. Raises when the model call fails or returns no decision."""
        response = self.client.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": self._prompt()},
                {"role": "user", "content": f"Title: {title}\n\nSource text:\n{raw_text[:12000]}"},
            ],
            response_format=RelevanceOutput,
            temperature=0.1,
            max_completion_tokens=260,
        )
        if self.usage and response.usage:
            self.usage.record_chat(response.usage.prompt_tokens, response.usage.completion_tokens)
        output = response.choices[0].message.parsed
        reason = shorten(output.relevance_reason, 480) if output else ""
        if not reason:
            raise ValueError("Model returned an invalid relevance decision.")
        tier, agent_focus = output.relevance_tier, output.agent_focus
        if tier == "core" and (
            agent_focus != "central"
            or not self._quote_is_supported(title, raw_text, output.agent_evidence_quote)
        ):
            return self._logged(RelevanceDecision(
                tier="contextual",
                reason=(
                    "The model proposed core relevance without source-grounded evidence that "
                    "agent engineering is the central subject; demoted to contextual."
                ),
                generated_by=self.model,
                status="corrected_unsupported_core",
                agent_focus=agent_focus,
            ))
        return self._logged(RelevanceDecision(
            tier=tier, reason=reason, generated_by=self.model, agent_focus=agent_focus
        ))

    @staticmethod
    def _logged(decision: RelevanceDecision) -> RelevanceDecision:
        # Audit details stay out of stored metadata. The evidence quote is model output,
        # which the logging policy excludes; the stored reason already explains the tier.
        log_event(
            logger,
            "relevance_classified",
            model=decision.generated_by,
            relevance_tier=decision.tier,
            classification_status=decision.status,
            agent_focus=decision.agent_focus,
        )
        return decision

    @staticmethod
    def _quote_is_supported(title: str, raw_text: str, quote: str) -> bool:
        # Compare word tokens so punctuation, quote styles, link line breaks, and
        # "..." joins between excerpts do not reject a genuinely grounded quote.
        source_tokens = re.findall(r"\w+", f"{title}\n{raw_text}".casefold())
        fragments = [
            tokens
            for fragment in re.split(r"\.\.\.|…", quote.casefold())
            if len(tokens := re.findall(r"\w+", fragment)) >= 2
        ]
        if not fragments or sum(len(tokens) for tokens in fragments) < 3:
            return False
        for tokens in fragments:
            matcher = SequenceMatcher(None, tokens, source_tokens, autojunk=False)
            matched = sum(block.size for block in matcher.get_matching_blocks() if block.size >= 2)
            if matched / len(tokens) < QUOTE_TOKEN_COVERAGE:
                return False
        return True

    @staticmethod
    def _prompt() -> str:
        return (
            "Route an article for a product narrowly focused on practical agent engineering. "
            "Choose core only when the article's central subject explicitly concerns engineers "
            "building, evaluating, "
            "secure, deploy, observe, or operate AI agents: agent frameworks and orchestration, "
            "tool use and MCP, planning and memory, agent-focused RAG, agent evaluations and "
            "guardrails, coding agents, or infrastructure specifically supporting agent systems. "
            "Choose contextual when the article is meaningfully useful background for agent "
            "engineers but is not principally about building or operating agents, such as a "
            "foundation-model release, general inference or training technique, AI accelerators "
            "or kernels, broad AI research, or policy "
            "with concrete technical implications. Choose excluded when the central subject has "
            "no meaningful agent-engineering connection, or is generic marketing, hiring, event "
            "promotion, business news, or unrelated software/cloud content. Judge the article, "
            "not the publisher. Never choose core merely because a model, kernel, accelerator, "
            "database, or general infrastructure technique could be used by agents. Do not invent "
            "an agent use case or call generic AI workloads agent workloads. For example, TPU "
            "kernel authoring is contextual unless the article itself centrally discusses agent "
            "systems; ray tracing is excluded; an agent evaluation pipeline is core. Set "
            "agent_focus to central only when agent engineering is the principal subject, "
            "supporting when it is explicit but secondary, and absent when it is not stated. For "
            "a core decision, copy a short exact quote from the title or source that proves the "
            "central agent focus into agent_evidence_quote. Otherwise return an empty quote. When "
            "genuinely uncertain between contextual and excluded, choose contextual. Give one "
            "concise reason grounded only in the article. For contextual content, describe its "
            "actual AI/ML engineering subject and explicitly note that it is not agent-specific; "
            "do not justify it with a hypothetical way agents or agent engineers might use it."
        )
