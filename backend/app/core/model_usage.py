from dataclasses import dataclass


def reported_cost(usage) -> float | None:
    """The amount the provider charged for one call. OpenRouter returns it as `usage.cost`;
    the OpenAI API does not, so the cost is then unknown."""
    cost = getattr(usage, "cost", None)
    return float(cost) if cost is not None else None


@dataclass
class ModelUsage:
    """Token and cost totals for one collection run."""

    chat_input_tokens: int = 0
    chat_output_tokens: int = 0
    embedding_tokens: int = 0
    cost_usd: float | None = 0.0  # None once any call did not report its cost

    def record_chat(self, usage) -> None:
        self.chat_input_tokens += usage.prompt_tokens
        self.chat_output_tokens += usage.completion_tokens
        self._add_cost(usage)

    def record_embedding(self, usage) -> None:
        self.embedding_tokens += usage.prompt_tokens
        self._add_cost(usage)

    def _add_cost(self, usage) -> None:
        cost = reported_cost(usage)
        self.cost_usd = None if cost is None or self.cost_usd is None else round(self.cost_usd + cost, 8)
