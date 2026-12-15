"""Token budgeting for a single LLM call: the prompt (instructions + text) plus the reserved
output must never exceed the model's context window."""
from __future__ import annotations

from dataclasses import dataclass

from textSummarizer.core.errors import ConfigurationError


@dataclass(frozen=True)
class TokenBudget:
    """context_tokens: model context window. reserve_output_tokens: kept free for the reply.
    overhead_tokens: instructions / system prompt / formatting allowance (use a conservative value)."""

    context_tokens: int
    reserve_output_tokens: int = 1024
    overhead_tokens: int = 500

    def __post_init__(self) -> None:
        if self.context_tokens <= 0 or self.reserve_output_tokens < 0 or self.overhead_tokens < 0:
            raise ConfigurationError("TokenBudget values must be positive.")
        if self.reserve_output_tokens + self.overhead_tokens >= self.context_tokens:
            raise ConfigurationError(
                f"Context window ({self.context_tokens} tokens) is too small for the reserved output "
                f"({self.reserve_output_tokens}) plus prompt overhead ({self.overhead_tokens})."
            )

    def max_input_tokens(self) -> int:
        """Largest amount of *document text* that may go into one call."""
        return self.context_tokens - self.reserve_output_tokens - self.overhead_tokens

    def fits(self, n_tokens: int) -> bool:
        return n_tokens <= self.max_input_tokens()
