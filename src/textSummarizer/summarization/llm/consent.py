"""Privacy gate: text may only leave the machine with explicit, per-request consent AND an
operator-level opt-in (Settings.allow_external_providers)."""
from __future__ import annotations

from typing import Any

from textSummarizer.core.errors import ConsentRequiredError


def ensure_consent(client: Any, consent: bool, settings: Any) -> None:
    """Raise ConsentRequiredError if `client` is external and consent/operator opt-in is missing.
    Local providers (`client.external is False`) always pass."""
    if not getattr(client, "external", True):  # unknown => treated as external (fail closed)
        return
    name = getattr(client, "name", "external provider")
    if not consent:
        raise ConsentRequiredError(
            f"Provider '{name}' is external; pass consent=True to confirm text may be sent to it.",
            user_message="Sending text to an external provider requires your explicit consent.",
        )
    if not getattr(settings, "allow_external_providers", False):
        raise ConsentRequiredError(
            f"Provider '{name}' is external but SUMMARIZER_ALLOW_EXTERNAL_PROVIDERS is not enabled.",
            user_message="External providers are disabled by the administrator.",
        )
