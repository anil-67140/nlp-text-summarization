"""Exception hierarchy. Every error raised on purpose derives from SummarizerError,
so API/UI layers can map them to clean user-facing messages without leaking internals."""
from __future__ import annotations


class SummarizerError(Exception):
    """Base class. `user_message` is safe to show to end users."""

    user_message = "The request could not be processed."

    def __init__(self, message: str | None = None, *, user_message: str | None = None):
        super().__init__(message or self.user_message)
        if user_message:
            self.user_message = user_message


class ExtractionError(SummarizerError):
    user_message = "Text could not be extracted from the document."


class UnsupportedFileTypeError(SummarizerError):
    user_message = "This file type is not supported."


class FileTooLargeError(SummarizerError):
    user_message = "The file exceeds the allowed size or page limit."


class UnsafeURLError(SummarizerError):
    user_message = "This URL is not allowed."


class RobotsDisallowedError(SummarizerError):
    user_message = "The website's robots.txt does not allow automated access to this page."


class FetchError(SummarizerError):
    user_message = "The web page could not be retrieved."


class ChunkingError(SummarizerError):
    user_message = "The document could not be split into chunks."


class ContextOverflowError(SummarizerError):
    user_message = "The input does not fit the model's context window and truncation is not permitted."


class ConsentRequiredError(SummarizerError):
    user_message = "Sending text to an external provider requires explicit consent."


class ProviderError(SummarizerError):
    user_message = "The model provider returned an error."


class TransientProviderError(ProviderError):
    """Retryable (timeouts, 429, 5xx)."""

    user_message = "The model provider is temporarily unavailable."


class ConfigurationError(SummarizerError):
    user_message = "The service is not configured for this operation."


class CheckpointError(SummarizerError):
    user_message = "A stored checkpoint failed its integrity check."
