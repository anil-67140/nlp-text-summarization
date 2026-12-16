"""Exception hierarchy. The API maps these to HTTP status codes."""


class SummarizerError(Exception):
    """Base class for all errors raised by this package."""


class ModelNotFoundError(SummarizerError):
    """The model bundle directory does not exist or is not a valid model."""


class InputTooLongError(SummarizerError):
    """The input exceeds the configured character limit."""
