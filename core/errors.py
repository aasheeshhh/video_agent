"""Exception hierarchy for Video Agent.

Every error that is safe to show to an end user derives from `VideoAgentError`,
so the CLI and the Streamlit UI can catch one type and print `str(error)`.
"""


class VideoAgentError(Exception):
    """Base class for all user-facing errors."""


class ConfigurationError(VideoAgentError):
    """A required setting, API key, or external tool (e.g. ffmpeg) is missing."""


class InvalidInputError(VideoAgentError):
    """The user supplied an invalid URL, file, model name, or option value."""


class AudioProcessingError(VideoAgentError):
    """Downloading, decoding, converting, or chunking audio failed."""


class TranscriptionError(VideoAgentError):
    """Speech-to-text failed."""


class EmptyTranscriptError(TranscriptionError):
    """Transcription succeeded but produced no text (e.g. silent audio)."""


class LLMError(VideoAgentError):
    """A call to a language model failed."""


class LLMAuthError(LLMError):
    """The API key was rejected (HTTP 401/403)."""


class LLMBillingError(LLMError):
    """The account has no credit (HTTP 402)."""


class LLMRateLimitError(LLMError):
    """Rate limit or quota exhausted (HTTP 429)."""


class ModelNotFoundError(LLMError):
    """The model does not exist, was retired, or is not downloaded."""


class ProviderUnavailableError(LLMError):
    """The provider could not be reached or returned a server error."""


class LLMMemoryError(LLMError):
    """The local machine cannot fit the model in memory."""


class LLMResponseError(LLMError):
    """The model returned an empty or unusable response."""


class VectorStoreError(VideoAgentError):
    """Building, loading, or querying the vector database failed."""
