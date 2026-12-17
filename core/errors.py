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
    """A call to the language-model API failed."""


class VectorStoreError(VideoAgentError):
    """Building, loading, or querying the vector database failed."""
