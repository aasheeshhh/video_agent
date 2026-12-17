"""Provider-independent behaviour: retries, chunking, structured output, Q&A.

A provider only implements `_complete`, `list_models`, and `_status_of`.
"""

import hashlib
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError

from core.errors import (
    InvalidInputError,
    LLMAuthError,
    LLMBillingError,
    LLMError,
    LLMMemoryError,
    LLMRateLimitError,
    LLMResponseError,
    ModelNotFoundError,
    ProviderUnavailableError,
)
from core.llm import prompts
from core.llm.schemas import ActionItem, Analysis

logger = logging.getLogger(__name__)

TITLE_SOURCE_CHARS = 2000
MAX_ATTEMPTS = 3
MAX_RETRY_WAIT = 60.0
_MAX_MERGE_ROUNDS = 6
_HISTORY_TURNS = 3


class BaseLLMProvider(ABC):
    """Common interface used by the pipeline, RAG, CLI, and UI."""

    name: str = ""
    label: str = ""

    def __init__(self, model: str, chunk_chars: int = 12000, timeout: float = 120.0):
        if not model or not model.strip():
            raise InvalidInputError(f"Choose a model for {self.label}.")
        self.model = model.strip()
        self.chunk_chars = max(chunk_chars, 1000)
        self.timeout = timeout
        self._cache: tuple[str, Analysis] | None = None
        self.sleep: Callable[[float], None] = time.sleep

    # ----- provider specific -------------------------------------------------
    @abstractmethod
    def _complete(self, system: str, user: str, json_mode: bool) -> str:
        """Send one request and return the reply text."""

    @abstractmethod
    def list_models(self) -> list[str]:
        """Model IDs usable right now."""

    def _status_of(self, error: Exception) -> int | None:
        """HTTP status carried by an SDK exception, if any."""
        status = getattr(error, "status_code", None) or getattr(error, "code", None)
        return status if isinstance(status, int) else None

    def check_connection(self) -> str:
        """Validate credentials and model without generating any tokens."""
        models = self._guard(self.list_models)
        if self.model not in models:
            raise ModelNotFoundError(f"Connected, but '{self.model}' is not in {self.label}'s model list.")
        return f"Connected. '{self.model}' is available."

    # ----- errors and retries --------------------------------------------------
    def _translate(self, error: Exception) -> LLMError:
        status = self._status_of(error)
        detail = str(error).lower()
        kind = type(error).__name__.lower()
        if "memory" in detail:
            return LLMMemoryError(
                f"Not enough memory to run '{self.model}'. Pick a smaller model or lower OLLAMA_NUM_CTX."
            )
        if status in (401, 403) or "api key not valid" in detail:
            return LLMAuthError(f"{self.label} rejected the API key or denied access to this model.")
        if status == 402:
            return LLMBillingError(f"{self.label} reports insufficient credit (HTTP 402).")
        if status == 404:
            return ModelNotFoundError(f"{self.label} has no available model '{self.model}'.")
        if status == 429:
            return LLMRateLimitError(f"{self.label} rate limit or quota reached. Wait, or pick another model.")
        if status == 413:
            return LLMError("The request is too large for this model. Lower LLM_CHUNK_CHARS.")
        if status and status >= 500 or status == 408:
            return ProviderUnavailableError(f"{self.label} is temporarily unavailable (HTTP {status}).")
        if "timeout" in kind or "connect" in kind:
            return ProviderUnavailableError(f"Could not reach {self.label} (network error or timeout).")
        suffix = f" (HTTP {status})" if status else ""
        return LLMError(f"{self.label} request failed{suffix}. See the log for the error type.")

    def _guard(self, call: Callable):
        """Run `call`, retrying transient failures with exponential backoff."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return call()
            except LLMError as error:
                translated, cause = error, error
            except Exception as error:  # SDKs raise unrelated exception trees
                translated, cause = self._translate(error), error
                logger.warning(
                    "%s call failed: %s status=%s", self.name, type(error).__name__, self._status_of(error)
                )
            transient = isinstance(translated, (LLMRateLimitError, ProviderUnavailableError))
            headers = getattr(getattr(cause, "response", None), "headers", None) or {}
            try:
                wait = float(headers.get("retry-after", 2 ** attempt))
            except ValueError:
                wait = float(2 ** attempt)
            if not transient or attempt == MAX_ATTEMPTS or wait > MAX_RETRY_WAIT:
                raise translated from cause
            self.sleep(wait)

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        text = self._guard(lambda: self._complete(system, user, json_mode)) or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        if not text:
            raise LLMResponseError(f"'{self.model}' returned an empty response.")
        return text

    # ----- analysis ------------------------------------------------------------
    def _structured(self, system: str, user: str) -> Analysis:
        for attempt in (1, 2):
            reply = self.complete(system, user, json_mode=True)
            start, end = reply.find("{"), reply.rfind("}")
            try:
                return Analysis.model_validate(json.loads(reply[start:end + 1]))
            except (json.JSONDecodeError, ValidationError):
                logger.warning("Invalid structured output from %s (attempt %d)", self.name, attempt)
        raise LLMResponseError(
            f"'{self.model}' did not return valid structured output. Try a more capable model."
        )

    def analyze(self, transcript: str) -> Analysis:
        """Extract all insights, using map-reduce for long transcripts. Cached per transcript."""
        if not transcript.strip():
            raise InvalidInputError("The transcript is empty.")
        key = hashlib.sha256(transcript.encode()).hexdigest()
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        splitter = RecursiveCharacterTextSplitter(chunk_size=self.chunk_chars, chunk_overlap=300)
        parts = [self._structured(prompts.ANALYZE, chunk) for chunk in splitter.split_text(transcript)]
        for _ in range(_MAX_MERGE_ROUNDS):
            if len(parts) == 1:
                break
            parts = [
                group[0] if len(group) == 1 else self._structured(
                    prompts.MERGE, json.dumps([p.model_dump() for p in group], ensure_ascii=False)
                )
                for group in self._group(parts)
            ]
        if len(parts) != 1:
            raise LLMError("The transcript is too long to merge. Raise LLM_CHUNK_CHARS.")
        self._cache = (key, parts[0])
        return parts[0]

    def _group(self, parts: list[Analysis]) -> list[list[Analysis]]:
        """Pack partial analyses into prompt-sized groups of at least two."""
        groups: list[list[Analysis]] = [[]]
        size = 0
        for part in parts:
            length = len(part.model_dump_json())
            if len(groups[-1]) >= 2 and size + length > self.chunk_chars:
                groups.append([])
                size = 0
            groups[-1].append(part)
            size += length
        return groups

    def generate_title(self, transcript: str) -> str:
        if not transcript.strip():
            raise InvalidInputError("The transcript is empty.")
        lines = self.complete(prompts.TITLE, transcript[:TITLE_SOURCE_CHARS]).splitlines()
        return lines[0].strip().strip("\"'*#").strip() or "Untitled recording"

    def summarize(self, transcript: str) -> str:
        return self.analyze(transcript).summary_markdown()

    def extract_action_items(self, transcript: str) -> list[ActionItem]:
        return self.analyze(transcript).action_items

    def extract_key_decisions(self, transcript: str) -> list[str]:
        return self.analyze(transcript).key_decisions

    def extract_open_questions(self, transcript: str) -> list[str]:
        return self.analyze(transcript).open_questions

    def answer_question(self, question: str, context: str, history: list[tuple[str, str]] = ()) -> str:
        turns = "".join(f"Q: {q}\nA: {a}\n" for q, a in list(history)[-_HISTORY_TURNS:])
        user = f"Excerpts:\n{context}\n\nEarlier conversation:\n{turns or 'None'}\n\nQuestion: {question}"
        return self.complete(prompts.ANSWER, user)
