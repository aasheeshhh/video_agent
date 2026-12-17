"""Shared Mistral access and hierarchical map-reduce for long texts."""

import logging

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_mistralai import ChatMistralAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import get_settings
from core.errors import ConfigurationError, InvalidInputError, LLMError

logger = logging.getLogger(__name__)

_CHUNK_OVERLAP_CHARS = 300
_MAX_REDUCE_ROUNDS = 4


def require_mistral_key() -> str:
    """Return the Mistral API key, or raise a clear error if it is not configured."""
    api_key = get_settings().mistral_api_key
    if not api_key:
        raise ConfigurationError("MISTRAL_API_KEY is not set. Add it to your .env file.")
    return api_key


def get_llm(temperature: float = 0.3) -> ChatMistralAI:
    """Create the Mistral chat model."""
    return ChatMistralAI(
        model=get_settings().mistral_model,
        api_key=require_mistral_key(),
        temperature=temperature,
    )


def _api_message(error: httpx.HTTPStatusError, limit: int = 200) -> str:
    """Best-effort short description of an API error response."""
    try:
        return str(error.response.json().get("message", ""))[:limit]
    except (ValueError, AttributeError, httpx.ResponseNotRead):
        return ""


def call_llm(chain: Runnable, payload) -> str:
    """Invoke a chain, converting HTTP/network failures into `LLMError`."""
    try:
        return chain.invoke(payload)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            raise LLMError("Mistral rejected the API key. Check MISTRAL_API_KEY.") from exc
        if status == 429:
            raise LLMError("Mistral rate limit reached. Wait a moment and try again.") from exc
        if status == 402:
            raise LLMError(
                "Mistral reports that this account has no active billing or API budget (HTTP 402). "
                "Enable billing in the Mistral console."
            ) from exc
        raise LLMError(f"Mistral API request failed (HTTP {status}): {_api_message(exc)}") from exc
    except httpx.RequestError as exc:
        raise LLMError(f"Could not reach the Mistral API ({type(exc).__name__}). Check your network.") from exc


def run_prompt(system_prompt: str, text: str, temperature: float = 0.3) -> str:
    """Send `text` to the LLM under `system_prompt` and return the reply as a string."""
    chain = get_llm(temperature) | StrOutputParser()
    return call_llm(chain, [SystemMessage(system_prompt), HumanMessage(text)]).strip()


def split_text(text: str, chunk_chars: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_chars, chunk_overlap=_CHUNK_OVERLAP_CHARS)
    return splitter.split_text(text)


def map_reduce(
    text: str,
    partial_prompt: str,
    final_prompt: str,
    temperature: float = 0.3,
) -> str:
    """Apply a prompt to a text of any length without exceeding the model's context.

    If `text` fits in one chunk, `final_prompt` is applied to it directly.
    Otherwise `partial_prompt` is applied to each chunk, and the joined partial
    results are re-chunked and reduced repeatedly until they fit, at which point
    `final_prompt` produces the answer.
    """
    if not text.strip():
        raise InvalidInputError("The transcript is empty.")

    chunk_chars = get_settings().llm_chunk_chars
    chunks = split_text(text, chunk_chars)

    for round_number in range(1, _MAX_REDUCE_ROUNDS + 1):
        if len(chunks) == 1:
            break
        logger.info("Reducing %d section(s) (round %d)", len(chunks), round_number)
        partials = [run_prompt(partial_prompt, chunk, temperature) for chunk in chunks]
        chunks = split_text("\n\n".join(partials), chunk_chars)

    return run_prompt(final_prompt, "\n\n".join(chunks), temperature)
