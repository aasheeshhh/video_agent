# Video Agent

Turn a YouTube video or a local recording into a timestamped transcript, summary, action items,
decisions, open questions, and a chat about its content, using a cloud or a local LLM.

## Features

- YouTube URL, video file, or audio file input; FFmpeg processing.
- Local Whisper transcription (English) or Sarvam AI (Hinglish, translated to English).
- Google Gemini, Groq, OpenRouter, or Ollama, selectable in the UI and CLI. No silent fallback.
- Validated structured output, map-reduce for long transcripts, one analysis pass per section.
- Q&A with source timestamps and follow-up context; one ChromaDB collection per recording.
- Markdown, JSON, and transcript exports.

## Screenshots

_Placeholder: Analyze page._ · _Placeholder: Results page._ · _Placeholder: Ask your video._

## Architecture

```
URL/file -> utils/audio_processor -> core/transcriber -> core/pipeline -> exports
                                                             |
                               core/llm (BaseLLMProvider) <--+--> core/vector_store + rag_engine
                               Gemini | Groq | OpenRouter | Ollama
```

```
app.py, ui/            Streamlit interface
main.py                CLI (no Streamlit dependency)
core/llm/              base (retries, errors, analysis), providers, factory, prompts, schemas
core/                  config, pipeline, transcriber, vector_store, rag_engine, export, errors
utils/                 download, validation, conversion, chunking
tests/unit, tests/integration
```

## Installation

Requires Python 3.10+ and FFmpeg.

- FFmpeg: `sudo apt install ffmpeg`, `brew install ffmpeg`, or `winget install ffmpeg`.
- App:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
```

The first run downloads the Whisper and embedding models.

## Providers

| Provider | Key | Default model | Other suggestions |
|---|---|---|---|
| `gemini` | `GEMINI_API_KEY` | `gemini-3.8-flash` | `gemini-3.5-flash-lite` |
| `groq` | `GROQ_API_KEY` | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` |
| `openrouter` | `OPENROUTER_API_KEY` | `openrouter/free` | live free-model list in the UI |
| `ollama` | none | `qwen3.5:4b` (about 3.4 GB) | `llama3.2:3b` (2 GB), `qwen3.5:0.8b` (1.3 GB) |

Model IDs were checked in December 2026. Lineups and free tiers change often, so confirm them on the
provider's site; any model ID can be entered as a custom one. `openrouter/free` picks a random free
model per request, so quality varies. Some free services may use your data for training.

### Ollama

Install from <https://ollama.com/download>, start it (`ollama serve` if the desktop app is not
running), then `ollama pull qwen3.5:4b`. Models are never downloaded automatically. If memory is
short, use `qwen3.5:0.8b` or lower `OLLAMA_NUM_CTX`.

### Cloud keys

Put keys in `.env` locally, or in Streamlit secrets when deployed
(`.streamlit/secrets.toml`, same variable names). Only the selected provider's key is needed.
See `.env.example` for all settings. `MISTRAL_API_KEY` is no longer used.

## Running

```bash
streamlit run app.py

python main.py "YOUTUBE_URL" --provider gemini --model gemini-3.8-flash
python main.py "YOUTUBE_URL" --provider groq --model openai/gpt-oss-120b
python main.py "YOUTUBE_URL" --provider openrouter --model openrouter/free
python main.py meeting.mp4 --provider ollama --model qwen3.5:4b --no-chat --export-dir out
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest tests/unit
pytest tests/integration
E2E_YOUTUBE_URL="https://..." E2E_PROVIDER=ollama pytest -m e2e
```

## Troubleshooting

| Message | Fix |
|---|---|
| Key rejected | Check the key and that your account can use the model. |
| Rate limit or quota | Wait, lower `LLM_CHUNK_CHARS`, or switch models. |
| Model not found | Pick a listed model; for Ollama run `ollama pull`. |
| Invalid structured output | Use a larger model. |
| FFmpeg not found | Install it and reopen the terminal. |
| YouTube download fails | `pip install -U yt-dlp`. |

## Security notes

- Never commit `.env` or `secrets.toml`. Keys are not written to logs or error messages.
- Keys configured on a public deployment are used by every visitor: add authentication or omit them.
- On a shared deployment set `ALLOW_CUSTOM_OLLAMA_URL=false`, so visitors cannot make the server
  request arbitrary URLs.
- Transcripts stay in `CHROMA_DIR` until you delete it. Cloud providers receive transcript text.

## Limitations

No speaker identification; English-mode Whisper only; transcripts and indexes are not managed
in the UI; LLM output can be wrong.
