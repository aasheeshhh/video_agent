# Video Agent

Turn a YouTube video or a local audio/video recording into a timestamped transcript, a structured summary, action items, key decisions, open questions, and a chat you can use to ask questions about it.

## Features

- **Input:** YouTube URL or local audio/video file (`.wav .mp3 .m4a .aac .flac .ogg .opus .wma .mp4 .mkv .mov .avi .webm .flv .m4v`).
- **Transcription:** local [OpenAI Whisper](https://github.com/openai/whisper) with a selectable model size and CPU/GPU device (English), or [Sarvam AI](https://www.sarvam.ai/) for Hinglish (translated to English).
- **Analysis (Mistral):** title, Markdown summary (overview + key points), action items, key decisions, open questions. Long transcripts are handled with hierarchical map-reduce, so nothing is truncated.
- **Q&A (RAG):** ask questions about the recording; answers cite the transcript excerpts (with time ranges) they are based on.
- **Export:** Markdown report, plain-text transcript, JSON with per-segment timestamps.
- **Interfaces:** Streamlit web app and a command-line interface.
- **Robustness:** input validation, friendly error messages, retries for Sarvam, temporary audio always cleaned up, and one isolated vector collection per meeting.

## Architecture

```
 YouTube URL / file
        |
        v
 utils/audio_processor.py   validate -> download (yt-dlp) -> ffmpeg: 16 kHz mono WAV chunks
        |
        v
 core/transcriber.py        Whisper (local) or Sarvam (remote) -> timed segments
        |
        v
 core/pipeline.py           orchestrates the steps, reports progress
   |-- core/summarizer.py   title + summary          \
   |-- core/extractor.py    actions/decisions/questions  >-- core/llm.py (Mistral, map-reduce)
   '-- core/vector_store.py -> core/rag_engine.py   ChromaDB collection per meeting + Q&A
        |
        v
 app.py (Streamlit)  /  main.py (CLI)
```

The UI contains no processing logic: both `app.py` and `main.py` call `core.pipeline.run_pipeline`.

### Meeting isolation

Each transcript is indexed in its own Chroma collection named `meeting_<sha256-prefix of the transcript>`. Different meetings never share a collection, and re-processing the same transcript reuses its collection instead of adding duplicate chunks. Chunks keep `meeting_id`, `chunk_id`, `chunk_index`, `start_seconds`, and `end_seconds` as metadata.

## Project structure

```
app.py                   Streamlit UI
main.py                  CLI
core/
  config.py              settings from environment / .env (single source of truth)
  errors.py              user-facing exception hierarchy
  models.py              Segment, Transcript, timestamp formatting
  pipeline.py            end-to-end orchestration
  transcriber.py         Whisper + Sarvam
  llm.py                 Mistral client, error mapping, map-reduce
  summarizer.py          title and summary
  extractor.py           action items, decisions, open questions
  vector_store.py        Chroma collection per meeting
  rag_engine.py          retrieval + answer generation with sources
  export.py              Markdown / JSON / text export
utils/audio_processor.py validation, download, conversion, chunking
tests/unit/              fast, fully mocked tests
tests/integration/       optional tests using real models and APIs
```

## Technologies

Python 3.10+, FFmpeg, yt-dlp, openai-whisper (PyTorch), Sarvam AI API, Mistral (via LangChain), ChromaDB, sentence-transformers (`all-MiniLM-L6-v2`), Streamlit, pytest.

## Installation

1. Install [FFmpeg](https://ffmpeg.org/download.html) (must provide both `ffmpeg` and `ffprobe` on your `PATH`).
2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

   For a GPU build of PyTorch, install it first following <https://pytorch.org/get-started/locally/>.
3. Configure environment variables (below).

The first run downloads the selected Whisper model and the embedding model (about 90 MB); an internet connection is required for that.

## Environment variables

Copy `.env.example` to `.env` and fill in your keys. `.env` is git-ignored; never commit it.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `MISTRAL_API_KEY` | yes | - | Summaries, extraction, Q&A |
| `SARVAM_API_KEY` | Hinglish only | - | Sarvam speech-to-text |
| `SARVAM_STT_MODEL` | no | `saaras:v2.5` | Sarvam model |
| `MISTRAL_MODEL` | no | `mistral-small-latest` | Mistral model |
| `WHISPER_MODEL` | no | `base` | Whisper model size |
| `WHISPER_DEVICE` | no | `auto` | `auto`, `cpu`, or `cuda` |
| `CHUNK_MINUTES` | no | `10` | Audio chunk length |
| `LLM_CHUNK_CHARS` | no | `12000` | Transcript size per LLM call before map-reduce |
| `CHROMA_DIR` | no | `vector_db` | Where vector indexes are stored |
| `EMBEDDING_MODEL` | no | `all-MiniLM-L6-v2` | Sentence-transformers model |

## Running

Web app:

```bash
streamlit run app.py
```

Command line:

```bash
python main.py                                   # prompts for source and language
python main.py "https://www.youtube.com/watch?v=..." --whisper-model tiny
python main.py meeting.mp4 --language hinglish
python main.py --help
```

## Choosing a Whisper model

Pick the model in the Streamlit sidebar, with `--whisper-model` on the CLI, or via `WHISPER_MODEL`. Approximate memory needs (from the Whisper documentation):

| Model | Memory | Notes |
|---|---|---|
| `tiny` / `base` (default) | ~1 GB | Fast; good for low-spec machines |
| `small` | ~2 GB | Balanced |
| `medium` | ~5 GB | More accurate, slow on CPU |
| `large-v3` / `large` | ~10 GB | Most accurate; a GPU is strongly recommended |
| `turbo` / `large-v3-turbo` | ~6 GB | Near-large accuracy, faster |

`.en` variants of `tiny`-`medium` are English-only and slightly more accurate for English. With `WHISPER_DEVICE=auto` a CUDA GPU is used when available, otherwise the CPU. Loaded models are cached for the lifetime of the process.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # unit tests: no network, API keys, or model downloads
pytest -m integration       # optional tests with real models/APIs (see tests/integration)
```

Unit tests mock Whisper, Mistral, Sarvam, yt-dlp, and the embedding model. Tests that need FFmpeg are skipped automatically if it is not installed.

## Known limitations

- The Q&A chat answers each question independently; it has no conversation memory.
- Hinglish mode sends audio to Sarvam's synchronous API in 25-second pieces, so transcript timestamps are per piece, and long recordings take many requests.
- Whisper transcription is always performed with `language="en"` in English mode; other spoken languages are not supported there.
- Whisper has no speaker diarization; transcripts do not identify speakers, so action-item owners are only as good as the names spoken in the audio.
- Vector indexes in `vector_db/` persist across runs and are not deleted automatically (use `core.vector_store.delete_vector_store` or delete the folder).
- YouTube downloads depend on yt-dlp, which must be kept up to date (`pip install -U yt-dlp`); private or region-locked videos fail.
- Summaries and answers are generated by an LLM and can contain mistakes.
