<p align="center">
  <img src="assets/logo.svg" alt="Video Agent banner" width="140" />
</p>

<h1 align="center">🎬 Video Agent</h1>

<p align="center">
  <b>A multi-LLM video intelligence platform – upload a video, then summarise, search and chat with it using Gemini, Groq, OpenRouter or local Ollama models.</b>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <img src="https://img.shields.io/badge/LLMs-Gemini%20%7C%20Groq%20%7C%20OpenRouter%20%7C%20Ollama-8A2BE2" alt="LLM providers">
  <img src="https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white" alt="Tests">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#-getting-started">🚀 Quick Start</a> ·
  <a href="https://github.com/aasheeshhh/video_agent/issues">🐞 Report a Bug</a> ·
  <a href="https://github.com/aasheeshhh/video_agent/issues">💡 Request a Feature</a>
</p>

---

## 📖 Table of Contents

- [About the Project](#-about-the-project)
- [Screenshots](#-screenshots)
- [Features](#-features)
- [Supported LLM Providers](#-supported-llm-providers)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Testing](#-testing)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)
- [Author](#-author)

---

## 📌 About the Project

**Video Agent** turns raw video into answers. Give it a video and it extracts the audio and frames, transcribes the speech, and lets you ask questions, generate summaries and pull out key moments through an AI agent.

Instead of being locked to one vendor, Video Agent uses a **modular provider layer**. You can switch between cloud models (**Gemini, Groq, OpenRouter**) and fully local models (**Ollama**) with a single setting – no code changes and no hard dependency on any one API.

> **Why it exists:** video is hard to search and skim. Video Agent makes long recordings – lectures, meetings, tutorials, interviews – as easy to explore as a text document.

---

## 🖼️ Screenshots

> Add your screenshots to `docs/screenshots/` using the file names below.

| Home / Upload | Video Analysis |
| --- | --- |
| ![Home](docs/screenshots/home.png) | ![Analysis](docs/screenshots/analysis.png) |
| *Upload a video and pick a provider* | *Summary, transcript and key moments* |

| Chat with Video | Provider Settings |
| --- | --- |
| ![Chat](docs/screenshots/chat.png) | ![Settings](docs/screenshots/settings.png) |
| *Ask questions about the video* | *Switch between Gemini, Groq, OpenRouter and Ollama* |

**🎬 Demo GIF (optional)**

![Demo](docs/screenshots/demo.gif)

---

## ✨ Features

- 🔌 **Multi-LLM support** – Gemini, Groq, OpenRouter and local Ollama behind one interface
- 🎞️ **Video understanding** – transcription, scene/frame analysis and summaries
- 💬 **Chat with your video** – ask natural-language questions and get grounded answers
- 🖥️ **Streamlit web UI** – clean, redesigned interface for non-technical users
- ⌨️ **Command-line interface** – script and automate analysis from the terminal
- 🧩 **Modular architecture** – add a new provider by implementing one class
- 🔒 **Local & private option** – run entirely offline with Ollama
- ✅ **Tested** – unit tests for the provider layer and core pipeline

---

## 🤖 Supported LLM Providers

| Provider | Type | Best for | API key needed |
| --- | --- | --- | --- |
| **Google Gemini** | Cloud | Strong multimodal / long-context understanding | ✅ |
| **Groq** | Cloud | Very fast inference, fast Whisper transcription | ✅ |
| **OpenRouter** | Cloud | One key, access to many hosted models | ✅ |
| **Ollama** | Local | Privacy, offline use, zero API cost | ❌ |

---

## 🏗️ Architecture

```
 Video file
     │
     ▼
 ┌──────────────┐   ┌───────────────┐   ┌────────────────────────┐
 │ Pre-process  │──▶│ Transcription │──▶│  LLM Provider Layer    │
 │ audio+frames │   │   (speech)    │   │ Gemini│Groq│OpenRouter │
 └──────────────┘   └───────────────┘   │        │Ollama         │
                                        └───────────┬────────────┘
                                                    ▼
                                    Summaries · Q&A · Key moments
                                                    │
                                     ┌──────────────┴─────────────┐
                                     ▼                            ▼
                               Streamlit UI                      CLI
```

---

## 🛠️ Tech Stack

| Layer | Tools |
| --- | --- |
| Language | Python |
| UI | Streamlit |
| LLM providers | Google Gemini, Groq, OpenRouter, Ollama |
| Video / audio | FFmpeg, OpenCV *(update to match your code)* |
| Testing | pytest |
| Config | `.env` / environment variables |

---

## 📂 Project Structure

> Update this tree to match your actual folders.

```
video_agent/
├── app.py                 # Streamlit entry point
├── cli.py                 # Command-line interface
├── providers/             # LLM provider layer
│   ├── base.py            # Common provider interface
│   ├── gemini.py
│   ├── groq.py
│   ├── openrouter.py
│   └── ollama.py
├── core/                  # Video processing & agent logic
├── tests/                 # Unit tests
├── docs/
│   └── screenshots/       # README images
├── .env.example           # Sample environment variables
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or newer
- [FFmpeg](https://ffmpeg.org/download.html) installed and on your `PATH`
- At least one provider: an API key (Gemini / Groq / OpenRouter) **or** [Ollama](https://ollama.com/) installed locally

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/aasheeshhh/video_agent.git
cd video_agent

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows (PowerShell): venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env            # Windows: copy .env.example .env

# 5. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8501**.

### Using Ollama (local, no API key)

```bash
# Install Ollama from https://ollama.com, then pull a model
ollama pull llama3.2
ollama serve
```

Select **Ollama** in the sidebar and choose your model.

---

## ⚙️ Configuration

Add only the keys for the providers you plan to use to your `.env` file:

```env
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
OPENROUTER_API_KEY=your_openrouter_key
OLLAMA_HOST=http://localhost:11434

# Optional: default provider (gemini | groq | openrouter | ollama)
DEFAULT_PROVIDER=gemini
```

> 🔐 Never commit your `.env` file. It is already listed in `.gitignore`.

---

## 💡 Usage

### Web app

1. Run `streamlit run app.py`.
2. Choose a provider and model in the sidebar.
3. Upload a video.
4. Read the summary and transcript, or ask questions in the chat box.

### Command line

```bash
python cli.py --video path/to/video.mp4 --provider gemini --task summarize
python cli.py --video path/to/video.mp4 --provider ollama --ask "What are the key points?"
```

> Adjust the flags above to match your CLI.

---

## 🧪 Testing

```bash
pip install pytest
pytest -v
```

---

## 🗺️ Roadmap

- [ ] Timestamped answers that link to the exact moment in the video
- [ ] Support for YouTube / URL input
- [ ] Export summaries and transcripts (PDF / Markdown / SRT)
- [ ] Multi-video comparison and search
- [ ] Docker image for one-command setup
- [ ] Streaming responses in the UI

See the [open issues](https://github.com/aasheeshhh/video_agent/issues) for more.

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the project
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m "Add amazing feature"`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

**Adding a new LLM provider:** create a class in `providers/` that implements the base interface, then register it in the provider factory.

---

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

---

## 👤 Author

**Aasheesh**

- GitHub: [@aasheeshhh](https://github.com/aasheeshhh)

⭐ If you found this project useful, please consider giving it a star!