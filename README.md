<p align="center">
  <img src="assets/album_art.png" alt="Podcast-AI" width="180"/>
</p>

<h1 align="center">🎙️ Podcast-AI</h1>
<p align="center">
  <em>Automated arXiv research paper → conversational podcast pipeline</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-≥3.13-blue?logo=python" alt="Python 3.13+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
  <img src="https://img.shields.io/badge/status-active-brightgreen" alt="Status: Active">
</p>

---

## 📖 Overview

Podcast-AI is a lightweight automated pipeline that transforms a selected arXiv research paper into a short conversational podcast episode. From paper discovery through RSS distribution (and optionally YouTube upload), every step is driven by a single command or run incrementally step by step.

<p align="center">
  <b>Fetch → Select → PDF → Chunk Summary → Final Summary → Script → Audio → Video → Release → RSS → Upload</b>
</p>

---

## ✨ Features

- **📄 Paper Discovery** – Fetches latest papers from arXiv by category
- **🤖 Multi-Provider LLM** – Supports OpenRouter, Ollama, GitHub, LM Studio, Ollama Cloud, and Google AI Studio
- **📝 Smart Summarization** – Chunked PDF summarization + final synthesis
- **🎤 Multi-Provider TTS** – Conversational narration with `edge-tts` or OpenRouter (Fish Audio S3 Pro)
- **🎬 Video Assembly** – Combines album art + audio into a shareable video
- **📡 RSS & Releases** – Generates a podcast RSS feed and GitHub Releases
- **☁️ YouTube Upload** – Optional automated upload to YouTube
- **🔁 CI/CD Ready** – Ships with a GitHub Actions workflow for fully automated runs

---

## 🧱 Pipeline Architecture

| Step | Description |
|------|-------------|
| `fetch` | Pull recent papers from arXiv based on configured category |
| `select` | Choose the best paper via LLM scoring |
| `pdf` | Download and extract text from the paper PDF |
| `chunk_summary` | Summarise each chunk of the PDF independently |
| `final_summary` | Synthesise chunk summaries into a coherent overview |
| `script` | Generate a conversational podcast script from the summary |
| `audio` | Produce TTS audio (MP3) using `edge-tts` or OpenRouter TTS |
| `video` | Assemble video from album art + generated audio |
| `release` | Prepare release artifacts and update episode history |
| `rss` | Generate an RSS feed (`feed.xml`) |
| `upload` | Upload episode to YouTube (requires credentials) |
| `clear` | Remove all cached data |

Run the **full pipeline** with a single command, or execute any step in isolation via `--step`.

---

## 📋 Prerequisites

- **Python ≥ 3.13**
- **FFmpeg** – required for the `video` step ([install guide](https://ffmpeg.org/download.html))
- **API credentials** – for LLM providers and/or YouTube (optional depending on your chosen features)

---

## 🚀 Installation

### Option 1 — pip (classic)

```bash
git clone https://github.com/your-username/Podcast-AI.git
cd Podcast-AI
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Option 2 — uv (fast)

```bash
git clone https://github.com/your-username/Podcast-AI.git
cd Podcast-AI
uv venv
source .venv/bin/activate
uv sync
```

> A `uv.lock` is included — `uv sync` restores the exact dependency tree.

---

## ⚙️ Configuration

### `config.json` (required)

All runtime settings live in `config.json` at the repository root. Key sections:

| Section | Purpose |
|---------|---------|
| `paper` | arXiv category, fetch count, chunk sizes |
| `llm` | Priority-ordered model list, retry/failover settings, per-provider base URLs & timeouts |
| `script` | Target word count for the generated script |
| `podcast` | Show name, description, host names |
| `tts` | TTS provider priority chain, per-provider voices/options, common timeout and retry settings |
| `output` | Paths and base URLs for releases and RSS |
| `cache` | Cache directory and filenames |
| `logging` | Log level (`DEBUG`, `INFO`, etc.) |
| `prompts` | Prompt templates used during selection, summarisation, and script generation |

### Environment variables / `.env`

Create a `.env` file (or export variables) for any API keys your providers require:

| Variable | Required for |
|----------|--------------|
| `OPENROUTER_API_KEY` | OpenRouter LLM and TTS providers |
| `GH_API_KEY` | GitHub-hosted models |
| `OLLAMA_API_KEY` | Ollama Cloud provider |
| `GOOGLE_API_KEY` | Google AI Studio (Gemini) provider |
| `YOUTUBE_CLIENT_ID` | YouTube upload |
| `YOUTUBE_CLIENT_SECRET` | YouTube upload |
| `YOUTUBE_REFRESH_TOKEN` | YouTube upload |

---

## 🎯 Usage

### Full pipeline

```bash
python main.py
```

This runs every step in order: `fetch` → `select` → `pdf` → `chunk_summary` → `final_summary` → `script` → `audio` → `video` → `release` → `rss` → `upload`.

### Single step

Run any step in isolation:

```bash
python main.py --step fetch
python main.py --step select
python main.py --step script
python main.py --step clear
```

Available steps: `fetch`, `select`, `pdf`, `chunk_summary`, `final_summary`, `script`, `audio`, `video`, `release`, `rss`, `upload`, `clear`.

### Cache management

Cache files are stored under the directory configured in `cache.directory` (default: `.podcast_cache`). To wipe all cached data:

```bash
python main.py --step clear
```

---

## 🧩 LLM Providers

The project includes a modular LLM layer under `podcast/llm/`. Each provider module implements a common interface:

| Provider | Module | Description |
|----------|--------|-------------|
| OpenRouter | `openrouter.py` | Routes queries through OpenRouter's multi-model API |
| Ollama | `ollama.py` | Local LLM inference via Ollama |
| Ollama Cloud | `ollama_cloud.py` | Managed Ollama endpoint |
| GitHub | `github.py` | GitHub-hosted models (requires `GH_API_KEY`) |
| LM Studio | `lm_studio.py` | Local LM Studio server |
| Google | `google.py` | Google AI Studio / Gemini API (requires `GOOGLE_API_KEY`) |

Models are configured as a priority-ordered list under `llm.models`. Each entry has a `provider`, a `model`, and a `priority`; lower priority numbers are tried first:

```json
"llm": {
  "models": [
    { "priority": 1, "provider": "google", "model": "gemini-3.5-flash-lite" },
    { "priority": 2, "provider": "openrouter", "model": "nvidia/nemotron-3-ultra-550b-a55b:free" },
    { "priority": 0, "provider": "github", "model": "openai/gpt-4o-mini" }
  ],
  "retries": 1,
  "sleep": 10
}
```

- Every model is attempted up to `retries + 1` times, sleeping `sleep` seconds between failed attempts.
- When a model exhausts its attempts, the next priority is tried.
- Entries with a `priority` below `1` are ignored, so disabled models can stay in the file.
- If every model fails, the last error is raised.
- Provider-specific settings (base URLs and timeouts) live under `llm.providers.<provider>`.

---

## 🎙️ TTS Providers

The project includes a modular TTS layer under `podcast/tts/`. Each provider module implements a common interface.

| Provider | Module | Description |
|----------|--------|-------------|
| Edge | `edge.py` | Free Microsoft Edge TTS, one request per script turn |
| OpenRouter | `openrouter.py` | OpenRouter `/api/v1/audio/speech`, defaulting to free Fish Audio S3 Pro |

Providers are configured as a priority-ordered list under `tts.models`, mirroring `llm.models`. Lower priority numbers are tried first; entries with a `priority` below `1` are ignored.

```json
"tts": {
  "models": [
    { "priority": 1, "provider": "edge" },
    { "priority": 2, "provider": "openrouter" }
  ],
  "retries": 1,
  "sleep": 5,
  "timeout": 120,
  "script_timeout": 600
}
```

Failover happens at script level: each provider must build the entire episode. A provider either sends the whole script in one request or renders it turn by turn and concatenates the result; if it cannot finish the script, its partial output is discarded and the next provider rebuilds the whole script.

- `retries` is the number of retries per synthesis call (`1` means two attempts), with `sleep` seconds between attempts.
- `timeout` applies to each per-turn synthesis call; `script_timeout` applies to whole-script single-request synthesis.
- Temporary per-turn audio is written under `audio_parts/<provider>/`, so an interrupted run can resume where it left off. It is invalidated when the script changes, cleared when a provider fails, and removed once the final file is assembled.
- Edge TTS accepts only one voice per request, so multi-host scripts are rendered turn by turn and concatenated locally. OpenRouter can send the whole script as one multi-speaker request.

Provider-specific settings live under `tts.providers.<provider>`. The OpenRouter provider uses Fish Audio S3 Pro (free) and can send the whole script as a multi-speaker request:

```json
"openrouter": {
  "base_url": "https://openrouter.ai",
  "model": "fish-audio/s3-pro:free",
  "response_format": "mp3",
  "single_request": true,
  "male": {
    "voice": "536d3a5e000945adb7038665781a4aca",
    "speed": 0.95
  },
  "female": {
    "voice": "9a9cf47702da476aa4629e2506d4a857",
    "speed": 0.95
  }
}
```

- `single_request: true` sends the entire script in one request using OpenRouter's multi-speaker input. Set it to `false` to render OpenRouter turn by turn, like Edge.
- `response_format` must be `mp3` because the pipeline concatenates MP3 chunks with FFmpeg.
- `speed` is applied to both OpenRouter voices; single-request mode sends it at the request level.
- Voice IDs are Fish Audio voice model IDs (`reference_id`). The defaults above are [Ethan](https://fish.audio/m/536d3a5e000945adb7038665781a4aca) (male) and [Hannah](https://fish.audio/m/9a9cf47702da476aa4629e2506d4a857) (female).
- Switching providers or voices does not invalidate an existing cached `podcast.mp3`; delete the cached audio file to regenerate it.

---

## 🤖 CI/CD

The repository includes a GitHub Actions workflow (`.github/workflows/podcast.yml`) that fully automates the pipeline:

1. Installs system dependencies (FFmpeg) and Python
2. Installs Python requirements
3. Runs the full pipeline
4. Commits updated `episodes.json` (if any changes)
5. Creates a GitHub Release containing the generated MP3 and paper JSON
6. Deploys `feed.xml` and assets to GitHub Pages

The release step detects CI mode via the `GITHUB_ACTIONS=true` environment variable (set automatically by GitHub Actions). The release tag is derived from the current UTC date in `YYYYMMDD` format (e.g. `podcast-20250115`).

---

## 📁 Project Structure

```
Podcast-AI/
├── main.py                 # CLI entry point and pipeline orchestration
├── config.json             # All runtime configuration
├── episodes.json           # Episode history (used by RSS generation)
├── requirements.txt        # pip dependencies
├── pyproject.toml          # Project metadata & uv/pip build config
├── uv.lock                 # Locked dependency tree (uv)
├── assets/
│   └── album_art.png       # Podcast cover art
├── podcast/
│   ├── arxiv.py            # arXiv paper fetching
│   ├── audio.py            # TTS audio generation
│   ├── cache.py            # Atomic cache read/write helpers
│   ├── chunk_summary.py    # Per-chunk LLM summarisation
│   ├── config.py           # config.json loading & validation
│   ├── episodes.py         # episodes.json management
│   ├── final_summary.py    # Final synthesis of chunk summaries
│   ├── log.py              # Logging setup
│   ├── pdf.py              # PDF download & text extraction
│   ├── release.py          # Artifact preparation & release management
│   ├── rss.py              # RSS feed generation
│   ├── script.py           # Conversational script generation
│   ├── selection.py        # Best-paper selection via LLM
│   ├── utils.py            # Shared utilities
│   ├── video.py            # Video assembly (album art + audio)
│   ├── youtube.py          # YouTube upload
│   ├── llm/                # LLM provider modules
│   │   ├── _format.py
│   │   ├── openrouter.py
│   │   ├── ollama.py
│   │   ├── ollama_cloud.py
│   │   ├── github.py
│   │   ├── lm_studio.py
│   │   └── google.py
│   └── tts/                # TTS provider modules
│       ├── edge.py
│       └── openrouter.py
└── .github/workflows/
    └── podcast.yml         # GitHub Actions automation
```

---

## 🔧 Troubleshooting

- **`config.json` not found** – Ensure `config.json` exists at the project root (see `config.json` for a template).
- **TTS / audio step fails** – Check the `tts.models` priority chain and the per-provider settings under `tts.providers`. `edge-tts` requires network access to the Edge endpoint; OpenRouter requires `OPENROUTER_API_KEY` and network access.
- **FFmpeg not found** – Install FFmpeg via your package manager (`sudo apt install ffmpeg`, `brew install ffmpeg`, or download from [ffmpeg.org](https://ffmpeg.org/download.html)).
- **LLM provider errors** – Verify that the required environment variable (e.g. `OPENROUTER_API_KEY`) is set and that the provider URL is reachable.
- **YouTube upload fails** – Ensure `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, and `YOUTUBE_REFRESH_TOKEN` are all set correctly.

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Open an issue to discuss your feature or bugfix
2. Fork the repository and create a branch
3. Make your changes, adding tests where appropriate
4. Open a pull request

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.
