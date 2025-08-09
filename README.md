## 🎬 Video RAG (Streamlit)

Multimodal RAG with temporal chunking for videos. Provide a YouTube URL or upload a local video, the app transcribes audio, extracts visual context from frames every 20 seconds, builds temporal chunks, stores them in a local vector store (ChromaDB), and lets you chat with timestamped references.

### Features
- **YouTube or local upload** input
- **Automatic transcription** via OpenAI Whisper API (`whisper-1`)
- **Visual analysis** of frames using GPT-4o
- **Temporal chunking** with overlap and **ChromaDB** indexing
- **Chat UI** with answers grounded in retrieved chunks and **timestamped references**

### Requirements
- Python 3.10+ (3.13 tested)
- ffmpeg installed on your system
  - macOS: `brew install ffmpeg`
- OpenAI API key

### Install
1) Create and activate a virtual environment

```bash
cd /path/to/your/project/root
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

#### Quick setup using script (alternative)

You can automate the above steps with the provided shell script:

```bash
# From the project root
chmod +x setup_venv.sh
./setup_venv.sh

# To keep the environment active in your current shell
source .venv/bin/activate
```

Options:
- `-p, --python PATH_OR_CMD`: Python interpreter (default: `python3`)
- `-r, --requirements PATH`: Path to a requirements file (default: `requirements.txt`)
- `-v, --venv DIR`: Virtual environment directory (default: `.venv`)
- `-f, --force`: Recreate the virtual environment if it exists

### Run the Streamlit app

```bash
streamlit run video_rag/video_rag_streamlit_app.py
```

This opens a local URL in your browser.

### Using the app
1) In the sidebar, enter your **OpenAI API Key**.
2) Provide exactly one video source:
   - Paste a **YouTube URL**, or
   - **Upload** a video file (`.mp4`, `.mov`, `.mkv`, `.webm`, `.m4v`).
3) Click **Process video**.

You will see a live status panel with five steps:
- Step 1: Extracting audio
- Step 2: Transcribing audio (OpenAI Whisper)
- Step 3: Extracting key frames (every 20 seconds)
- Step 4: Creating temporal chunks
- Step 5: Storing chunks in vector database (ChromaDB)

When processing completes, the chat UI appears. Ask questions about the video. Answers include:
- A grounded response created with retrieved context
- A "Sources" section with timestamped references and relevance scores, plus preview text snippets

### How it works (high level)
- Transcription via `whisper-1`
- Frame analysis via `gpt-4o`
- Embeddings via `text-embedding-3-small`
- Vector store: ChromaDB (in-process, no external DB needed)
- Frame interval: every 20 seconds (fixed in the Streamlit app)

### Tips and limits
- Recommended video length: up to ~10 minutes (longer videos may work but will take more time and tokens)
- YouTube downloads are limited to 720p for processing speed
- Temporary files are stored in a temp folder and cleaned up after processing

### Troubleshooting
- ffmpeg not found: install it (macOS: `brew install ffmpeg`)
- OpenAI errors: verify your API key and sufficient quota
- Slow processing: the pipeline performs multiple model calls (transcription, embeddings, GPT-4o for frames, final answer). Consider shorter videos during testing.

### File structure (relevant)
- `video_rag/video_rag_handler.py`: Core pipeline and RAG logic
- `video_rag/video_rag_streamlit_app.py`: Streamlit app
- `requirements.txt`: Python dependencies

