import os
import io
import shutil
import tempfile
from datetime import datetime

import streamlit as st

from video_rag_handler import VideoRAGSystem


def init_session_state():
    if "rag" not in st.session_state:
        st.session_state.rag = None
    if "ready" not in st.session_state:
        st.session_state.ready = False
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_api_key" not in st.session_state:
        st.session_state.last_api_key = None


def ensure_rag(api_key: str) -> VideoRAGSystem:
    if not api_key:
        return None
    if st.session_state.rag is None or st.session_state.last_api_key != api_key:
        st.session_state.rag = VideoRAGSystem(api_key)
        st.session_state.last_api_key = api_key
    return st.session_state.rag


def save_uploaded_video(uploaded_file) -> str:
    temp_dir = tempfile.mkdtemp()
    filename = uploaded_file.name
    dest_path = os.path.join(temp_dir, filename)
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path, temp_dir


def process_with_status(rag: VideoRAGSystem, video_input: str, is_url: bool, frame_interval_sec: int = 20) -> bool:
    steps_total = 5
    progress = st.progress(0, text="Initializing…")

    with st.status("Processing video…", expanded=True) as status:
        try:
            # Prepare temp dir and resolve video path
            if is_url:
                status.update(label="Downloading from YouTube…", state="running")
                st.write("📺 Downloading video…")
                video_path = rag.download_youtube_video(video_input)
                if not video_path:
                    st.error("Failed to download video.")
                    status.update(label="Failed", state="error")
                    return False
                temp_dir = rag.temp_dir
            else:
                status.update(label="Preparing uploaded file…", state="running")
                st.write("💾 Saving uploaded file…")
                # video_input is a local path here
                temp_dir = tempfile.mkdtemp()
                # Copy to temp_dir to keep all artifacts together
                filename = os.path.basename(video_input)
                dest_path = os.path.join(temp_dir, filename)
                shutil.copy2(video_input, dest_path)
                video_path = dest_path
                rag.temp_dir = temp_dir

            progress.progress(1 / steps_total, text="Step 1/5: Extracting audio")
            st.write("➡️ Step 1/5: Extracting audio…")
            audio_path = rag.extract_audio(video_path)
            if not audio_path:
                st.error("Failed to extract audio.")
                status.update(label="Failed", state="error")
                return False

            progress.progress(2 / steps_total, text="Step 2/5: Transcribing audio")
            st.write("➡️ Step 2/5: Transcribing audio…")
            transcription = rag.transcribe_audio(audio_path)
            if not transcription:
                st.error("Failed to transcribe audio.")
                status.update(label="Failed", state="error")
                return False

            progress.progress(3 / steps_total, text=f"Step 3/5: Extracting key frames every {frame_interval_sec}s")
            st.write(f"➡️ Step 3/5: Extracting key frames (every {frame_interval_sec}s)…")
            frames = rag.extract_key_frames(video_path, interval=frame_interval_sec)

            progress.progress(4 / steps_total, text="Step 4/5: Creating temporal chunks")
            st.write("➡️ Step 4/5: Creating temporal chunks…")
            chunks = rag.create_temporal_chunks(transcription, frames)

            progress.progress(5 / steps_total, text="Step 5/5: Storing in vector database")
            st.write("➡️ Step 5/5: Storing chunks in vector database…")
            video_info = {"path": video_path, "processed_at": datetime.now().isoformat()}
            rag.store_chunks(chunks, video_info)

            status.update(label="Processing complete", state="complete")
            st.success("Video processing complete. Ready for chat!")
            return True
        except Exception as e:
            st.error(f"Processing error: {e}")
            status.update(label="Failed", state="error")
            return False
        finally:
            # Cleanup temp directory
            try:
                if rag.temp_dir and os.path.exists(rag.temp_dir):
                    shutil.rmtree(rag.temp_dir)
                rag.temp_dir = None
            except Exception:
                pass


def render_chat(rag: VideoRAGSystem):
    st.subheader("Chat with the processed video")

    # Render previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # If message has sources, render them beneath
            if msg.get("sources"):
                with st.expander("Sources"):
                    for i, source in enumerate(msg["sources"], 1):
                        timestamp = source["metadata"].get("timestamp", "--:--")
                        distance = source.get("distance", 0)
                        relevance = 1 - float(distance) if distance is not None else 0
                        preview = (source["content"] or "").replace("\n", " ")[:120]
                        st.markdown(f"{i}. [{timestamp}] (relevance: {relevance:.2f})\n\n› {preview}…")

    prompt = st.chat_input("Ask a question about the video…")
    if prompt:
        # User message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                result = rag.query(prompt)
            answer = result.get("answer", "")
            st.markdown(answer)

            # Show references as in terminal version
            sources = result.get("sources", [])
            if sources:
                st.markdown("**Sources**")
                for i, source in enumerate(sources, 1):
                    timestamp = source["metadata"].get("timestamp", "--:--")
                    distance = source.get("distance", 0)
                    relevance = 1 - float(distance) if distance is not None else 0
                    preview = (source["content"] or "").replace("\n", " ")[:160]
                    st.markdown(f"{i}. [{timestamp}] (relevance: {relevance:.2f})\n\n› {preview}…")

            # Save assistant message with sources for re-render
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })


def main():
    st.set_page_config(page_title="Video RAG (Streamlit)", page_icon="🎬", layout="wide")
    init_session_state()

    st.title("🎬 Video RAG")
    st.caption("Multimodal RAG with temporal chunking (YouTube or local upload)")

    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-…")
        st.markdown("Enter your OpenAI API key to begin.")

    rag = ensure_rag(api_key)

    st.divider()
    st.subheader("Input a video")
    col1, col2 = st.columns(2)
    with col1:
        yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=…")
    with col2:
        uploaded = st.file_uploader("or upload a video", type=["mp4", "mov", "mkv", "webm", "m4v"], accept_multiple_files=False)

    can_process = bool(api_key and rag and (yt_url or uploaded))
    process_clicked = st.button("Process video", disabled=not can_process, type="primary")

    if process_clicked:
        if not api_key:
            st.error("Please enter your OpenAI API key.")
        elif yt_url and uploaded:
            st.error("Provide either a YouTube URL or an upload, not both.")
        else:
            if yt_url:
                ok = process_with_status(rag, yt_url.strip(), is_url=True, frame_interval_sec=20)
            else:
                saved_path, temp_dir = save_uploaded_video(uploaded)
                # We will pass the saved_path and let the pipeline copy to its own temp dir
                ok = process_with_status(rag, saved_path, is_url=False, frame_interval_sec=20)
                # Cleanup the initial upload temp dir
                try:
                    if os.path.exists(temp_dir):
                        shutil.rmtree(temp_dir)
                except Exception:
                    pass

            st.session_state.ready = bool(ok)
            # Reset chat history on new processing
            if ok:
                st.session_state.messages = []

    if st.session_state.ready and rag is not None:
        st.divider()
        render_chat(rag)


if __name__ == "__main__":
    main()

