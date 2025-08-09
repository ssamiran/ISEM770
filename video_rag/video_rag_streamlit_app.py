import os
import io
import shutil
import tempfile
from datetime import datetime

import streamlit as st

# Don't import VideoRAGSystem at module level!
# from video_rag_handler import VideoRAGSystem  # REMOVE THIS LINE


def init_session_state():
    if "rag" not in st.session_state:
        st.session_state.rag = None
    if "ready" not in st.session_state:
        st.session_state.ready = False
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_api_key" not in st.session_state:
        st.session_state.last_api_key = None


def lazy_import_rag():
    """Import VideoRAGSystem only when needed"""
    try:
        from video_rag_handler import VideoRAGSystem
        return VideoRAGSystem
    except Exception as e:
        st.error(f"Failed to import VideoRAGSystem: {e}")
        return None


def ensure_rag(api_key: str):
    if not api_key:
        return None
    
    # Only create RAG system when we actually need it
    if st.session_state.rag is None or st.session_state.last_api_key != api_key:
        VideoRAGSystemClass = lazy_import_rag()
        if VideoRAGSystemClass is None:
            return None
            
        with st.spinner("Initializing Video RAG System..."):
            try:
                st.session_state.rag = VideoRAGSystemClass(api_key)
                st.session_state.last_api_key = api_key
            except Exception as e:
                st.error(f"Failed to initialize RAG system: {e}")
                return None
    
    return st.session_state.rag


def save_uploaded_video(uploaded_file) -> str:
    temp_dir = tempfile.mkdtemp()
    filename = uploaded_file.name
    dest_path = os.path.join(temp_dir, filename)
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path, temp_dir


def process_with_status(rag, video_input: str, is_url: bool, frame_interval_sec: int = 20) -> bool:
    steps_total = 5
    progress = st.progress(0, text="Initializing…")

    with st.status("Processing video…", expanded=True) as status:
        try:
            # Your existing process_with_status code here...
            # (keeping the same logic but with better error handling)
            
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
                temp_dir = tempfile.mkdtemp()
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
            st.error(f"Processing error: {str(e)}")
            st.exception(e)  # Show full traceback
            status.update(label="Failed", state="error")
            return False
        finally:
            # Cleanup temp directory
            try:
                if hasattr(rag, 'temp_dir') and rag.temp_dir and os.path.exists(rag.temp_dir):
                    shutil.rmtree(rag.temp_dir)
                    rag.temp_dir = None
            except Exception:
                pass


def render_chat(rag):
    # Your existing render_chat code here...
    st.subheader("Chat with the processed video")

    # Render previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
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
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                result = rag.query(prompt)
            answer = result.get("answer", "")
            st.markdown(answer)

            sources = result.get("sources", [])
            if sources:
                st.markdown("**Sources**")
                for i, source in enumerate(sources, 1):
                    timestamp = source["metadata"].get("timestamp", "--:--")
                    distance = source.get("distance", 0)
                    relevance = 1 - float(distance) if distance is not None else 0
                    preview = (source["content"] or "").replace("\n", " ")[:160]
                    st.markdown(f"{i}. [{timestamp}] (relevance: {relevance:.2f})\n\n› {preview}…")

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
        
        # Add debug info
        if st.checkbox("Show Debug Info"):
            st.write("Session State:", {
                "rag_initialized": st.session_state.rag is not None,
                "ready": st.session_state.ready,
                "messages_count": len(st.session_state.messages)
            })

    # Don't create RAG system until user provides API key and tries to process
    st.divider()
    st.subheader("Input a video")
    col1, col2 = st.columns(2)
    with col1:
        yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=…")
    with col2:
        uploaded = st.file_uploader("or upload a video", type=["mp4", "mov", "mkv", "webm", "m4v"], accept_multiple_files=False)

    can_process = bool(api_key and (yt_url or uploaded))
    process_clicked = st.button("Process video", disabled=not can_process, type="primary")

    if process_clicked:
        if not api_key:
            st.error("Please enter your OpenAI API key.")
        elif yt_url and uploaded:
            st.error("Provide either a YouTube URL or an upload, not both.")
        else:
            # Only NOW create the RAG system
            rag = ensure_rag(api_key)
            if rag is None:
                st.error("Failed to initialize RAG system")
                return
                
            if yt_url:
                ok = process_with_status(rag, yt_url.strip(), is_url=True, frame_interval_sec=20)
            else:
                saved_path, temp_dir = save_uploaded_video(uploaded)
                ok = process_with_status(rag, saved_path, is_url=False, frame_interval_sec=20)
                try:
                    if os.path.exists(temp_dir):
                        shutil.rmtree(temp_dir)
                except Exception:
                    pass

            st.session_state.ready = bool(ok)
            if ok:
                st.session_state.messages = []

    if st.session_state.ready and st.session_state.rag is not None:
        st.divider()
        render_chat(st.session_state.rag)


if __name__ == "__main__":
    main()