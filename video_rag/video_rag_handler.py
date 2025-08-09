#!/usr/bin/env python3
"""
Video RAG System - Multimodal RAG with Temporal Chunking
Supports YouTube URLs and local video files up to 10 minutes
"""

import os
import sys
import json
import time
import tempfile
import shutil
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

# Core libraries
import cv2
import numpy as np
from openai import OpenAI
import chromadb
from dotenv import load_dotenv

load_dotenv()

# Video processing
try:
    import yt_dlp
except ImportError:
    print("Installing yt-dlp...")
    os.system("pip install yt-dlp")
    import yt_dlp

try:
    import ffmpeg
except ImportError:
    print("Installing ffmpeg-python...")
    os.system("pip install ffmpeg-python")
    import ffmpeg


class VideoRAGSystem:
    def __init__(
        self,
        openai_api_key: str,
        persist_path: Optional[str] = None,
        collection_name: str = "video_rag",
    ):
        """Initialize the Video RAG System.

        Args:
            openai_api_key: OpenAI API key.
            persist_path: If provided, use a persistent Chroma client at this path; otherwise use in-memory/default client.
            collection_name: Name of the ChromaDB collection to use for storing video chunks.
        """
        self.client = OpenAI(api_key=openai_api_key)
        self.whisper_model = None
        self.embedding_model = None
        self.chroma_client = None
        self.collection = None
        self.temp_dir = None
        self.persist_path = persist_path
        self.collection_name = collection_name

        print("🚀 Initializing Video RAG System...")
        self._setup_models()
        self._setup_vector_store()
        
    def _setup_models(self):
        """Initialize AI models"""
        print("📥 Using OpenAI Whisper API (model: whisper-1) for transcription")
        
        print("📥 Using OpenAI embeddings (model: text-embedding-3-small)")
        self.embedding_model = "text-embedding-3-small"
        
    def _setup_vector_store(self):
        """Initialize ChromaDB vector store."""
        print("🗄️  Setting up vector store...")
        try:
            if self.persist_path:
                print(f"   📦 Using persistent Chroma store at: {self.persist_path}")
                self.chroma_client = chromadb.PersistentClient(path=self.persist_path)
            else:
                self.chroma_client = chromadb.Client()
        except Exception as e:
            print(f"❌ Failed to initialize Chroma client: {e}")
            raise

        # Create or get collection
        try:
            self.collection = self.chroma_client.get_collection(self.collection_name)
            print(f"📚 Using existing collection '{self.collection_name}'")
        except Exception:
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={"description": "Video RAG temporal chunks"}
            )
            print(f"📚 Created new collection '{self.collection_name}'")
    
    def download_youtube_video(self, url: str) -> str:
        """Download YouTube video and return local path"""
        print(f"📺 Downloading video from: {url}")
        
        # Create temp directory
        self.temp_dir = tempfile.mkdtemp()
        
        ydl_opts = {
            'format': 'best[height<=720][ext=mp4]',  # Limit quality for processing speed
            'outtmpl': os.path.join(self.temp_dir, 'video.%(ext)s'),
            'quiet': True,
            'no_warnings': True,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                video_title = info.get('title', 'Unknown')
                duration = info.get('duration', 0)
                
                # Check duration (10 minutes = 600 seconds)
                if duration > 600:
                    print(f"⚠️  Warning: Video is {duration//60}:{duration%60:02d}, longer than recommended 10 minutes")
                
                video_path = os.path.join(self.temp_dir, 'video.mp4')
                print(f"✅ Downloaded: {video_title} ({duration//60}:{duration%60:02d})")
                return video_path
                
        except Exception as e:
            print(f"❌ Error downloading video: {e}")
            return None
    
    def extract_audio(self, video_path: str) -> str:
        """Extract audio from video for transcription"""
        # Prefer compressed AAC (m4a) to stay under API upload limits
        audio_path = os.path.join(os.path.dirname(video_path), 'audio.m4a')
        
        try:
            (
                ffmpeg
                .input(video_path)
                .audio
                .output(
                    audio_path,
                    acodec='aac',  # widely available
                    ac=1,
                    ar='16000',
                    audio_bitrate='32k'
                )
                .overwrite_output()
                .run(quiet=True)
            )
            print("🎵 Audio extracted successfully")
            return audio_path
        except Exception as e:
            print(f"❌ Error extracting audio (AAC). Falling back to WAV: {e}")
            try:
                # Fallback: WAV (may be large; chunking will handle size)
                audio_path = os.path.join(os.path.dirname(video_path), 'audio.wav')
                (
                    ffmpeg
                    .input(video_path)
                    .audio
                    .output(audio_path, acodec='pcm_s16le', ac=1, ar='16000')
                    .overwrite_output()
                    .run(quiet=True)
                )
                print("🎵 Audio extracted successfully (WAV fallback)")
                return audio_path
            except Exception as e2:
                print(f"❌ Error extracting audio (WAV fallback): {e2}")
                return None
    
    def transcribe_audio(self, audio_path: str) -> Dict:
        """Transcribe audio with timestamps using OpenAI Whisper API"""
        print("🎤 Transcribing audio...")
        try:
            # If file may exceed API limits, use chunked transcription
            try:
                file_size = os.path.getsize(audio_path)
                if file_size >= 24 * 1024 * 1024:  # ~24MB threshold
                    print("⚠️  Audio file is large; using chunked transcription to avoid API limits")
                    return self._transcribe_in_chunks(audio_path, chunk_seconds=60)
            except Exception:
                pass

            with open(audio_path, "rb") as audio_file:
                transcription = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"]
                )

            # Normalize to the dict structure expected by downstream code
            segments = []
            try:
                for seg in getattr(transcription, "segments", []) or []:
                    segments.append({
                        'start': getattr(seg, 'start', 0.0),
                        'end': getattr(seg, 'end', 0.0),
                        'text': getattr(seg, 'text', '')
                    })
            except Exception:
                segments = []

            result_dict = {
                'text': getattr(transcription, 'text', ''),
                'segments': segments
            }

            print(f"✅ Transcription complete: {len(result_dict['segments'])} segments")
            return result_dict
        except Exception as e:
            print(f"❌ Error transcribing audio: {e}")
            # Last resort: try chunked transcription if not already attempted
            try:
                return self._transcribe_in_chunks(audio_path, chunk_seconds=60)
            except Exception as e2:
                print(f"❌ Error in chunked transcription fallback: {e2}")
                return None

    def _transcribe_in_chunks(self, audio_path: str, chunk_seconds: int = 60) -> Dict:
        """Transcribe long audio by splitting into fixed-size chunks and stitching results."""
        print(f"🔪 Splitting audio into {chunk_seconds}s chunks for transcription...")
        try:
            probe = ffmpeg.probe(audio_path)
            duration = float(probe["format"]["duration"]) if probe and "format" in probe else 0.0
        except Exception:
            # If probe fails, assume up to 20 minutes to be safe
            duration = 20 * 60.0
        if duration <= 0:
            duration = 20 * 60.0

        # Ensure a temp dir for chunks
        if not self.temp_dir:
            self.temp_dir = tempfile.mkdtemp()
        chunks_dir = os.path.join(self.temp_dir, "audio_chunks")
        os.makedirs(chunks_dir, exist_ok=True)

        all_text_parts: List[str] = []
        all_segments: List[Dict] = []
        start_time_sec = 0.0
        chunk_index = 0

        while start_time_sec < duration:
            this_chunk_duration = min(chunk_seconds, duration - start_time_sec)
            # Use AAC m4a chunks to keep size low
            chunk_path = os.path.join(chunks_dir, f"chunk_{chunk_index:03d}.m4a")
            (
                ffmpeg
                .input(audio_path, ss=start_time_sec, t=this_chunk_duration)
                .output(chunk_path, acodec='aac', ac=1, ar='16000', audio_bitrate='32k')
                .overwrite_output()
                .run(quiet=True)
            )

            print(f"   🎧 Transcribing chunk {chunk_index} [{start_time_sec:.1f}s -> {start_time_sec+this_chunk_duration:.1f}s] ...")
            with open(chunk_path, "rb") as chunk_file:
                tr = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=chunk_file,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"]
                )

            # Extract text and segments; offset timestamps
            chunk_text = getattr(tr, 'text', '') or ''
            all_text_parts.append(chunk_text)

            try:
                for seg in getattr(tr, 'segments', []) or []:
                    seg_start = float(getattr(seg, 'start', 0.0)) + start_time_sec
                    seg_end = float(getattr(seg, 'end', 0.0)) + start_time_sec
                    seg_text = getattr(seg, 'text', '')
                    all_segments.append({'start': seg_start, 'end': seg_end, 'text': seg_text})
            except Exception:
                pass

            start_time_sec += this_chunk_duration
            chunk_index += 1

        combined = {
            'text': ' '.join([t for t in all_text_parts if t]).strip(),
            'segments': all_segments
        }
        print(f"✅ Chunked transcription complete: {len(all_segments)} segments across {chunk_index} chunks")
        return combined
    
    def extract_key_frames(self, video_path: str, interval: int = 30) -> List[Tuple[float, str]]:
        """Extract key frames every N seconds"""
        print(f"🖼️  Extracting key frames every {interval} seconds...")
        # Ensure a temporary directory exists for storing frames
        if not self.temp_dir:
            self.temp_dir = tempfile.mkdtemp()
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        print(f"   ▶️ Video FPS: {fps:.2f}, total_frames: {total_frames}, duration: {duration:.2f}s")
        
        frames = []
        frame_interval = int(fps * interval)  # frames per interval
        
        for frame_num in range(0, total_frames, frame_interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            
            if ret:
                timestamp = frame_num / fps
                # Save frame temporarily
                frame_path = os.path.join(self.temp_dir, f'frame_{timestamp:.1f}.jpg')
                cv2.imwrite(frame_path, frame)
                frames.append((timestamp, frame_path))
                print(f"   💾 Saved frame at {timestamp:.1f}s -> {frame_path}")
        
        cap.release()
        print(f"✅ Extracted {len(frames)} key frames")
        return frames
    
    def analyze_frame_with_gpt4v(self, frame_path: str, timestamp: float) -> str:
        """Analyze frame using GPT-4V"""
        try:
            # Read and encode image
            with open(frame_path, 'rb') as f:
                image_data = f.read()
            
            import base64
            base64_image = base64.b64encode(image_data).decode('utf-8')
            print(f"      ⏳ Sending frame at {timestamp:.1f}s to GPT-4o for analysis...")
            start = time.time()
            response = self.client.with_options(timeout=60.0).chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": "You are analyzing a video frame. Describe what you see concisely, focusing on: text/titles, diagrams/charts, people/actions, and key visual elements. Keep it under 100 words."
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Describe this video frame at timestamp {timestamp:.1f} seconds:"
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=150
            )
            elapsed = (time.time() - start) * 1000
            content = response.choices[0].message.content
            print(f"      ✅ Frame {timestamp:.1f}s analyzed in {elapsed:.0f} ms")
            return content
            
        except Exception as e:
            print(f"⚠️  Error analyzing frame at {timestamp:.1f}s: {type(e).__name__}: {e}")
            return f"Visual content at {timestamp:.1f} seconds"
    
    def create_temporal_chunks(self, transcription: Dict, frames: List[Tuple[float, str]], 
                         chunk_duration: int = 30, overlap: int = 5) -> List[Dict]:
        """Create temporal chunks combining transcription and visual analysis"""
        print("🔄 Creating temporal chunks...")
        
        chunks = []
        total_duration = transcription['segments'][-1]['end'] if transcription['segments'] else 300
        print(f"  📏 Total video duration: {total_duration:.1f}s")
        
        # Process frames for visual descriptions
        frame_descriptions = {}
        for idx, (timestamp, frame_path) in enumerate(frames):
            print(f"  🖼️  Analyzing frame {idx+1}/{len(frames)} at {timestamp:.1f}s...")
            description = self.analyze_frame_with_gpt4v(frame_path, timestamp)
            frame_descriptions[timestamp] = description
        print(f"  📦 Collected {len(frame_descriptions)} frame descriptions")
        
        # Create chunks with FIXED logic
        start_time = 0
        chunk_id = 0
        
        while start_time < total_duration:
            end_time = min(start_time + chunk_duration, total_duration)
            print(f"  ✂️  Building chunk_{chunk_id} [{start_time:.1f}s -> {end_time:.1f}s]")
            
            # Get transcription for this time range
            chunk_text = ""
            for segment in transcription['segments']:
                if segment['start'] >= start_time and segment['end'] <= end_time:
                    chunk_text += segment['text'] + " "
                elif segment['start'] < end_time and segment['end'] > start_time:
                    # Partial overlap
                    chunk_text += segment['text'] + " "
            
            # Get relevant frame descriptions
            visual_context = ""
            for frame_time, description in frame_descriptions.items():
                if start_time <= frame_time <= end_time:
                    visual_context += f"[Visual at {frame_time:.1f}s]: {description}"
            
            # Combine content
            combined_content = f"{chunk_text.strip()}\n\n{visual_context.strip()}"
            
            if combined_content.strip():  # Only add non-empty chunks
                chunk = {
                    'id': f"chunk_{chunk_id}",
                    'content': combined_content,
                    'start_time': start_time,
                    'end_time': end_time,
                    'timestamp': self._format_timestamp(start_time),
                    'duration': end_time - start_time
                }
                chunks.append(chunk)
                print(f"    ✅ chunk_{chunk_id} created (content_len={len(combined_content)})")
                chunk_id += 1
            
            # FIX: Properly advance start_time
            start_time += chunk_duration - overlap  # This was the bug!
            
            # Safety check to prevent infinite loops
            if len(chunks) > 1000:  # Reasonable upper limit
                print(f"⚠️  Safety break: Too many chunks ({len(chunks)}), stopping")
                break
        
        print(f"✅ Created {len(chunks)} temporal chunks")
        return chunks
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds to MM:SS format"""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def store_chunks(self, chunks: List[Dict], video_info: Dict):
        """Store chunks in vector database"""
        print("💾 Storing chunks in vector database...")
        
        # Clear existing collection
        try:
            self.chroma_client.delete_collection(self.collection_name)
        except:
            pass
        
        self.collection = self.chroma_client.create_collection(
            name=self.collection_name,
            metadata={"description": "Video RAG temporal chunks"}
        )
        
        # Prepare data for storage
        documents = []
        embeddings = []
        metadatas = []
        ids = []
        
        for chunk in chunks:
            documents.append(chunk['content'])
            metadatas.append({
                'start_time': chunk['start_time'],
                'end_time': chunk['end_time'],
                'timestamp': chunk['timestamp'],
                'duration': chunk['duration']
            })
            ids.append(chunk['id'])

        # Create embeddings in batch using OpenAI
        try:
            print(f"   ⏳ Creating embeddings for {len(documents)} documents using {self.embedding_model}...")
            emb_start = time.time()
            embedding_response = self.client.with_options(timeout=120.0).embeddings.create(
                model=self.embedding_model or "text-embedding-3-small",
                input=documents
            )
            embeddings = [item.embedding for item in embedding_response.data]
            emb_elapsed = (time.time() - emb_start) * 1000
            print(f"   ✅ Embeddings created in {emb_elapsed:.0f} ms (dim={len(embeddings[0]) if embeddings else 0})")
        except Exception as e:
            print(f"❌ Error creating embeddings: {e}")
            return
        
        # Store in ChromaDB
        print(f"   ⏳ Inserting documents into ChromaDB collection '{self.collection_name}'...")
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"✅ Stored {len(chunks)} chunks in vector database")
    
    def query(self, question: str, top_k: int = 3) -> Dict:
        """Query the video RAG system"""
        print(f"\n🔍 Processing query: '{question}'")
        
        # Create query embedding using OpenAI
        try:
            print("   ⏳ Creating query embedding...")
            q_start = time.time()
            query_embedding_resp = self.client.with_options(timeout=30.0).embeddings.create(
                model=self.embedding_model or "text-embedding-3-small",
                input=question
            )
            query_embedding = query_embedding_resp.data[0].embedding
            print(f"   ✅ Query embedding ready in {(time.time()-q_start)*1000:.0f} ms")
        except Exception as e:
            print(f"❌ Error creating query embedding: {e}")
            return {
                'question': question,
                'answer': "Error creating query embedding",
                'sources': [],
                'timestamp': datetime.now().isoformat()
            }
        
        # Search vector database
        print(f"   🔎 Querying vector store (top_k={top_k})...")
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        print("   ✅ Retrieved results from vector store")
        
        # Extract relevant chunks
        relevant_chunks = []
        for i in range(len(results['documents'][0])):
            chunk = {
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i] if 'distances' in results else 0,
                'timestamp': results['metadatas'][0][i]['timestamp']
            }
            relevant_chunks.append(chunk)
        if relevant_chunks:
            print("   📌 Top results:")
            for i, rc in enumerate(relevant_chunks, 1):
                preview_text = rc['content'][:60].replace('\n', ' ')
                print(f"     {i}. ts={rc['timestamp']} distance={rc.get('distance', 0):.4f} preview='{preview_text}...'")
        
        # Generate response
        context = self._build_context(relevant_chunks)
        print("   🧠 Generating final answer with LLM...")
        response = self._generate_response(question, context, relevant_chunks)
        
        return {
            'question': question,
            'answer': response,
            'sources': relevant_chunks,
            'timestamp': datetime.now().isoformat()
        }
    
    def _build_context(self, chunks: List[Dict]) -> str:
        """Build context from relevant chunks"""
        context = ""
        for i, chunk in enumerate(chunks):
            context += f"[Timestamp {chunk['timestamp']}]:\n"
            context += f"{chunk['content']}\n\n"
        return context
    
    def _generate_response(self, question: str, context: str, sources: List[Dict]) -> str:
        """Generate response using OpenAI"""
        try:
            # Create timestamp references
            timestamp_refs = [src['timestamp'] for src in sources]
            
            system_prompt = f"""You are a helpful video content assistant. Answer the user's question based on the provided video content context. 

IMPORTANT RULES:
1. Base your answer ONLY on the provided context from the video
2. Include specific timestamp references in your response (e.g., "At 02:30, the video shows...")
3. If the context doesn't contain enough information, say so clearly
4. Be concise but comprehensive
5. Reference visual elements when mentioned in the context

Available timestamps: {', '.join(timestamp_refs)}"""

            user_prompt = f"""Video Content Context:
{context}

Question: {question}

Please provide a detailed answer with timestamp references."""

            print(f"     ⏳ Calling chat completion (model=gpt-4o). Context chars={len(context)}")
            start = time.time()
            response = self.client.with_options(timeout=60.0).chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=500
            )
            elapsed = (time.time() - start) * 1000
            print(f"     ✅ Chat completion received in {elapsed:.0f} ms")
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating response: {e}"
    
    def process_video(
        self,
        video_input: str,
        frame_interval: int = 30,
        chunk_duration: int = 30,
        overlap: int = 5,
    ) -> bool:
        """Main processing pipeline.

        Args:
            video_input: YouTube URL or local file path.
            frame_interval: Seconds between extracted key frames.
            chunk_duration: Seconds per temporal chunk.
            overlap: Seconds of overlap between consecutive chunks.
        """
        print("🎬 Starting video processing pipeline...")
        start_time = time.time()
        
        # Determine if input is URL or file path
        if video_input.startswith(('http://', 'https://', 'www.')):
            print("👉 Detected URL input; starting download...")
            video_path = self.download_youtube_video(video_input)
            if not video_path:
                return False
        else:
            if not os.path.exists(video_input):
                print(f"❌ Video file not found: {video_input}")
                return False
            video_path = video_input
        
        try:
            # Step 1: Extract audio
            print("➡️  Step 1/5: Extracting audio...")
            audio_path = self.extract_audio(video_path)
            if not audio_path:
                return False
            
            # Step 2: Transcribe audio
            print("➡️  Step 2/5: Transcribing audio...")
            transcription = self.transcribe_audio(audio_path)
            if not transcription:
                return False
            
            # Step 3: Extract key frames
            print("➡️  Step 3/5: Extracting key frames...")
            frames = self.extract_key_frames(video_path, interval=frame_interval)
            
            # Step 4: Create temporal chunks
            print("➡️  Step 4/5: Creating temporal chunks...")
            chunks = self.create_temporal_chunks(
                transcription,
                frames,
                chunk_duration=chunk_duration,
                overlap=overlap,
            )
            
            # Step 5: Store in vector database
            print("➡️  Step 5/5: Storing chunks in vector database...")
            video_info = {'path': video_path, 'processed_at': datetime.now().isoformat()}
            self.store_chunks(chunks, video_info)
            
            processing_time = time.time() - start_time
            print(f"\n✅ Video processing complete in {processing_time:.1f} seconds")
            print(f"📊 Ready to answer questions about the video content!")
            
            return True
            
        except Exception as e:
            print(f"❌ Error processing video: {e}")
            return False
        
        finally:
            # Cleanup
            if self.temp_dir and os.path.exists(self.temp_dir):
                shutil.rmtree(self.temp_dir)
    
    def interactive_chat(self):
        """Start interactive chat session"""
        print("\n" + "="*60)
        print("🤖 VIDEO RAG CHAT SESSION")
        print("="*60)
        print("Ask questions about the video content!")
        print("Type 'quit', 'exit', or 'q' to end the session")
        print("Type 'help' for tips on asking good questions")
        print("-" * 60)
        
        while True:
            try:
                question = input("\n💬 Your question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if question.lower() == 'help':
                    print("""
📝 Tips for better questions:
• "What is explained at the beginning?"
• "Summarize the main points"
• "What visual elements are shown around 2:30?"
• "How does the speaker explain [concept]?"
• "What happens in the middle section?"
                    """)
                    continue
                
                if not question:
                    continue
                
                # Process query
                result = self.query(question)
                
                # Display response
                print(f"\n🤖 Answer:")
                print("-" * 40)
                print(result['answer'])
                
                print(f"\n📍 Sources:")
                print("-" * 40)
                for i, source in enumerate(result['sources'], 1):
                    timestamp = source['metadata']['timestamp']
                    distance = source.get('distance', 0)
                    print(f"{i}. [{timestamp}] (relevance: {1-distance:.2f})")
                    preview = source['content'][:100].replace('\n', ' ')
                    print(f"   Preview: {preview}...")
                    print()
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")


def main():
    """Main function"""
    print("🎬 Video RAG System - Terminal Version")
    print("=====================================")
    
    # Get OpenAI API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        api_key = input("🔑 Enter your OpenAI API key: ").strip()
        if not api_key:
            print("❌ OpenAI API key is required")
            sys.exit(1)
    
    # Initialize system
    try:
        rag_system = VideoRAGSystem(api_key)
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        sys.exit(1)
    
    # Determine video input source (YouTube URL or local file path)
    default_local_video = "/Users/spandansamiran/PycharmProjects/lambda_testing/HarrisburgAssignments/ISEM770/video_rag/financial_advice.mp4"
    env_video_input = os.getenv("VIDEO_INPUT", "").strip()
    cli_video_input = sys.argv[1].strip() if len(sys.argv) > 1 else ""

    video_input = cli_video_input or env_video_input or default_local_video
    print(f"🎯 Using video input: {video_input}")

    # If it's a local path, verify existence now (URLs will be downloaded later)
    if not video_input.startswith(("http://", "https://", "www.")):
        if not os.path.exists(video_input):
            print(f"❌ Local video file not found: {video_input}")
            print("   Tip: Pass a YouTube URL or file path as an argument, e.g.:")
            print("        python video_rag_handler.py https://youtube.com/watch?v=... ")
            print("        python video_rag_handler.py /path/to/video.mp4 ")
            print("   Or set env VIDEO_INPUT=<url_or_path>")
            sys.exit(1)
    
    # Process video
    success = rag_system.process_video(video_input)
    if not success:
        print("❌ Failed to process video")
        sys.exit(1)
    
    # Start interactive chat
    rag_system.interactive_chat()


if __name__ == "__main__":
    main()