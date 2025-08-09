#!/usr/bin/env python3
"""
Generate a Video RAG Evaluation Dataset (30 Q&A, including multimodal/visual questions).

- Hardcoded video: https://www.youtube.com/watch?v=4j2emMn7UaI
- Extract frames every 20 seconds
- Use GPT model: gpt-5-2025-08-07 for visual understanding and dataset generation
- Output follows the same schema as skincare_evaluation_dataset.json
"""

import os
import sys
import json
import time
import random
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


HARD_CODED_YOUTUBE_URL = "https://www.youtube.com/watch?v=4j2emMn7UaI"
TARGET_MODEL = "gpt-4o"


def _safe_import_video_rag_system() -> Any:
    """Attempt to import VideoRAGSystem from several likely paths."""
    current_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    try:
        from HarrisburgAssignments.ISEM770.video_rag.video_rag_handler import VideoRAGSystem  # type: ignore
        return VideoRAGSystem
    except Exception:
        pass

    try:
        from ISEM770.video_rag.video_rag_handler import VideoRAGSystem  # type: ignore
        return VideoRAGSystem
    except Exception:
        pass

    try:
        from .video_rag_handler import VideoRAGSystem  # type: ignore
        return VideoRAGSystem
    except Exception:
        pass

    try:
        from video_rag_handler import VideoRAGSystem  # type: ignore
        return VideoRAGSystem
    except Exception as e:
        raise ImportError(
            "Unable to import VideoRAGSystem. Ensure the project is executed from the repository root"
        ) from e


class VideoEvaluationDatasetGenerator:
    """Generates a 30-question evaluation dataset from a YouTube video.

    Steps:
    1) Download the hardcoded video
    2) Extract audio + transcribe
    3) Extract key frames every 10 seconds
    4) Analyze frames with TARGET_MODEL to produce visual descriptions
    5) Ask TARGET_MODEL to generate a structured 30-QA dataset with mixed audio/visual
    """

    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.VideoRAGSystem = _safe_import_video_rag_system()
        self.video_rag = self.VideoRAGSystem(api_key)

        # Ensure ffmpeg-python is available for audio compression
        try:
            import ffmpeg  # noqa: F401
            self._ffmpeg_available = True
        except Exception:
            try:
                os.system("pip install ffmpeg-python > /dev/null 2>&1")
                import ffmpeg  # noqa: F401
                self._ffmpeg_available = True
            except Exception:
                self._ffmpeg_available = False

    def _responses_create_with_retry(
        self,
        input_payload: Any,
        model: str = TARGET_MODEL,
        timeout_seconds: int = 300,
        max_retries: int = 3,
        sleep_base: float = 2.0,
    ) -> Any:
        """Call Responses API with retries on timeouts and transient errors."""
        last_err: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                return self.client.with_options(timeout=timeout_seconds).responses.create(
                    model=model,
                    input=input_payload,
                )
            except Exception as e:
                last_err = e
                # Exponential backoff
                sleep_for = sleep_base * (2 ** (attempt - 1))
                print(f"Responses.create failed (attempt {attempt}/{max_retries}): {e}. Retrying in {sleep_for:.1f}s...")
                time.sleep(sleep_for)
        # If all retries exhausted, re-raise
        if last_err:
            raise last_err
        raise RuntimeError("Unknown error calling Responses API")

    def _collect_transcript_chunk(
        self,
        transcription: Dict[str, Any],
        start_ts: float,
        end_ts: float,
        max_chars: int = 2500,
    ) -> str:
        """Collect transcript text overlapping the [start_ts, end_ts] window."""
        pieces: List[str] = []
        for seg in transcription.get("segments", []) or []:
            s = seg.get("start", 0.0)
            e = seg.get("end", 0.0)
            if s <= end_ts and e >= start_ts:
                txt = (seg.get("text") or "").strip()
                if txt:
                    pieces.append(txt)
        chunk = " ".join(pieces).strip()
        if len(chunk) > max_chars:
            return chunk[:max_chars] + "..."
        return chunk

    def _generate_single_qa_for_section(
        self,
        transcript_chunk: str,
        frames_sublist: List[Tuple[float, str]],
    ) -> Optional[Dict[str, Any]]:
        """Generate a single QA item using a transcript chunk and 3-4 sequential frames."""
        # Prepare content: instruction + transcript + images with timestamps
        content: List[Dict[str, Any]] = []
        # Instruction
        available_ts = [f"{int(ts//60):02d}:{int(ts%60):02d}" for ts, _ in frames_sublist]
        content.append(
            {
                "type": "input_text",
                "text": (
                    "Create ONE evaluation question-answer pair as JSON object with keys: "
                    "question, ground_truth, category, difficulty, answer_type, video_time_hint. "
                    "- Base it ONLY on the transcript chunk and the images provided. "
                    "- The question should be answerable from this context. "
                    "- Choose category from {audio_content, visual_content, temporal_events, combined_multimodal}. "
                    "- Use video_time_hint within the range of available timestamps: "
                    f"{', '.join(available_ts)}. "
                    "- Keep ground_truth concise. "
                    "- Output ONLY the JSON object, without code fences."
                ),
            }
        )
        # Transcript chunk
        content.append({"type": "input_text", "text": f"Transcript chunk:\n{transcript_chunk}"})
        # Images
        for ts, path in frames_sublist:
            mm = int(ts // 60)
            ss = int(ts % 60)
            b64 = self._encode_image_for_prompt(path)
            content.append({"type": "input_text", "text": f"Frame {mm:02d}:{ss:02d}"})
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})

        try:
            response = self._responses_create_with_retry(
                input_payload=[{"role": "user", "content": content}],
                model=TARGET_MODEL,
                timeout_seconds=180,
                max_retries=3,
            )
            txt = (getattr(response, "output_text", "") or "").strip()
            if txt.startswith("```json"):
                txt = txt[7:]
            if txt.endswith("```"):
                txt = txt[:-3]
            txt = txt.strip()
            data = json.loads(txt)
            if not isinstance(data, dict):
                return None
            # Normalize required keys
            for k in ["question", "ground_truth", "category", "difficulty", "answer_type"]:
                if k not in data:
                    return None
            # Ensure video_time_hint exists
            if "video_time_hint" not in data or not data["video_time_hint"]:
                data["video_time_hint"] = f"{available_ts[0]}-{available_ts[-1]}"
            return data
        except Exception as e:
            print(f"Section QA generation failed: {e}")
            return None

    def _encode_image_for_prompt(self, frame_path: str, max_width: int = 640, quality: int = 70) -> str:
        """Resize/compress image to reduce payload, return base64 data URI string content."""
        import base64
        from io import BytesIO
        try:
            from PIL import Image  # pillow
        except Exception:
            # Fallback to raw encoding if Pillow not available
            with open(frame_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")

        try:
            with Image.open(frame_path) as img:
                img = img.convert("RGB")
                w, h = img.size
                if w > max_width:
                    new_h = int(h * (max_width / float(w)))
                    img = img.resize((max_width, new_h))
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=quality, optimize=True)
                return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception:
            with open(frame_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")

    def _analyze_frames_batched(self, frames: List[Tuple[float, str]], batch_size: int = 8) -> List[Tuple[float, str]]:
        """Analyze frames in batches to reduce API calls and speed up processing.

        Returns list of (timestamp, description).
        """
        results: List[Tuple[float, str]] = []
        total = len(frames)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = frames[start:end]
            print(f"  Analyzing frames {start+1}-{end}/{total} with {TARGET_MODEL}...")

            # Build content with instruction then pairs of (timestamp text, image)
            content: List[Dict[str, Any]] = [
                {
                    "type": "input_text",
                    "text": (
                        "You will receive multiple video frames. For each frame, produce a concise description "
                        "(<= 60 words) focusing on text/titles, diagrams/charts, people/actions, and key visual "
                        "elements. Include important on-screen text. Return ONLY JSON array, each item as "
                        "{\"timestamp\": \"MM:SS\", \"description\": \"...\"} in the SAME ORDER."
                    ),
                }
            ]

            for ts, path in batch:
                mm = int(ts // 60)
                ss = int(ts % 60)
                b64 = self._encode_image_for_prompt(path)
                content.append({"type": "input_text", "text": f"Frame timestamp: {mm:02d}:{ss:02d}"})
                content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})

            try:
                response = self._responses_create_with_retry(
                    input_payload=[{"role": "user", "content": content}],
                    model=TARGET_MODEL,
                    timeout_seconds=300,
                    max_retries=3,
                )
                output = (getattr(response, "output_text", "") or "").strip()
                # Parse JSON array
                import json as _json
                if output.startswith("```json"):
                    output = output[7:]
                if output.endswith("```"):
                    output = output[:-3]
                output = output.strip()
                arr = _json.loads(output)
                # Map back to timestamps in order; if lengths mismatch, fallback to pairing order
                if isinstance(arr, list) and len(arr) == len(batch):
                    for (ts, _), item in zip(batch, arr):
                        desc = item.get("description") if isinstance(item, dict) else str(item)
                        results.append((ts, desc or ""))
                else:
                    # Fallback: split by lines or heuristic
                    lines = [l for l in output.splitlines() if l.strip()]
                    for i, (ts, _) in enumerate(batch):
                        results.append((ts, lines[i] if i < len(lines) else ""))
            except Exception as e:
                # On error, push placeholders
                for ts, _ in batch:
                    results.append((ts, f"Visual content around this time (analysis error: {e})"))

        return results

    def _generate_dataset_json(
        self,
        transcript_text: str,
        frame_descriptions: List[Tuple[float, str]],
        video_url: str,
    ) -> Dict[str, Any]:
        """Use the TARGET_MODEL to generate the final dataset JSON."""
        # Build compact transcript (limit length for prompt safety)
        compact_transcript = transcript_text.strip()
        if len(compact_transcript) > 6000:
            compact_transcript = compact_transcript[:6000] + "..."

        # Build visual context block
        visual_blocks = []
        for ts, desc in frame_descriptions:
            mm = int(ts // 60)
            ss = int(ts % 60)
            # truncate per-frame description to reduce payload
            trimmed = (desc or "").strip()
            if len(trimmed) > 220:
                trimmed = trimmed[:220] + "..."
            visual_blocks.append(f"[{mm:02d}:{ss:02d}] {trimmed}")

        # Limit number of frames passed to generation to avoid timeouts (sample evenly)
        max_frames_for_prompt = 40
        if len(visual_blocks) > max_frames_for_prompt:
            step = len(visual_blocks) / float(max_frames_for_prompt)
            indices = [int(i * step) for i in range(max_frames_for_prompt)]
            sampled_blocks = [visual_blocks[i] for i in indices]
        else:
            sampled_blocks = visual_blocks
        visual_context = "\n".join(sampled_blocks)

        prompt = (
            "You are an expert evaluator dataset creator for a Video RAG system. "
            "Produce a JSON dataset of 30 questions that a retrieval system can answer from the video content.\n\n"
            "Create a JSON object following this exact schema:\n"
            "{\n"
            "  \"evaluation_dataset\": {\n"
            "    \"description\": \"<one sentence about the dataset>\",\n"
            "    \"total_questions\": 30,\n"
            f"    \"video_source\": \"{video_url}\",\n"
            "    \"question_categories\": {\n"
            "      \"audio_content\": <int>,\n"
            "      \"visual_content\": <int>,\n"
            "      \"temporal_events\": <int>,\n"
            "      \"combined_multimodal\": <int>\n"
            "    },\n"
            "    \"questions\": [\n"
            "      {\n"
            "        \"id\": <1..30>,\n"
            "        \"category\": \"audio_content\"|\"visual_content\"|\"temporal_events\"|\"combined_multimodal\",\n"
            "        \"question\": \"<clear question>\",\n"
            "        \"ground_truth\": \"<concise answer based on the transcript and/or visuals>\",\n"
            "        \"difficulty\": \"easy\"|\"medium\"|\"hard\",\n"
            "        \"answer_type\": \"factual\"|\"factual_list\"|\"factual_structured\"|\"conceptual\"|\"comparative\"|\"temporal\",\n"
            "        \"video_time_hint\": \"<MM:SS or MM:SS-MM:SS when relevant, else omit or null>\"\n"
            "      },\n"
            "      ... (total 30)\n"
            "    ]\n"
            "  }\n"
            "}\n\n"
            "Important requirements:\n"
            "- Include at least 8 questions that require visual understanding (visual_content or combined_multimodal)\n"
            "- Include at least 5 temporal questions that hinge on events at certain times (temporal_events)\n"
            "- Ensure every question is answerable from the provided transcript and/or visual descriptions below\n"
            "- Use concise ground_truth that a grader can match against system responses\n"
            "- Vary difficulty and answer_type across the 30 items\n"
            "- For visual/temporal questions, set video_time_hint referencing timestamps\n\n"
            "Transcript (truncated if long):\n" + compact_transcript + "\n\n"
            "Visual frame descriptions (every ~10s):\n" + visual_context
        )

        response = self._responses_create_with_retry(
            input_payload=prompt,
            model=TARGET_MODEL,
            timeout_seconds=300,
            max_retries=3,
        )

        content = (getattr(response, "output_text", "") or "").strip()
        # Strip possible code fences
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        try:
            data = json.loads(content)
        except Exception as e:
            # Fallback: wrap into expected structure if model returned only questions
            data = {"evaluation_dataset": {"description": "Auto-generated video evaluation dataset", "total_questions": 0, "video_source": video_url, "question_categories": {}, "questions": []}}
        return data

    def run(self, output_path: Optional[str] = None) -> str:
        print("Starting generation of video evaluation dataset...")
        print(f"Video: {HARD_CODED_YOUTUBE_URL}")

        # 1) Download video
        video_path = self.video_rag.download_youtube_video(HARD_CODED_YOUTUBE_URL)
        if not video_path:
            raise RuntimeError("Failed to download the YouTube video")

        # 2) Extract + compress + transcribe audio
        audio_path = self.video_rag.extract_audio(video_path)
        if not audio_path:
            raise RuntimeError("Failed to extract audio from video")

        # Compress audio if too large (e.g., WAV may exceed Whisper limits)
        audio_path = self._maybe_compress_audio(audio_path)

        transcription = self.video_rag.transcribe_audio(audio_path)
        if not transcription:
            raise RuntimeError("Failed to transcribe audio")
        transcript_text = transcription.get("text", "") or ""

        # 3) Extract frames every 20 seconds
        frames = self.video_rag.extract_key_frames(video_path, interval=20)
        # 4) Generate 30 Q&A items by sampling sequential 3-4 frame sections
        print("Generating 30 Q&A items from randomized sections...")
        qa_items: List[Dict[str, Any]] = []
        seen_questions: set = set()

        if len(frames) < 4:
            raise RuntimeError("Not enough frames extracted to generate sections")

        max_attempts = 80
        attempts = 0
        while len(qa_items) < 30 and attempts < max_attempts:
            attempts += 1
            # Choose group size 3 or 4
            group_size = random.choice([3, 4])
            if len(frames) < group_size:
                group_size = min(len(frames), 3)
            max_start = max(0, len(frames) - group_size)
            start_idx = random.randint(0, max_start)
            frames_sub = frames[start_idx:start_idx + group_size]
            start_ts = frames_sub[0][0]
            end_ts = frames_sub[-1][0]

            # Expand window a bit around frames for transcript
            transcript_chunk = self._collect_transcript_chunk(
                transcription,
                max(0.0, start_ts - 15.0),
                end_ts + 15.0,
                max_chars=2500,
            )
            if not transcript_chunk:
                continue

            qa = self._generate_single_qa_for_section(transcript_chunk, frames_sub)
            if not qa:
                continue
            q_text = qa.get("question", "").strip()
            if not q_text or q_text in seen_questions:
                continue
            seen_questions.add(q_text)
            qa_items.append(qa)

        # 5) Build dataset object
        dataset = {
            "evaluation_dataset": {
                "description": "Auto-generated evaluation dataset from randomized video sections (multimodal).",
                "total_questions": len(qa_items),
                "video_source": HARD_CODED_YOUTUBE_URL,
                "question_categories": {},
                "questions": [],
            }
        }

        # Assign IDs and finalize
        for i, item in enumerate(qa_items, start=1):
            item["id"] = i
            dataset["evaluation_dataset"]["questions"].append(item)

        # Ensure exactly 30 items (pad if short)
        if len(dataset["evaluation_dataset"]["questions"]) < 30:
            missing = 30 - len(dataset["evaluation_dataset"]["questions"]) 
            base_id = len(dataset["evaluation_dataset"]["questions"]) 
            for i in range(missing):
                dataset["evaluation_dataset"]["questions"].append({
                    "id": base_id + i + 1,
                    "category": "audio_content",
                    "question": "Summarize the key message in this section.",
                    "ground_truth": (transcript_text[:160] + "...") if transcript_text else "",
                    "difficulty": "easy",
                    "answer_type": "conceptual",
                    "video_time_hint": None,
                })
        dataset["evaluation_dataset"]["total_questions"] = 30

        # Write output
        if not output_path:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(
                os.path.dirname(__file__), f"video_generated_evaluation_dataset_{ts}.json"
            )

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        print(f"\nDataset written to: {output_path}")
        return output_path

    def _maybe_compress_audio(self, input_path: str, target_bitrate: str = "64k") -> str:
        """Compress audio to MP3 mono 16kHz to avoid size limits; returns output path if successful."""
        try:
            size_bytes = os.path.getsize(input_path)
        except Exception:
            size_bytes = 0

        # If under ~24MB, keep original
        if size_bytes and size_bytes < 24 * 1024 * 1024:
            return input_path

        if not self._ffmpeg_available:
            # ffmpeg not available; proceed with original (may fail)
            return input_path

        # Compress using ffmpeg to MP3 64k, mono, 16kHz
        try:
            import ffmpeg  # type: ignore
            output_path = os.path.join(os.path.dirname(input_path), "audio_compressed.mp3")
            (
                ffmpeg
                .input(input_path)
                .output(
                    output_path,
                    acodec='libmp3lame',
                    audio_bitrate=target_bitrate,
                    ac=1,
                    ar=16000,
                    loglevel='error'
                )
                .overwrite_output()
                .run(quiet=True)
            )
            # If compression produced a file, use it
            if os.path.exists(output_path):
                return output_path
            return input_path
        except Exception:
            return input_path


def main():
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return

    try:
        generator = VideoEvaluationDatasetGenerator(api_key)
        path = generator.run(output_path=None)
        print(f"Generation complete. File: {path}")
    except Exception as e:
        print(f"Error generating dataset: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

