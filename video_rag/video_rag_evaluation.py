import os
import sys
import json
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


def _safe_import_video_rag_system() -> Any:
    """Attempt to import VideoRAGSystem from several likely paths."""
    # Ensure project root is on sys.path
    current_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Try a few import paths gracefully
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

    # Last resort: same directory import when executed from within the folder
    try:
        from video_rag_handler import VideoRAGSystem  # type: ignore
        return VideoRAGSystem
    except Exception as e:
        raise ImportError(
            "Unable to import VideoRAGSystem. Ensure the project is executed from the repository root"
        ) from e


class VideoRAGEvaluator:
    """
    Video RAG evaluation utility.

    - Processes a video via VideoRAGSystem
    - Answers a batch of questions
    - Uses an LLM-based judge to compare answers against ground truth
    - Produces detailed JSON results and summary statistics

    Expected dataset schema (JSON):
    {
      "evaluation_dataset": {
        "description": "...",
        "questions": [
          {
            "id": 1,
            "category": "...",
            "question": "...",
            "ground_truth": "...",
            "difficulty": "easy|medium|hard",
            "answer_type": "factual|conceptual|...",
            "video_time_hint": "optional, e.g., 02:30"
          },
          ...
        ]
      }
    }
    """

    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.VideoRAGSystem = _safe_import_video_rag_system()
        self.video_rag: Optional[Any] = None

    def _parse_timestamp_to_seconds(self, ts: Optional[str]) -> Optional[float]:
        """Parse MM:SS timestamp string to seconds. Returns None if invalid or missing."""
        if not ts or not isinstance(ts, str):
            return None
        try:
            parts = ts.strip().split(":")
            if len(parts) != 2:
                return None
            minutes = int(parts[0])
            seconds = int(parts[1])
            if minutes < 0 or seconds < 0 or seconds >= 60:
                return None
            return float(minutes * 60 + seconds)
        except Exception:
            return None

    def _compute_temporal_alignment_score(self, hint_seconds: Optional[float], retrieved_seconds: List[float]) -> Tuple[Optional[float], Optional[float]]:
        """Compute temporal proximity score [0,1] and best absolute proximity in seconds.

        - If no hint provided, returns (None, None)
        - Score is 1.0 when within 0s, linearly decays to 0.0 at 30s distance
        """
        if hint_seconds is None or not retrieved_seconds:
            return None, None
        deltas = [abs(hint_seconds - s) for s in retrieved_seconds]
        best_delta = float(min(deltas)) if deltas else None
        if best_delta is None:
            return None, None
        score = max(0.0, 1.0 - (best_delta / 30.0))
        return float(score), float(best_delta)

    def evaluate_response_with_llm(
        self,
        query: str,
        rag_response: str,
        ground_truth: str,
        video_time_hint: Optional[str] = None,
        retrieved_timestamps: Optional[List[str]] = None,
        computed_temporal_score: Optional[float] = None,
        timestamp_proximity_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate RAG response against ground truth using LLM as judge with temporal criterion."""
        retrieved_timestamps = retrieved_timestamps or []

        temporal_section = (
            f"Video Time Hint: {video_time_hint}\n"
            f"Retrieved Timestamps: {', '.join(retrieved_timestamps) if retrieved_timestamps else '[]'}\n"
            f"Computed Temporal Alignment Score (0-1): {computed_temporal_score if computed_temporal_score is not None else 'null'}\n"
            f"Timestamp Proximity (seconds): {timestamp_proximity_seconds if timestamp_proximity_seconds is not None else 'null'}\n"
        )

        evaluation_prompt = f"""You are an expert evaluator for RAG (Retrieval-Augmented Generation) systems. 
Your task is to evaluate how well the AI response answers the given query compared to the ground truth answer.

Evaluation Criteria:
1. Accuracy: Is the information factually correct?
2. Completeness: Does it cover all important aspects from the ground truth?
3. Relevance: Does it directly address the query?
4. Clarity: Is the response clear and well-structured?
5. Temporal Alignment (if a time hint is provided): Assess how well the response aligns with the target video timestamp. Use the provided retrieved timestamps and the computed temporal alignment score as guidance.

Scoring:
- content_score (0.0 to 1.0): Based on criteria 1-4 only.
- temporal_score (0.0 to 1.0 or null): If a time hint is provided, rate timestamp alignment; otherwise set to null.
- final_score (0.0 to 1.0): If temporal_score is not null, compute as 0.7*content_score + 0.3*temporal_score. If temporal_score is null, final_score = content_score.

Query: {query}

Ground Truth Answer:
{ground_truth}

AI Response to Evaluate:
{rag_response}

Additional Temporal Context:
{temporal_section}

Provide your evaluation in the following JSON format (and only JSON):
{{
  "content_score": <float between 0.0 and 1.0>,
  "temporal_score": <float between 0.0 and 1.0 or null>,
  "final_score": <float between 0.0 and 1.0>,
  "reasoning": "<detailed explanation of the scoring>",
  "accuracy_assessment": "<assessment of factual accuracy>",
  "completeness_assessment": "<assessment of completeness>",
  "missing_information": "<list key information that's missing, if any>",
  "incorrect_information": "<list any incorrect information, if any>",
  "strengths": "<what the response did well>",
  "weaknesses": "<areas for improvement>"
}}
"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert evaluator. Respond only with valid JSON in the exact format requested."
                    },
                    {"role": "user", "content": evaluation_prompt}
                ],
                temperature=0.0
            )

            evaluation_text = (response.choices[0].message.content or "").strip()
            if evaluation_text.startswith("```json"):
                evaluation_text = evaluation_text[7:]
            if evaluation_text.endswith("```"):
                evaluation_text = evaluation_text[:-3]
            evaluation_text = evaluation_text.strip()

            evaluation_result = json.loads(evaluation_text)
            # Normalize and backfill fields
            content_score = float(evaluation_result.get("content_score", evaluation_result.get("score", 0.0)))
            temporal_score = evaluation_result.get("temporal_score", None)
            final_score = evaluation_result.get("final_score", None)

            # Clamp scores
            content_score = max(0.0, min(1.0, float(content_score)))
            if temporal_score is not None:
                try:
                    temporal_score = max(0.0, min(1.0, float(temporal_score)))
                except Exception:
                    temporal_score = None
            # If judge omitted temporal_score, fallback to computed_temporal_score provided by caller
            if temporal_score is None and computed_temporal_score is not None:
                try:
                    temporal_score = max(0.0, min(1.0, float(computed_temporal_score)))
                except Exception:
                    temporal_score = None

            if final_score is None:
                if temporal_score is None:
                    final_score = content_score
                else:
                    final_score = 0.7 * content_score + 0.3 * float(temporal_score)

            evaluation_result["content_score"] = content_score
            evaluation_result["temporal_score"] = temporal_score
            evaluation_result["final_score"] = max(0.0, min(1.0, float(final_score)))
            # Backward-compat: also expose as 'score'
            evaluation_result["score"] = evaluation_result["final_score"]
            return evaluation_result
        except Exception as e:
            return {
                "score": 0.0,
                "content_score": 0.0,
                "temporal_score": None,
                "final_score": 0.0,
                "reasoning": f"Evaluation failed due to error: {str(e)}",
                "accuracy_assessment": "Unable to assess",
                "completeness_assessment": "Unable to assess",
                "missing_information": "Unable to determine",
                "incorrect_information": "Unable to determine",
                "strengths": "Unable to determine",
                "weaknesses": "Unable to determine",
            }

    def _load_dataset(self, dataset: Optional[Dict[str, Any]] = None, dataset_path: Optional[str] = None) -> Dict[str, Any]:
        if dataset is not None:
            return dataset
        if not dataset_path:
            raise ValueError("Either dataset or dataset_path must be provided")
        with open(dataset_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _summary_stats(self, questions: List[Dict[str, Any]], scores: List[float]) -> Dict[str, Any]:
        # By category
        category_scores: Dict[str, List[float]] = {}
        for q, s in zip(questions, scores):
            cat = q.get("category", "uncategorized")
            category_scores.setdefault(cat, []).append(s)

        category_perf = {
            cat: {
                "mean_score": float(np.mean(vals)) if vals else 0.0,
                "question_count": len(vals),
                "best_score": float(np.max(vals)) if vals else 0.0,
                "worst_score": float(np.min(vals)) if vals else 0.0,
            }
            for cat, vals in category_scores.items()
        }

        # By difficulty
        difficulty_scores: Dict[str, List[float]] = {}
        for q, s in zip(questions, scores):
            diff = q.get("difficulty", "unknown")
            difficulty_scores.setdefault(diff, []).append(s)

        difficulty_perf = {
            diff: {
                "mean_score": float(np.mean(vals)) if vals else 0.0,
                "question_count": len(vals),
            }
            for diff, vals in difficulty_scores.items()
        }

        # By answer type
        type_scores: Dict[str, List[float]] = {}
        for q, s in zip(questions, scores):
            a_type = q.get("answer_type", "unknown")
            type_scores.setdefault(a_type, []).append(s)

        type_perf = {
            t: {"mean_score": float(np.mean(vals)) if vals else 0.0, "question_count": len(vals)}
            for t, vals in type_scores.items()
        }

        return {
            "overall_performance": {
                "mean_score": float(np.mean(scores)) if scores else 0.0,
                "median_score": float(np.median(scores)) if scores else 0.0,
                "std_score": float(np.std(scores)) if scores else 0.0,
                "min_score": float(np.min(scores)) if scores else 0.0,
                "max_score": float(np.max(scores)) if scores else 0.0,
                "questions_above_08": int(sum(1 for s in scores if s >= 0.8)),
                "questions_above_06": int(sum(1 for s in scores if s >= 0.6)),
                "questions_below_04": int(sum(1 for s in scores if s < 0.4)),
            },
            "category_performance": category_perf,
            "difficulty_analysis": difficulty_perf,
            "answer_type_analysis": type_perf,
        }

    def batch_evaluate(
        self,
        video_input: str,
        dataset: Optional[Dict[str, Any]] = None,
        dataset_path: Optional[str] = None,
        top_k: int = 3,
        output_path: Optional[str] = None,
    ) -> str:
        """
        Process the video, answer questions, and evaluate with LLM judge.

        Returns the path to the results JSON file.
        """
        # Initialize Video RAG
        self.video_rag = self.VideoRAGSystem(os.getenv("OPENAI_API_KEY", ""))

        # Process video into vector store
        ok = self.video_rag.process_video(video_input)
        if not ok:
            raise RuntimeError("Failed to process the provided video input")

        # Load dataset
        dataset_obj = self._load_dataset(dataset=dataset, dataset_path=dataset_path)
        questions = dataset_obj.get("evaluation_dataset", {}).get("questions", [])
        if not questions:
            raise ValueError("Dataset contains no questions under evaluation_dataset.questions")

        # Prepare output path
        if not output_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"video_rag_evaluation_results_{timestamp}.json"

        print(f"Starting video RAG evaluation on {len(questions)} questions...")
        print(f"Results will be saved to: {output_path}")

        results: Dict[str, Any] = {
            "evaluation_metadata": {
                "video_input": video_input,
                "total_questions": len(questions),
                "evaluation_timestamp": datetime.now().isoformat(),
                "retrieval_k": top_k,
                "dataset_source": dataset_path or "in-memory-dataset",
                "video_rag_config": {
                    "embedding_model": getattr(self.video_rag, "embedding_model", None),
                },
            },
            "individual_results": [],
            "summary_statistics": {},
        }

        scores: List[float] = []

        for idx, q in enumerate(questions, start=1):
            q_text = q.get("question", "")
            print(f"\nProcessing Q{idx}/{len(questions)}: {q_text[:60]}...")

            # Query video rag
            rag_result = self.video_rag.query(q_text, top_k)

            # Temporal alignment prep
            video_time_hint_str: Optional[str] = q.get("video_time_hint")
            hint_seconds = self._parse_timestamp_to_seconds(video_time_hint_str)
            retrieved_seconds: List[float] = []
            retrieved_ts_labels: List[str] = []
            for src in rag_result.get("sources", []) or []:
                md = src.get("metadata", {}) or {}
                if "start_time" in md and isinstance(md.get("start_time"), (int, float)):
                    retrieved_seconds.append(float(md.get("start_time")))
                ts_label = md.get("timestamp") or src.get("timestamp")
                if isinstance(ts_label, str):
                    retrieved_ts_labels.append(ts_label)

            temporal_alignment_score, ts_proximity_sec = self._compute_temporal_alignment_score(
                hint_seconds, retrieved_seconds
            )

            # Evaluate against ground truth with temporal context
            evaluation = self.evaluate_response_with_llm(
                query=q_text,
                rag_response=rag_result.get("answer", ""),
                ground_truth=q.get("ground_truth", ""),
                video_time_hint=video_time_hint_str,
                retrieved_timestamps=retrieved_ts_labels,
                computed_temporal_score=temporal_alignment_score,
                timestamp_proximity_seconds=ts_proximity_sec,
            )

            scores.append(float(evaluation.get("score", 0.0)))

            # Record per-question result
            results["individual_results"].append(
                {
                    "question_id": q.get("id"),
                    "category": q.get("category"),
                    "difficulty": q.get("difficulty"),
                    "answer_type": q.get("answer_type"),
                    "video_time_hint": q.get("video_time_hint"),
                    "question": q_text,
                    "ground_truth": q.get("ground_truth"),
                    "rag_response": rag_result.get("answer"),
                    "sources_used": rag_result.get("sources", []),
                    "evaluation": evaluation,
                    "temporal_evaluation": {
                        "hint_seconds": hint_seconds,
                        "retrieved_seconds": retrieved_seconds,
                        "retrieved_timestamps": retrieved_ts_labels,
                        "timestamp_proximity_seconds": ts_proximity_sec,
                        "computed_temporal_alignment_score": temporal_alignment_score,
                    },
                    "query_metadata": {
                        "timestamp": rag_result.get("timestamp"),
                    },
                }
            )

            print(f"Score (final): {evaluation.get('final_score', evaluation.get('score', 0.0)):.2f} - {str(evaluation.get('reasoning',''))[:100]}...")

        # Summary
        results["summary_statistics"] = self._summary_stats(questions, scores)

        # Persist
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        # Console summary
        print("\n" + "=" * 60)
        print("VIDEO RAG EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Total Questions: {len(questions)}")
        if scores:
            print(f"Mean Score: {np.mean(scores):.3f}")
            print(f"Questions with Score ≥ 0.8: {sum(1 for s in scores if s >= 0.8)}/{len(scores)}")
            print(f"Questions with Score < 0.4: {sum(1 for s in scores if s < 0.4)}/{len(scores)}")
        print(f"\nResults saved to: {output_path}")

        return output_path


def run_complete_video_evaluation(
    video_input: str,
    evaluation_dataset_path: Optional[str],
    api_key: str,
    output_path: Optional[str] = None,
    retrieval_k: int = 3,
) -> str:
    """Convenience API to run full video RAG evaluation pipeline."""
    evaluator = VideoRAGEvaluator(api_key)
    return evaluator.batch_evaluate(
        video_input=video_input,
        dataset=None,
        dataset_path=evaluation_dataset_path,
        top_k=retrieval_k,
        output_path=output_path,
    )


def main():
    """CLI entrypoint for running video RAG evaluation.

    Environment variables (or CLI args) supported:
    - OPENAI_API_KEY
    Fill the variables below before running this file.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return

    # Fill these variables as needed before running
    # Examples:
    # video_input = "HarrisburgAssignments/ISEM770/video_rag/financial_advice.mp4"
    # dataset_path = "HarrisburgAssignments/ISEM770/final_project/skincare_evaluation_dataset.json"
    # output_path = "video_rag_eval_results.json"
    # top_k = 3
    video_input: str = "https://www.youtube.com/watch?v=4j2emMn7UaI"
    dataset_path: str = "/Users/spandansamiran/PycharmProjects/lambda_testing/HarrisburgAssignments/ISEM770/video_rag/video_generated_evaluation_dataset_20250808_211411.json"
    output_path: Optional[str] = None
    top_k: int = 3

    if not video_input or not dataset_path:
        print("Please set 'video_input' and 'dataset_path' variables at the top of main() before running.")
        print("Example video_input: HarrisburgAssignments/ISEM770/video_rag/financial_advice.mp4")
        print("Example dataset_path: HarrisburgAssignments/ISEM770/final_project/skincare_evaluation_dataset.json")
        return

    try:
        path = run_complete_video_evaluation(
            video_input=video_input,
            evaluation_dataset_path=dataset_path,
            api_key=api_key,
            output_path=output_path,
            retrieval_k=top_k,
        )
        print(f"\nEvaluation completed! Check results in: {path}")
    except Exception as e:
        print(f"Error running video RAG evaluation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

