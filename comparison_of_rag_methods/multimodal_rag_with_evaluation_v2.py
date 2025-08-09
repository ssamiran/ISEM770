import os
import io
import numpy as np
import json
import fitz
from PIL import Image
from openai import OpenAI
import base64
import re
import tempfile
import shutil
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import uuid
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class MultiModalVectorStore:
    """
    A simple vector store implementation for multi-modal content.
    """
    def __init__(self):
        self.vectors = []
        self.contents = []
        self.metadata = []
    
    def add_item(self, content, embedding, metadata=None):
        """Add an item to the vector store."""
        self.vectors.append(np.array(embedding))
        self.contents.append(content)
        self.metadata.append(metadata or {})
    
    def add_items(self, items, embeddings):
        """Add multiple items to the vector store."""
        for item, embedding in zip(items, embeddings):
            self.add_item(
                content=item["content"],
                embedding=embedding,
                metadata=item.get("metadata", {})
            )
    
    def similarity_search(self, query_embedding, k=5):
        """Find the most similar items to a query embedding."""
        if not self.vectors:
            return []
        
        query_vector = np.array(query_embedding)
        
        similarities = []
        for i, vector in enumerate(self.vectors):
            similarity = np.dot(query_vector, vector) / (np.linalg.norm(query_vector) * np.linalg.norm(vector))
            similarities.append((i, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for i in range(min(k, len(similarities))):
            idx, score = similarities[i]
            results.append({
                "content": self.contents[idx],
                "metadata": self.metadata[idx],
                "similarity": float(score)
            })
        
        return results


class MultiModalRAGSystemWithEvaluation:
    """Enhanced Multi-Modal RAG System with Batch Processing and Evaluation"""
    
    def __init__(self, api_key: str):
        """Initialize the RAG system with OpenAI client."""
        self.client = OpenAI(api_key=api_key)
        self.vector_store = None
        self.doc_info = {}
        self.is_ready = False
        self.evaluation_results = []
    
    def extract_content_from_pdf(self, pdf_path: str, output_dir: Optional[str] = None) -> Tuple[List[Dict], List[Dict]]:
        """Extract both text and images from a PDF file."""
        temp_dir = None
        if output_dir is None:
            temp_dir = tempfile.mkdtemp()
            output_dir = temp_dir
        else:
            os.makedirs(output_dir, exist_ok=True)
            
        text_data = []
        image_paths = []
        
        print(f"Extracting content from {pdf_path}...")
        
        try:
            with fitz.open(pdf_path) as pdf_file:
                for page_number in range(len(pdf_file)):
                    page = pdf_file[page_number]
                    
                    # Extract text
                    text = page.get_text().strip()
                    if text:
                        text_data.append({
                            "content": text,
                            "metadata": {
                                "source": pdf_path,
                                "page": page_number + 1,
                                "type": "text"
                            }
                        })
                    
                    # Extract images
                    image_list = page.get_images(full=True)
                    for img_index, img in enumerate(image_list):
                        xref = img[0]
                        base_image = pdf_file.extract_image(xref)
                        
                        if base_image:
                            image_bytes = base_image["image"]
                            image_ext = base_image["ext"]
                            
                            img_filename = f"page_{page_number+1}_img_{img_index+1}.{image_ext}"
                            img_path = os.path.join(output_dir, img_filename)
                            
                            with open(img_path, "wb") as img_file:
                                img_file.write(image_bytes)
                            
                            image_paths.append({
                                "path": img_path,
                                "metadata": {
                                    "source": pdf_path,
                                    "page": page_number + 1,
                                    "image_index": img_index + 1,
                                    "type": "image"
                                }
                            })
            
            print(f"Extracted {len(text_data)} text segments and {len(image_paths)} images")
            return text_data, image_paths
        
        except Exception as e:
            print(f"Error extracting content: {e}")
            if temp_dir and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
            raise
    
    def chunk_text(self, text_data: List[Dict], chunk_size: int = 1000, overlap: int = 200) -> List[Dict]:
        """Split text data into overlapping chunks."""
        chunked_data = []
        
        for item in text_data:
            text = item["content"]
            metadata = item["metadata"]
            
            if len(text) < chunk_size / 2:
                chunked_data.append({
                    "content": text,
                    "metadata": metadata
                })
                continue
            
            chunks = []
            for i in range(0, len(text), chunk_size - overlap):
                chunk = text[i:i + chunk_size]
                if chunk:
                    chunks.append(chunk)
            
            for i, chunk in enumerate(chunks):
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_index"] = i
                chunk_metadata["chunk_count"] = len(chunks)
                
                chunked_data.append({
                    "content": chunk,
                    "metadata": chunk_metadata
                })
        
        print(f"Created {len(chunked_data)} text chunks")
        return chunked_data
    
    def encode_image(self, image_path: str) -> str:
        """Encode an image file as base64."""
        with open(image_path, "rb") as image_file:
            encoded_image = base64.b64encode(image_file.read())
            return encoded_image.decode('utf-8')
    
    def generate_image_caption(self, image_path: str) -> str:
        """Generate a caption for an image using OpenAI's vision capabilities."""
        if not os.path.exists(image_path):
            return "Error: Image file not found"
        
        try:
            Image.open(image_path)
            base64_image = self.encode_image(image_path)
            
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an assistant specialized in describing images from academic papers. "
                        "Provide detailed captions for the image that capture key information. "
                        "If the image contains charts, tables, or diagrams, describe their content and purpose clearly. "
                        "Your caption should be optimized for future retrieval when people ask questions about this content."
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe this image in detail, focusing on its academic content:"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=300
            )
            
            caption = response.choices[0].message.content
            return caption
        
        except Exception as e:
            return f"Error generating caption: {str(e)}"
    
    def process_images(self, image_paths: List[Dict]) -> List[Dict]:
        """Process all images and generate captions."""
        image_data = []
        
        print(f"Generating captions for {len(image_paths)} images...")
        for i, img_item in enumerate(image_paths):
            print(f"Processing image {i+1}/{len(image_paths)}...")
            img_path = img_item["path"]
            metadata = img_item["metadata"]
            
            caption = self.generate_image_caption(img_path)
            
            image_data.append({
                "content": caption,
                "metadata": metadata,
                "image_path": img_path
            })
        
        return image_data
    
    def get_embedding(self, text: str, model: str = "text-embedding-3-small") -> List[float]:
        """Creates an embedding for the given text using OpenAI."""
        response = self.client.embeddings.create(model=model, input=text)
        return response.data[0].embedding
    
    def create_embeddings(self, texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
        """Create embeddings for the given texts."""
        if not texts:
            return []
            
        batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            response = self.client.embeddings.create(
                model=model,
                input=batch
            )
            
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def process_documents(self, pdf_paths: List[str], chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Process multiple documents for multi-modal RAG."""
        image_dir = "extracted_images"
        os.makedirs(image_dir, exist_ok=True)
        
        all_text_data = []
        all_image_paths = []
        
        # Process each PDF
        for pdf_path in pdf_paths:
            text_data, image_paths = self.extract_content_from_pdf(pdf_path, image_dir)
            all_text_data.extend(text_data)
            all_image_paths.extend(image_paths)
        
        # Chunk the extracted text
        chunked_text = self.chunk_text(all_text_data, chunk_size, chunk_overlap)
        
        # Process the extracted images to generate captions
        image_data = self.process_images(all_image_paths)
        
        # Combine all content items
        all_items = chunked_text + image_data
        
        # Extract content for embedding
        contents = [item["content"] for item in all_items]
        
        # Create embeddings for all content
        print("Creating embeddings for all content...")
        embeddings = self.create_embeddings(contents)
        
        # Build the vector store
        self.vector_store = MultiModalVectorStore()
        self.vector_store.add_items(all_items, embeddings)
        
        # Prepare document info
        self.doc_info = {
            "text_count": len(chunked_text),
            "image_count": len(image_data),
            "total_items": len(all_items),
            "processed_files": pdf_paths,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap
        }
        
        self.is_ready = True
        print(f"Added {len(all_items)} items to vector store ({len(chunked_text)} text chunks, {len(image_data)} image captions)")
    
    def query_with_logging(self, query: str, k: int = 5) -> Dict:
        """Query the multi-modal RAG system with comprehensive logging."""
        if not self.is_ready:
            return {
                "query": query,
                "response": "System not ready. Please process documents first.",
                "sources": [],
                "metadata": {
                    "error": "System not initialized",
                    "timestamp": datetime.now().isoformat()
                }
            }
        
        query_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        print(f"Processing query: {query}")
        
        # Generate embedding for the query
        query_embedding = self.get_embedding(query)
        
        # Retrieve relevant content
        results = self.vector_store.similarity_search(query_embedding, k=k)
        
        # Separate text and image results for analysis
        text_results = [r for r in results if r["metadata"].get("type") == "text"]
        image_results = [r for r in results if r["metadata"].get("type") == "image"]
        
        print(f"Retrieved {len(results)} relevant items ({len(text_results)} text, {len(image_results)} image captions)")
        
        # Generate response
        response = self._generate_response(query, results)
        
        # Create comprehensive log entry
        log_entry = {
            "query_id": query_id,
            "timestamp": timestamp,
            "query": query,
            "response": response,
            "retrieval_info": {
                "k_requested": k,
                "total_retrieved": len(results),
                "text_chunks": len(text_results),
                "image_captions": len(image_results),
                "min_similarity": min([r["similarity"] for r in results]) if results else 0,
                "max_similarity": max([r["similarity"] for r in results]) if results else 0,
                "avg_similarity": sum([r["similarity"] for r in results]) / len(results) if results else 0
            },
            "sources": results,
            "system_config": {
                "chunk_size": self.doc_info.get("chunk_size", "unknown"),
                "chunk_overlap": self.doc_info.get("chunk_overlap", "unknown"),
                "total_items_in_store": self.doc_info.get("total_items", "unknown")
            }
        }
        
        return log_entry
    
    def _generate_response(self, query: str, results: List[Dict]) -> str:
        """Generate a response based on the query and retrieved results."""
        context = ""
        
        for i, result in enumerate(results):
            content_type = "Text" if result["metadata"].get("type") == "text" else "Image caption"
            page_num = result["metadata"].get("page", "unknown")
            source = os.path.basename(result["metadata"].get("source", "unknown"))
            
            context += f"[{content_type} from {source}, page {page_num}]\n"
            context += result["content"]
            context += "\n\n"
        
        system_message = """You are an AI assistant specializing in answering questions about documents 
        that contain both text and images. You have been given relevant text passages and image captions 
        from the document. Use this information to provide a comprehensive, accurate response to the query.
        If information comes from an image or chart, mention this in your answer.
        If the retrieved information doesn't fully answer the query, acknowledge the limitations."""

        user_message = f"""Query: {query}

        Retrieved content:
        {context}

        Please answer the query based on the retrieved content.
        """
        
        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message}
            ],
            temperature=0.1
        )
        
        return response.choices[0].message.content
    
    def evaluate_response_with_llm(self, query: str, rag_response: str, ground_truth: str) -> Dict:
        """Evaluate RAG response against ground truth using LLM as judge."""
        
        evaluation_prompt = f"""You are an expert evaluator for RAG (Retrieval-Augmented Generation) systems. 
        Your task is to evaluate how well the AI response answers the given query compared to the ground truth answer.

        Evaluation Criteria:
        1. Accuracy: Is the information factually correct?
        2. Completeness: Does it cover all important aspects from the ground truth?
        3. Relevance: Does it directly address the query?
        4. Clarity: Is the response clear and well-structured?

        Scoring:
        - 1.0: Excellent - Accurate, complete, and directly answers the query
        - 0.8: Good - Mostly accurate and complete with minor gaps
        - 0.6: Fair - Partially correct but missing important information
        - 0.4: Poor - Some relevant information but significant gaps or inaccuracies
        - 0.2: Very Poor - Minimal relevant information, mostly incorrect
        - 0.0: Incorrect - Wrong information or completely irrelevant

        Query: {query}

        Ground Truth Answer:
        {ground_truth}

        AI Response to Evaluate:
        {rag_response}

        Please provide your evaluation in the following JSON format:
        {{
            "score": <float between 0.0 and 1.0>,
            "reasoning": "<detailed explanation of the score>",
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
            
            evaluation_text = response.choices[0].message.content
            # Clean up the response to extract JSON
            evaluation_text = evaluation_text.strip()
            if evaluation_text.startswith("```json"):
                evaluation_text = evaluation_text[7:]
            if evaluation_text.endswith("```"):
                evaluation_text = evaluation_text[:-3]
            evaluation_text = evaluation_text.strip()
            
            evaluation_result = json.loads(evaluation_text)
            
            # Ensure score is within valid range
            evaluation_result["score"] = max(0.0, min(1.0, float(evaluation_result["score"])))
            
            return evaluation_result
            
        except Exception as e:
            print(f"Error in LLM evaluation: {e}")
            return {
                "score": 0.0,
                "reasoning": f"Evaluation failed due to error: {str(e)}",
                "accuracy_assessment": "Unable to assess",
                "completeness_assessment": "Unable to assess",
                "missing_information": "Unable to determine",
                "incorrect_information": "Unable to determine",
                "strengths": "Unable to determine",
                "weaknesses": "Unable to determine"
            }
    
    def batch_process_evaluation_dataset(self, dataset_path: str, output_path: str = None, k: int = 5) -> str:
        """Process entire evaluation dataset and generate comprehensive results."""
        
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"rag_evaluation_results_{timestamp}.json"
        
        # Load evaluation dataset
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        questions = dataset["evaluation_dataset"]["questions"]
        
        print(f"Starting batch evaluation of {len(questions)} questions...")
        print(f"Results will be saved to: {output_path}")
        
        batch_results = {
            "evaluation_metadata": {
                "dataset_source": dataset_path,
                "total_questions": len(questions),
                "evaluation_timestamp": datetime.now().isoformat(),
                "system_config": self.doc_info,
                "retrieval_k": k
            },
            "individual_results": [],
            "summary_statistics": {}
        }
        
        scores = []
        category_scores = {}
        
        for i, question_data in enumerate(questions):
            print(f"\nProcessing question {i+1}/{len(questions)}: {question_data['question'][:50]}...")
            
            # Get RAG response with logging
            rag_result = self.query_with_logging(question_data["question"], k=k)
            
            # Evaluate response
            evaluation = self.evaluate_response_with_llm(
                query=question_data["question"],
                rag_response=rag_result["response"],
                ground_truth=question_data["ground_truth"]
            )
            
            # Combine results
            individual_result = {
                "question_id": question_data["id"],
                "category": question_data["category"],
                "difficulty": question_data["difficulty"],
                "answer_type": question_data["answer_type"],
                "question": question_data["question"],
                "ground_truth": question_data["ground_truth"],
                "document_source": question_data["document_source"],
                "rag_response": rag_result["response"],
                "retrieval_info": rag_result["retrieval_info"],
                "sources_used": rag_result["sources"],
                "evaluation": evaluation,
                "query_metadata": {
                    "query_id": rag_result["query_id"],
                    "timestamp": rag_result["timestamp"]
                }
            }
            
            batch_results["individual_results"].append(individual_result)
            
            # Track scores for summary
            score = evaluation["score"]
            scores.append(score)
            
            category = question_data["category"]
            if category not in category_scores:
                category_scores[category] = []
            category_scores[category].append(score)
            
            print(f"Score: {score:.2f} - {evaluation['reasoning'][:100]}...")
        
        # Calculate summary statistics
        batch_results["summary_statistics"] = {
            "overall_performance": {
                "mean_score": np.mean(scores),
                "median_score": np.median(scores),
                "std_score": np.std(scores),
                "min_score": np.min(scores),
                "max_score": np.max(scores),
                "questions_above_08": sum(1 for s in scores if s >= 0.8),
                "questions_above_06": sum(1 for s in scores if s >= 0.6),
                "questions_below_04": sum(1 for s in scores if s < 0.4)
            },
            "category_performance": {
                category: {
                    "mean_score": np.mean(cat_scores),
                    "question_count": len(cat_scores),
                    "best_score": np.max(cat_scores),
                    "worst_score": np.min(cat_scores)
                }
                for category, cat_scores in category_scores.items()
            },
            "difficulty_analysis": self._analyze_by_difficulty(questions, scores),
            "answer_type_analysis": self._analyze_by_answer_type(questions, scores)
        }
        
        # Save results
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(batch_results, f, indent=2, ensure_ascii=False)
        
        # Print summary
        print(f"\n{'='*60}")
        print("EVALUATION SUMMARY")
        print(f"{'='*60}")
        print(f"Total Questions: {len(questions)}")
        print(f"Mean Score: {np.mean(scores):.3f}")
        print(f"Questions with Score ≥ 0.8: {sum(1 for s in scores if s >= 0.8)}/{len(scores)}")
        print(f"Questions with Score < 0.4: {sum(1 for s in scores if s < 0.4)}/{len(scores)}")
        print(f"\nResults saved to: {output_path}")
        
        return output_path
    
    def _analyze_by_difficulty(self, questions: List[Dict], scores: List[float]) -> Dict:
        """Analyze performance by difficulty level."""
        difficulty_scores = {}
        for question, score in zip(questions, scores):
            difficulty = question["difficulty"]
            if difficulty not in difficulty_scores:
                difficulty_scores[difficulty] = []
            difficulty_scores[difficulty].append(score)
        
        return {
            difficulty: {
                "mean_score": np.mean(d_scores),
                "question_count": len(d_scores)
            }
            for difficulty, d_scores in difficulty_scores.items()
        }
    
    def _analyze_by_answer_type(self, questions: List[Dict], scores: List[float]) -> Dict:
        """Analyze performance by answer type."""
        type_scores = {}
        for question, score in zip(questions, scores):
            answer_type = question["answer_type"]
            if answer_type not in type_scores:
                type_scores[answer_type] = []
            type_scores[answer_type].append(score)
        
        return {
            answer_type: {
                "mean_score": np.mean(t_scores),
                "question_count": len(t_scores)
            }
            for answer_type, t_scores in type_scores.items()
        }
    
    def get_system_info(self) -> Dict:
        """Get information about the current system state."""
        return {
            "is_ready": self.is_ready,
            "doc_info": self.doc_info
        }


def run_complete_evaluation_pipeline(
    pdf_paths: List[str], 
    evaluation_dataset_path: str,
    api_key: str,
    output_path: str = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    retrieval_k: int = 5
) -> str:
    """
    Complete end-to-end evaluation pipeline.
    
    Args:
        pdf_paths: List of paths to PDF documents
        evaluation_dataset_path: Path to JSON evaluation dataset
        api_key: OpenAI API key
        output_path: Path for results file (optional)
        chunk_size: Text chunk size for processing
        chunk_overlap: Overlap between chunks
        retrieval_k: Number of documents to retrieve for each query
    
    Returns:
        Path to results file
    """
    print("="*60)
    print("STARTING COMPLETE RAG EVALUATION PIPELINE")
    print("="*60)
    
    # Initialize RAG system
    print("\n1. Initializing RAG system...")
    rag_system = MultiModalRAGSystemWithEvaluation(api_key)
    
    # Process documents
    print("\n2. Processing documents...")
    rag_system.process_documents(
        pdf_paths=pdf_paths,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    # Run batch evaluation
    print("\n3. Running batch evaluation...")
    results_path = rag_system.batch_process_evaluation_dataset(
        dataset_path=evaluation_dataset_path,
        output_path=output_path,
        k=retrieval_k
    )
    
    print(f"\n{'='*60}")
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Results available at: {results_path}")
    print(f"{'='*60}")
    
    return results_path


def main():
    """Main function to demonstrate the enhanced RAG system."""
    # Configuration
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return
    
    # PDF file paths (update these to match your actual PDF files)
    pdf_files = [
        "HarrisburgAssignments/ISEM770/final_project/document1.pdf",
        "HarrisburgAssignments/ISEM770/final_project/document2.pdf", 
        "HarrisburgAssignments/ISEM770/final_project/document3.pdf",
        "HarrisburgAssignments/ISEM770/final_project/document4.pdf"
    ]  # Add your PDF paths here
    
    evaluation_dataset_path = "HarrisburgAssignments/ISEM770/final_project/skincare_evaluation_dataset.json"
    
    # Verify PDF files exist before processing
    missing_files = []
    for pdf_file in pdf_files:
        if not os.path.exists(pdf_file):
            missing_files.append(pdf_file)
    
    if missing_files:
        print("Error: The following PDF files were not found:")
        for file in missing_files:
            print(f"  - {file}")
        print("\nPlease ensure all PDF files are in the current directory or update the file paths.")
        return
    
    try:
        # Run complete evaluation pipeline
        results_path = run_complete_evaluation_pipeline(
            pdf_paths=pdf_files,
            evaluation_dataset_path=evaluation_dataset_path,
            api_key=api_key,
            chunk_size=1000,
            chunk_overlap=200,
            retrieval_k=5
        )
        
        print(f"\nEvaluation completed! Check results in: {results_path}")
        
    except Exception as e:
        print(f"Error running evaluation pipeline: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()