import os
import numpy as np
import json
import fitz
from openai import OpenAI
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import uuid
from tqdm import tqdm
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class ContextualChunkHeadersVectorStore:
    """
    Vector store implementation for contextual chunk headers content.
    """
    def __init__(self):
        self.vectors = []
        self.contents = []
        self.headers = []
        self.metadata = []
    
    def add_item(self, header: str, content: str, embedding: List[float], header_embedding: List[float], metadata: Dict = None):
        """Add an item to the vector store with header and content embeddings."""
        self.vectors.append(np.array(embedding))
        self.contents.append(content)
        self.headers.append(header)
        self.metadata.append(metadata or {})
    
    def add_items(self, items: List[Dict], embeddings: List[List[float]], header_embeddings: List[List[float]]):
        """Add multiple items to the vector store."""
        for item, embedding, header_embedding in zip(items, embeddings, header_embeddings):
            self.add_item(
                header=item["header"],
                content=item["content"],
                embedding=embedding,
                header_embedding=header_embedding,
                metadata=item.get("metadata", {})
            )
    
    def similarity_search(self, query_embedding: List[float], k: int = 5) -> List[Dict]:
        """Find the most similar items using both content and header embeddings."""
        if not self.vectors:
            return []
        
        query_vector = np.array(query_embedding)
        
        similarities = []
        for i, vector in enumerate(self.vectors):
            # Calculate similarity for content embedding
            content_sim = np.dot(query_vector, vector) / (np.linalg.norm(query_vector) * np.linalg.norm(vector))
            
            # For now, we'll use content similarity (can be enhanced to combine both)
            similarities.append((i, content_sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for i in range(min(k, len(similarities))):
            idx, score = similarities[i]
            results.append({
                "header": self.headers[idx],
                "content": self.contents[idx],
                "metadata": self.metadata[idx],
                "similarity": float(score)
            })
        
        return results


class ContextualChunkHeadersRAGSystemWithEvaluation:
    """Enhanced Contextual Chunk Headers RAG System with Batch Processing and Evaluation"""
    
    def __init__(self, api_key: str):
        """Initialize the RAG system with OpenAI client."""
        self.client = OpenAI(api_key=api_key)
        self.vector_store = None
        self.doc_info = {}
        self.is_ready = False
        self.evaluation_results = []
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extracts text from a PDF file.
        
        Args:
            pdf_path (str): Path to the PDF file.
        
        Returns:
            str: Extracted text from the PDF.
        """
        print(f"Extracting text from {pdf_path}...")
        mypdf = fitz.open(pdf_path)
        all_text = ""
        
        for page_num in range(mypdf.page_count):
            page = mypdf[page_num]
            text = page.get_text("text")
            all_text += text
        
        mypdf.close()
        return all_text
    
    def generate_chunk_header(self, chunk: str, model: str = "gpt-4o") -> str:
        """
        Generates a title/header for a given text chunk using OpenAI.
        
        Args:
            chunk (str): The text chunk to summarize as a header.
            model (str): The model to be used for generating the header.
        
        Returns:
            str: Generated header/title.
        """
        system_prompt = "Generate a concise and informative title for the given text chunk. The title should capture the main topic or theme of the content."
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": chunk}
                ]
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error generating header: {e}")
            return "Generated Header"
    
    def chunk_text_with_headers(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict]:
        """
        Chunks text into smaller segments and generates headers.
        
        Args:
            text (str): The full text to be chunked.
            chunk_size (int): The chunk size in characters.
            overlap (int): Overlapping characters between chunks.
        
        Returns:
            List[Dict]: A list of dictionaries with 'header', 'content', and 'metadata' keys.
        """
        chunks = []
        
        print(f"Chunking text into segments of {chunk_size} characters with {overlap} overlap...")
        
        for i in range(0, len(text), chunk_size - overlap):
            chunk_text = text[i:i + chunk_size]
            if len(chunk_text.strip()) > 50:  # Only process meaningful chunks
                print(f"Generating header for chunk {len(chunks) + 1}...")
                header = self.generate_chunk_header(chunk_text)
                
                chunks.append({
                    "header": header,
                    "content": chunk_text,
                    "metadata": {
                        "chunk_index": len(chunks),
                        "start_pos": i,
                        "end_pos": i + len(chunk_text),
                        "chunk_size": len(chunk_text)
                    }
                })
        
        print(f"Created {len(chunks)} chunks with headers")
        return chunks
    
    def get_embedding(self, text: str, model: str = "text-embedding-3-small") -> List[float]:
        """Creates an embedding for the given text using OpenAI."""
        try:
            response = self.client.embeddings.create(model=model, input=text)
            return response.data[0].embedding
        except Exception as e:
            print(f"Error creating embedding: {e}")
            return [0.0] * 1536  # Default embedding size for text-embedding-3-small
    
    def create_embeddings_batch(self, texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
        """Create embeddings for multiple texts in batches."""
        if not texts:
            return []
        
        batch_size = 100
        all_embeddings = []
        
        print(f"Creating embeddings for {len(texts)} texts...")
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                response = self.client.embeddings.create(model=model, input=batch)
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
            except Exception as e:
                print(f"Error in batch embedding: {e}")
                # Fallback to individual embeddings
                for text in batch:
                    all_embeddings.append(self.get_embedding(text, model))
        
        return all_embeddings
    
    def process_documents(self, pdf_paths: List[str], chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Process multiple PDF documents for contextual chunk headers RAG."""
        print(f"Processing {len(pdf_paths)} PDF documents...")
        
        all_chunks = []
        
        # Process each PDF
        for pdf_path in pdf_paths:
            if not os.path.exists(pdf_path):
                print(f"Warning: File {pdf_path} not found, skipping...")
                continue
                
            # Extract text
            text = self.extract_text_from_pdf(pdf_path)
            
            # Chunk text with headers
            chunks = self.chunk_text_with_headers(text, chunk_size, chunk_overlap)
            
            # Add source metadata
            for chunk in chunks:
                chunk["metadata"]["source"] = pdf_path
                chunk["metadata"]["type"] = "text_with_header"
            
            all_chunks.extend(chunks)
        
        if not all_chunks:
            raise ValueError("No chunks were created from the provided PDFs")
        
        # Extract texts for embeddings
        contents = [chunk["content"] for chunk in all_chunks]
        headers = [chunk["header"] for chunk in all_chunks]
        
        # Create embeddings for both content and headers
        print("Creating embeddings for content...")
        content_embeddings = self.create_embeddings_batch(contents)
        
        print("Creating embeddings for headers...")
        header_embeddings = self.create_embeddings_batch(headers)
        
        # Build the vector store
        self.vector_store = ContextualChunkHeadersVectorStore()
        self.vector_store.add_items(all_chunks, content_embeddings, header_embeddings)
        
        # Prepare document info
        self.doc_info = {
            "total_chunks": len(all_chunks),
            "processed_files": pdf_paths,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "avg_chunk_size": np.mean([len(chunk["content"]) for chunk in all_chunks])
        }
        
        self.is_ready = True
        print(f"Successfully processed {len(all_chunks)} chunks from {len(pdf_paths)} documents")
    
    def query_with_logging(self, query: str, k: int = 5) -> Dict:
        """Query the contextual chunk headers RAG system with comprehensive logging."""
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
        
        print(f"Processing query: {query[:50]}...")
        
        # Generate embedding for the query
        query_embedding = self.get_embedding(query)
        
        # Retrieve relevant content
        results = self.vector_store.similarity_search(query_embedding, k=k)
        
        print(f"Retrieved {len(results)} relevant chunks")
        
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
                "min_similarity": min([r["similarity"] for r in results]) if results else 0,
                "max_similarity": max([r["similarity"] for r in results]) if results else 0,
                "avg_similarity": sum([r["similarity"] for r in results]) / len(results) if results else 0
            },
            "sources": results,
            "system_config": self.doc_info
        }
        
        return log_entry
    
    def _generate_response(self, query: str, results: List[Dict]) -> str:
        """Generate a response based on the query and retrieved results."""
        if not results:
            return "I don't have enough information to answer that question based on the available documents."
        
        # Build context from retrieved chunks
        context = ""
        for i, result in enumerate(results):
            source = os.path.basename(result["metadata"].get("source", "unknown"))
            context += f"[Source: {source} - {result['header']}]\n"
            context += result["content"]
            context += "\n\n"
        
        system_message = """You are an AI assistant that strictly answers based on the given context. 
        You have been provided with relevant text chunks and their contextual headers from documents. 
        Use this information to provide a comprehensive, accurate response to the query.
        If the retrieved information doesn't fully answer the query, acknowledge the limitations.
        Always base your response on the provided context."""

        user_message = f"""Query: {query}

        Retrieved context:
        {context}

        Please answer the query based on the retrieved context.
        """
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error generating response: {e}")
            return f"Error generating response: {str(e)}"
    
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
            output_path = f"cch_rag_evaluation_results_{timestamp}.json"
        
        # Load evaluation dataset
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        questions = dataset["evaluation_dataset"]["questions"]
        
        print(f"Starting batch evaluation of {len(questions)} questions...")
        print(f"Results will be saved to: {output_path}")
        
        batch_results = {
            "evaluation_metadata": {
                "system_type": "Contextual Chunk Headers RAG",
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
        print("EVALUATION SUMMARY - CONTEXTUAL CHUNK HEADERS RAG")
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


def run_contextual_chunk_headers_evaluation_pipeline(
    pdf_paths: List[str], 
    evaluation_dataset_path: str,
    api_key: str,
    output_path: str = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    retrieval_k: int = 5
) -> str:
    """
    Complete end-to-end evaluation pipeline for Contextual Chunk Headers RAG.
    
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
    print("STARTING CONTEXTUAL CHUNK HEADERS RAG EVALUATION PIPELINE")
    print("="*60)
    
    # Initialize RAG system
    print("\n1. Initializing Contextual Chunk Headers RAG system...")
    rag_system = ContextualChunkHeadersRAGSystemWithEvaluation(api_key)
    
    # Process documents
    print("\n2. Processing documents with contextual chunk headers...")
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
    print("CONTEXTUAL CHUNK HEADERS RAG PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Results available at: {results_path}")
    print(f"{'='*60}")
    
    return results_path


def main():
    """Main function to run the Contextual Chunk Headers RAG evaluation pipeline."""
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
    ]
    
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
        print("\nPlease ensure all PDF files are in the correct directory or update the file paths.")
        return
    
    # Verify evaluation dataset exists
    if not os.path.exists(evaluation_dataset_path):
        print(f"Error: Evaluation dataset not found at {evaluation_dataset_path}")
        return
    
    try:
        # Run complete evaluation pipeline
        results_path = run_contextual_chunk_headers_evaluation_pipeline(
            pdf_paths=pdf_files,
            evaluation_dataset_path=evaluation_dataset_path,
            api_key=api_key,
            chunk_size=1000,
            chunk_overlap=200,
            retrieval_k=5
        )
        
        print(f"\nContextual Chunk Headers RAG evaluation completed!")
        print(f"Check results in: {results_path}")
        
    except Exception as e:
        print(f"Error running evaluation pipeline: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()