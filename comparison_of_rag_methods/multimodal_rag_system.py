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


class MultiModalRAGSystem:
    """Complete Multi-Modal RAG System"""
    
    def __init__(self, api_key: str):
        """Initialize the RAG system with OpenAI client."""
        self.client = OpenAI(api_key=api_key)
        self.vector_store = None
        self.doc_info = {}
        self.is_ready = False
    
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
            "processed_files": pdf_paths
        }
        
        self.is_ready = True
        print(f"Added {len(all_items)} items to vector store ({len(chunked_text)} text chunks, {len(image_data)} image captions)")
    
    def query(self, query: str, k: int = 5) -> Dict:
        """Query the multi-modal RAG system and return a response with sources."""
        if not self.is_ready:
            return {
                "response": "System not ready. Please process documents first.",
                "sources": []
            }
        
        print(f"Processing query: {query}")
        
        # Generate embedding for the query
        query_embedding = self.get_embedding(query)
        
        # Retrieve relevant content
        results = self.vector_store.similarity_search(query_embedding, k=k)
        
        # Separate text and image results
        text_results = [r for r in results if r["metadata"].get("type") == "text"]
        image_results = [r for r in results if r["metadata"].get("type") == "image"]
        
        print(f"Retrieved {len(results)} relevant items ({len(text_results)} text, {len(image_results)} image captions)")
        
        # Generate response
        response = self._generate_response(query, results)
        
        return {
            "response": response,
            "sources": results
        }
    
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
    
    def get_system_info(self) -> Dict:
        """Get information about the current system state."""
        return {
            "is_ready": self.is_ready,
            "doc_info": self.doc_info
        }


def main():
    """Main function to demonstrate the RAG system."""
    # Initialize the system
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return
    
    rag_system = MultiModalRAGSystem(api_key)
    
    # Example usage
    pdf_files = ["data/attention_is_all_you_need.pdf"]  # Add your PDF paths here
    
    # Process documents
    print("Processing documents...")
    rag_system.process_documents(pdf_files)
    
    # Interactive chat loop
    print("\n" + "="*50)
    print("Multi-Modal RAG System Ready!")
    print("Type 'quit' to exit")
    print("="*50)
    
    while True:
        query = input("\nYour question: ").strip()
        if query.lower() in ['quit', 'exit', 'q']:
            break
        
        if query:
            response_data = rag_system.query(query)
            print(f"\nResponse: {response_data['response']}")
            
            if response_data['sources']:
                print(f"\n--- Sources ({len(response_data['sources'])}) ---")
                for i, source in enumerate(response_data['sources'], 1):
                    content_type = source['metadata'].get('type', 'unknown')
                    page = source['metadata'].get('page', 'N/A')
                    similarity = source.get('similarity', 0)
                    print(f"{i}. [{content_type.title()}] Page {page} (Similarity: {similarity:.3f})")
                    print(f"   {source['content'][:100]}...")
                    print()
    
    print("Goodbye!")


if __name__ == "__main__":
    main()