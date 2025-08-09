import streamlit as st
import os
import tempfile
import shutil
from multimodal_rag_system import MultiModalRAGSystem
from typing import List
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def initialize_session_state():
    """Initialize session state variables."""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'is_processed' not in st.session_state:
        st.session_state.is_processed = False
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []
    if 'api_key' not in st.session_state:
        st.session_state.api_key = os.getenv("OPENAI_API_KEY", "")
    if 'expanded_references' not in st.session_state:
        st.session_state.expanded_references = {}


def save_uploaded_files(uploaded_files) -> List[str]:
    """Save uploaded files to temporary directory and return file paths."""
    if not uploaded_files:
        return []
    
    # Create temporary directory
    temp_dir = tempfile.mkdtemp()
    file_paths = []
    
    for uploaded_file in uploaded_files:
        file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        file_paths.append(file_path)
    
    return file_paths


def process_documents():
    """Process uploaded documents and initialize RAG system."""
    if not st.session_state.uploaded_files:
        st.error("Please upload at least one PDF file.")
        return
    
    # Check for API key
    api_key = st.session_state.api_key.strip()
    if not api_key:
        st.error("Please provide your OpenAI API key.")
        return
    
    try:
        # Save uploaded files
        with st.spinner("Saving uploaded files..."):
            file_paths = save_uploaded_files(st.session_state.uploaded_files)
        
        # Initialize RAG system
        with st.spinner("Initializing RAG system..."):
            st.session_state.rag_system = MultiModalRAGSystem(api_key)
        
        # Process documents
        with st.spinner("Processing documents... This may take a few minutes."):
            st.session_state.rag_system.process_documents(file_paths)
        
        st.session_state.is_processed = True
        st.success("Documents processed successfully! You can now start chatting.")
        
        # Display system info
        info = st.session_state.rag_system.get_system_info()
        st.info(f"""
        📊 **Processing Summary:**
        - Files processed: {len(file_paths)}
        - Text chunks: {info['doc_info']['text_count']}
        - Images processed: {info['doc_info']['image_count']}
        - Total items in vector store: {info['doc_info']['total_items']}
        """)
        
    except Exception as e:
        st.error(f"Error processing documents: {str(e)}")
        st.session_state.is_processed = False


def display_chat_history():
    """Display chat history in a chat-like format."""
    if not st.session_state.chat_history:
        st.markdown("""
        <div class="empty-chat">
            <h3>💬 Ready to chat with your documents!</h3>
            <p>Ask questions about the content, charts, images, or any specific information in your uploaded PDFs.</p>
            <p><em>Example: "What are the main findings?" or "Explain the chart on page 3"</em></p>
        </div>
        """, unsafe_allow_html=True)
        return
    
    # Display each conversation naturally without containers
    for i, (question, answer_data) in enumerate(st.session_state.chat_history):
        # Extract response and sources
        if isinstance(answer_data, dict):
            answer = answer_data.get('response', str(answer_data))
            sources = answer_data.get('sources', [])
        else:
            answer = str(answer_data)
            sources = []
        
        # User message (right-aligned, blue)
        st.markdown(
            f"""
            <div style="display: flex; justify-content: flex-end; margin: 20px 0 10px 0;">
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 15px 20px; border-radius: 20px 20px 5px 20px; max-width: 70%; word-wrap: break-word; box-shadow: 0 3px 10px rgba(0,0,0,0.1);">
                    <div style="font-size: 0.9em; opacity: 0.9; margin-bottom: 5px;"><strong>You</strong></div>
                    <div>{question}</div>
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
        # Assistant message (left-aligned, gray)
        st.markdown(
            f"""
            <div style="display: flex; justify-content: flex-start; margin: 10px 0 10px 0;">
                <div style="background-color: #f8f9fa; color: #333; padding: 15px 20px; border-radius: 20px 20px 20px 5px; max-width: 70%; word-wrap: break-word; box-shadow: 0 3px 10px rgba(0,0,0,0.1); border-left: 4px solid #667eea;">
                    <div style="font-size: 0.9em; opacity: 0.7; margin-bottom: 8px;"><strong>🤖 Assistant</strong></div>
                    <div style="line-height: 1.5;">{answer}</div>
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
        # References section
        if sources:
            display_references(i, sources)
        
        # Add spacing between conversations
        st.markdown('<div style="margin-bottom: 30px;"></div>', unsafe_allow_html=True)


def display_references(conversation_index: int, sources: list):
    """Display reference sources with expand/collapse functionality."""
    ref_key = f"ref_{conversation_index}"
    is_expanded = st.session_state.expanded_references.get(ref_key, False)
    
    # Create reference container
    st.markdown(
        f"""
        <div style="display: flex; justify-content: flex-start; margin: 0 0 10px 0;">
            <div style="max-width: 70%; margin-left: 0;">
                <div class="reference-box">
                    <div class="reference-header">
                        <span>📚 Sources ({len(sources)} references)</span>
                    </div>
        """, 
        unsafe_allow_html=True
    )
    
    # Toggle button
    col1, col2 = st.columns([1, 10])
    with col1:
        if st.button("🔽" if not is_expanded else "🔼", key=f"expand_{ref_key}", help="Toggle references"):
            st.session_state.expanded_references[ref_key] = not is_expanded
            st.rerun()
    
    # Show preview or full references
    if not is_expanded:
        # Show just a preview
        first_source = sources[0] if sources else {}
        content_type = first_source.get('metadata', {}).get('type', 'text').title()
        page = first_source.get('metadata', {}).get('page', 'N/A')
        preview_text = first_source.get('content', '')[:100] + "..." if first_source.get('content', '') else ""
        
        st.markdown(
            f"""
            <div class="reference-content">
                <div class="reference-item">
                    <div class="reference-metadata">{content_type} • Page {page}</div>
                    <div class="reference-text">{preview_text}</div>
                </div>
                {'<div style="color: #6c757d !important; font-size: 0.8em; margin-top: 5px;">+ ' + str(len(sources) - 1) + ' more sources...</div>' if len(sources) > 1 else ''}
            </div>
            """, 
            unsafe_allow_html=True
        )
    else:
        # Show all references
        st.markdown('<div class="reference-content expanded">', unsafe_allow_html=True)
        for j, source in enumerate(sources):
            metadata = source.get('metadata', {})
            content_type = metadata.get('type', 'text').title()
            page = metadata.get('page', 'N/A')
            source_file = os.path.basename(metadata.get('source', 'Unknown'))
            similarity = source.get('similarity', 0)
            content = source.get('content', '')
            
            st.markdown(
                f"""
                <div class="reference-item">
                    <div class="reference-metadata">
                        {content_type} • {source_file} • Page {page} • Similarity: {similarity:.3f}
                    </div>
                    <div class="reference-text">{content}</div>
                </div>
                """, 
                unsafe_allow_html=True
            )
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('</div></div></div>', unsafe_allow_html=True)


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Multi-Modal RAG Chat",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    initialize_session_state()
    
    # Custom CSS for better chat appearance
    st.markdown("""
    <style>
    /* Remove the giant white box and make chat more natural */
    .chat-container {
        min-height: 200px;
        max-height: 70vh;
        overflow-y: auto;
        padding: 20px 0;
    }
    
    /* Style the input form to be docked at bottom */
    .stForm {
        position: sticky;
        bottom: 0;
        background-color: white;
        padding: 20px 0 10px 0;
        border-top: 1px solid #e0e0e0;
        margin-top: 20px;
        z-index: 999;
    }
    
    /* Hide the default form border */
    .stForm > div {
        border: none !important;
    }
    
    /* Better spacing for the main content */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 0rem;
        max-width: 100%;
    }
    
    /* Style for empty chat state - remove white background */
    .empty-chat {
        text-align: center;
        color: #666;
        padding: 60px 20px;
        background: transparent;
    }
    
    /* Main content area */
    .main-content {
        padding-bottom: 120px; /* Space for fixed input */
    }
    
    /* Reference box styling */
    .reference-box {
        background-color: #f8f9fa !important;
        border: 1px solid #e9ecef !important;
        border-radius: 8px;
        padding: 10px;
        margin-top: 10px;
        font-size: 0.85em;
        color: #333 !important;
    }
    
    .reference-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-weight: bold;
        color: #495057 !important;
        margin-bottom: 8px;
    }
    
    .reference-content {
        color: #495057 !important;
        line-height: 1.4;
        max-height: 100px;
        overflow: hidden;
    }
    
    .reference-content.expanded {
        max-height: none;
        overflow: visible;
    }
    
    .reference-item {
        background-color: #ffffff !important;
        border: 1px solid #dee2e6 !important;
        border-radius: 6px;
        padding: 8px;
        margin: 6px 0;
        color: #333 !important;
    }
    
    .reference-metadata {
        font-size: 0.75em;
        color: #6c757d !important;
        margin-bottom: 4px;
        font-weight: 500;
    }
    
    .reference-text {
        color: #212529 !important;
        line-height: 1.4;
    }
    
    .expand-btn {
        background: none;
        border: none;
        color: #007bff !important;
        cursor: pointer;
        font-size: 0.8em;
        padding: 2px 6px;
        border-radius: 4px;
        transition: background-color 0.2s;
    }
    
    .expand-btn:hover {
        background-color: #e3f2fd !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # App header
    st.title("📚 Multi-Modal RAG Chat System")
    st.markdown("Upload PDF documents and chat with them using both text and image content!")
    
    # Sidebar for file upload and processing
    with st.sidebar:
        st.header("🔑 API Configuration")
        
        # API Key input
        api_key_input = st.text_input(
            "OpenAI API Key",
            value=st.session_state.api_key,
            type="password",
            help="Enter your OpenAI API key. Get one from https://platform.openai.com/api-keys"
        )
        
        if api_key_input != st.session_state.api_key:
            st.session_state.api_key = api_key_input
            # Reset processing state if API key changes
            st.session_state.is_processed = False
            st.session_state.rag_system = None
        
        # Show API key status
        if st.session_state.api_key:
            st.success("✅ API Key provided")
        else:
            st.warning("⚠️ API Key required")
        
        st.divider()
        st.header("📁 Document Upload")
        
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type="pdf",
            accept_multiple_files=True,
            help="Upload up to 4 PDF files"
        )
        
        if uploaded_files:
            if len(uploaded_files) > 4:
                st.warning("Please upload maximum 4 files.")
                uploaded_files = uploaded_files[:4]
            
            st.session_state.uploaded_files = uploaded_files
            
            st.write("**Uploaded files:**")
            for file in uploaded_files:
                st.write(f"- {file.name} ({file.size / 1024 / 1024:.1f} MB)")
        
        # Process button
        process_disabled = not uploaded_files or not st.session_state.api_key.strip()
        if st.button("🔄 Process Documents", disabled=process_disabled):
            process_documents()
        
        # System status
        st.divider()
        st.header("📊 System Status")
        if st.session_state.is_processed:
            st.success("✅ System Ready")
            info = st.session_state.rag_system.get_system_info()
            st.metric("Text Chunks", info['doc_info']['text_count'])
            st.metric("Images Processed", info['doc_info']['image_count'])
            
            # Clear chat history button in sidebar
            st.divider()
            if st.session_state.chat_history:
                if st.button("🗑️ Clear Chat History", use_container_width=True):
                    st.session_state.chat_history = []
                    st.rerun()
        else:
            st.warning("⏳ Waiting for documents")
    
    # Main chat interface
    if st.session_state.is_processed:
        # Main content area
        with st.container():
            st.markdown('<div class="main-content">', unsafe_allow_html=True)
            
            # Chat messages - no container, just natural flow
            display_chat_history()
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Fixed chat input at bottom using form
        with st.form(key="chat_form", clear_on_submit=True):
            col1, col2 = st.columns([6, 1])
            
            with col1:
                user_question = st.text_input(
                    "Type your message here...",
                    placeholder="Ask anything about your documents...",
                    label_visibility="collapsed"
                )
            
            with col2:
                send_button = st.form_submit_button("Send 📤", type="primary", use_container_width=True)
        
        # Process user question
        if send_button and user_question.strip():
            with st.spinner("🤔 Analyzing your question..."):
                try:
                    response_data = st.session_state.rag_system.query(user_question.strip())
                    
                    # Add to chat history (now storing the full response data)
                    st.session_state.chat_history.append((user_question.strip(), response_data))
                    
                    # Rerun to update the display
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.info("Please try rephrasing your question or check your API key.")
    
    else:
        # Instructions when system is not ready
        st.header("🚀 Getting Started")
        st.markdown("""
        To get started with the Multi-Modal RAG Chat System:
        
        1. **Enter API Key**: Provide your OpenAI API key in the sidebar
        2. **Upload Documents**: Upload up to 4 PDF files
        3. **Process Documents**: Click the "Process Documents" button
        4. **Start Chatting**: Once processing is complete, you can start asking questions
        
        ### Features:
        - 📄 **Text Analysis**: Extracts and analyzes text content from PDFs
        - 🖼️ **Image Understanding**: Generates captions for images, charts, and diagrams
        - 🔍 **Smart Retrieval**: Finds relevant information from both text and images
        - 💬 **Natural Chat**: Ask questions in natural language
        
        ### Example Questions:
        - "What are the main findings of this research?"
        - "Can you summarize the methodology?"
        - "What do the charts show?"
        - "What are the key recommendations?"
        """)
        
        # API Key setup instructions
        with st.expander("🔑 Getting Your API Key"):
            st.markdown("""
            To use this application, you need an OpenAI API key:
            
            1. **Visit**: https://platform.openai.com/api-keys
            2. **Sign up** or **log in** to your OpenAI account
            3. **Create a new API key**
            4. **Copy** the key and paste it in the sidebar
            
            **Alternative Setup Methods:**
            - Set the `OPENAI_API_KEY` environment variable
            - Create a `.env` file in your project directory with:
              ```
              OPENAI_API_KEY=your_api_key_here
              ```
            
            **Note**: API usage will incur costs based on OpenAI's pricing.
            """)
            
        # Show current configuration status
        with st.expander("📊 Current Configuration"):
            col1, col2 = st.columns(2)
            with col1:
                if st.session_state.api_key:
                    st.success("API Key: ✅ Provided")
                else:
                    st.error("API Key: ❌ Missing")
            
            with col2:
                if st.session_state.uploaded_files:
                    st.success(f"Files: ✅ {len(st.session_state.uploaded_files)} uploaded")
                else:
                    st.warning("Files: ⏳ None uploaded")


if __name__ == "__main__":
    main()