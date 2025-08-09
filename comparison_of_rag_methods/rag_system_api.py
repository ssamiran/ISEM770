from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import tempfile
import shutil
import uuid
import json
from werkzeug.utils import secure_filename
from typing import Dict, List, Optional
import logging
from datetime import datetime
import traceback

# Import the RAG systems
from multimodal_rag_system import MultiModalRAGSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
UPLOAD_FOLDER = 'temp_uploads'
ALLOWED_EXTENSIONS = {'pdf'}

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global storage for RAG systems (in production, use Redis or database)
rag_sessions = {}

class RAGSession:
    """Manages a RAG session with its associated documents and system"""
    def __init__(self, session_id: str, rag_type: str = "multimodal"):
        self.session_id = session_id
        self.rag_type = rag_type
        self.rag_system = None
        self.uploaded_files = []
        self.is_processed = False
        self.created_at = datetime.now()
        self.doc_info = {}
    
    def initialize_rag_system(self, api_key: str):
        """Initialize the appropriate RAG system"""
        if self.rag_type == "multimodal":
            self.rag_system = MultiModalRAGSystem(api_key)
        # Add other RAG types here in the future
        # elif self.rag_type == "semantic":
        #     self.rag_system = SemanticRAGSystem(api_key)
        # elif self.rag_type == "hybrid":
        #     self.rag_system = HybridRAGSystem(api_key)
        else:
            raise ValueError(f"Unsupported RAG type: {self.rag_type}")
    
    def cleanup(self):
        """Clean up uploaded files"""
        for file_path in self.uploaded_files:
            if os.path.exists(file_path):
                os.remove(file_path)
        self.uploaded_files = []

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_rag_session(session_id: str) -> Optional[RAGSession]:
    """Get RAG session by ID"""
    return rag_sessions.get(session_id)

@app.errorhandler(Exception)
def handle_exception(e):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {str(e)}\n{traceback.format_exc()}")
    return jsonify({
        'success': False,
        'error': 'Internal server error',
        'message': str(e)
    }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'success': True,
        'message': 'RAG API is running',
        'timestamp': datetime.now().isoformat(),
        'active_sessions': len(rag_sessions)
    })

@app.route('/api/rag-methods', methods=['GET'])
def get_rag_methods():
    """Get available RAG methods"""
    return jsonify({
        'success': True,
        'methods': [
            {
                'id': 'multimodal',
                'name': 'Multi-Modal RAG',
                'description': 'Processes both text and images from documents',
                'features': ['Text extraction', 'Image captioning', 'Semantic chunking']
            }
            # Add more methods here as they become available
            # {
            #     'id': 'semantic',
            #     'name': 'Semantic RAG',
            #     'description': 'Advanced semantic chunking with better context understanding',
            #     'features': ['Semantic chunking', 'Context-aware retrieval']
            # }
        ]
    })

@app.route('/api/session/create', methods=['POST'])
def create_session():
    """Create a new RAG session"""
    try:
        data = request.get_json()
        rag_type = data.get('rag_type', 'multimodal')
        api_key = data.get('api_key')
        
        if not api_key:
            return jsonify({
                'success': False,
                'error': 'API key is required'
            }), 400
        
        # Generate unique session ID
        session_id = str(uuid.uuid4())
        
        # Create RAG session
        session = RAGSession(session_id, rag_type)
        session.initialize_rag_system(api_key)
        
        # Store session
        rag_sessions[session_id] = session
        
        logger.info(f"Created new RAG session: {session_id} (type: {rag_type})")
        
        return jsonify({
            'success': True,
            'session_id': session_id,
            'rag_type': rag_type,
            'message': 'Session created successfully'
        })
    
    except Exception as e:
        logger.error(f"Error creating session: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to create session',
            'message': str(e)
        }), 500

@app.route('/api/session/<session_id>/upload', methods=['POST'])
def upload_files(session_id):
    """Upload PDF files to a session"""
    try:
        session = get_rag_session(session_id)
        if not session:
            return jsonify({
                'success': False,
                'error': 'Session not found'
            }), 404
        
        if 'files' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No files provided'
            }), 400
        
        files = request.files.getlist('files')
        if not files or all(file.filename == '' for file in files):
            return jsonify({
                'success': False,
                'error': 'No files selected'
            }), 400
        
        if len(files) > 4:
            return jsonify({
                'success': False,
                'error': 'Maximum 4 files allowed'
            }), 400
        
        uploaded_files = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                # Add timestamp to avoid conflicts
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{timestamp}_{filename}"
                file_path = os.path.join(UPLOAD_FOLDER, filename)
                file.save(file_path)
                uploaded_files.append(file_path)
                session.uploaded_files.append(file_path)
        
        if not uploaded_files:
            return jsonify({
                'success': False,
                'error': 'No valid PDF files uploaded'
            }), 400
        
        logger.info(f"Uploaded {len(uploaded_files)} files to session {session_id}")
        
        return jsonify({
            'success': True,
            'uploaded_files': [os.path.basename(f) for f in uploaded_files],
            'file_count': len(uploaded_files),
            'message': f'Successfully uploaded {len(uploaded_files)} files'
        })
    
    except Exception as e:
        logger.error(f"Error uploading files: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to upload files',
            'message': str(e)
        }), 500

@app.route('/api/session/<session_id>/process', methods=['POST'])
def process_documents(session_id):
    """Process uploaded documents"""
    try:
        session = get_rag_session(session_id)
        if not session:
            return jsonify({
                'success': False,
                'error': 'Session not found'
            }), 404
        
        if not session.uploaded_files:
            return jsonify({
                'success': False,
                'error': 'No files uploaded'
            }), 400
        
        if not session.rag_system:
            return jsonify({
                'success': False,
                'error': 'RAG system not initialized'
            }), 500
        
        # Get optional parameters
        data = request.get_json() or {}
        chunk_size = data.get('chunk_size', 1000)
        chunk_overlap = data.get('chunk_overlap', 200)
        
        logger.info(f"Processing documents for session {session_id}")
        
        # Process documents
        session.rag_system.process_documents(
            session.uploaded_files,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        session.is_processed = True
        session.doc_info = session.rag_system.get_system_info()
        
        logger.info(f"Successfully processed documents for session {session_id}")
        
        return jsonify({
            'success': True,
            'message': 'Documents processed successfully',
            'doc_info': session.doc_info
        })
    
    except Exception as e:
        logger.error(f"Error processing documents: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to process documents',
            'message': str(e)
        }), 500

@app.route('/api/session/<session_id>/query', methods=['POST'])
def query_documents(session_id):
    """Query the processed documents"""
    try:
        session = get_rag_session(session_id)
        if not session:
            return jsonify({
                'success': False,
                'error': 'Session not found'
            }), 404
        
        if not session.is_processed:
            return jsonify({
                'success': False,
                'error': 'Documents not processed yet'
            }), 400
        
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({
                'success': False,
                'error': 'Query is required'
            }), 400
        
        query = data['query'].strip()
        if not query:
            return jsonify({
                'success': False,
                'error': 'Query cannot be empty'
            }), 400
        
        k = data.get('k', 5)  # Number of results to retrieve
        
        logger.info(f"Processing query for session {session_id}: {query[:50]}...")
        
        # Query the RAG system
        result = session.rag_system.query(query, k=k)
        
        return jsonify({
            'success': True,
            'query': query,
            'response': result['response'],
            'sources': result['sources'],
            'source_count': len(result['sources'])
        })
    
    except Exception as e:
        logger.error(f"Error querying documents: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to query documents',
            'message': str(e)
        }), 500

@app.route('/api/session/<session_id>/status', methods=['GET'])
def get_session_status(session_id):
    """Get session status and information"""
    try:
        session = get_rag_session(session_id)
        if not session:
            return jsonify({
                'success': False,
                'error': 'Session not found'
            }), 404
        
        return jsonify({
            'success': True,
            'session_id': session_id,
            'rag_type': session.rag_type,
            'is_processed': session.is_processed,
            'uploaded_files': [os.path.basename(f) for f in session.uploaded_files],
            'file_count': len(session.uploaded_files),
            'created_at': session.created_at.isoformat(),
            'doc_info': session.doc_info if session.is_processed else None
        })
    
    except Exception as e:
        logger.error(f"Error getting session status: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to get session status',
            'message': str(e)
        }), 500

@app.route('/api/session/<session_id>/delete', methods=['DELETE'])
def delete_session(session_id):
    """Delete a session and clean up resources"""
    try:
        session = get_rag_session(session_id)
        if not session:
            return jsonify({
                'success': False,
                'error': 'Session not found'
            }), 404
        
        # Clean up files
        session.cleanup()
        
        # Remove from sessions
        del rag_sessions[session_id]
        
        logger.info(f"Deleted session {session_id}")
        
        return jsonify({
            'success': True,
            'message': 'Session deleted successfully'
        })
    
    except Exception as e:
        logger.error(f"Error deleting session: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to delete session',
            'message': str(e)
        }), 500

@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    """List all active sessions"""
    try:
        sessions_info = []
        for session_id, session in rag_sessions.items():
            sessions_info.append({
                'session_id': session_id,
                'rag_type': session.rag_type,
                'is_processed': session.is_processed,
                'file_count': len(session.uploaded_files),
                'created_at': session.created_at.isoformat()
            })
        
        return jsonify({
            'success': True,
            'sessions': sessions_info,
            'total_sessions': len(sessions_info)
        })
    
    except Exception as e:
        logger.error(f"Error listing sessions: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to list sessions',
            'message': str(e)
        }), 500

@app.route('/api/cleanup', methods=['POST'])
def cleanup_old_sessions():
    """Clean up old sessions (older than 24 hours)"""
    try:
        from datetime import timedelta
        
        cutoff_time = datetime.now() - timedelta(hours=24)
        sessions_to_delete = []
        
        for session_id, session in rag_sessions.items():
            if session.created_at < cutoff_time:
                sessions_to_delete.append(session_id)
        
        cleaned_count = 0
        for session_id in sessions_to_delete:
            session = rag_sessions[session_id]
            session.cleanup()
            del rag_sessions[session_id]
            cleaned_count += 1
        
        logger.info(f"Cleaned up {cleaned_count} old sessions")
        
        return jsonify({
            'success': True,
            'cleaned_sessions': cleaned_count,
            'message': f'Cleaned up {cleaned_count} old sessions'
        })
    
    except Exception as e:
        logger.error(f"Error during cleanup: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to cleanup sessions',
            'message': str(e)
        }), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)