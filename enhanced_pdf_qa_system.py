#!/usr/bin/env python3
"""
Enhanced PDF QA System with Custom MCP Server Integration
Based on your original working pdf_qa_system.py with MCP enhancements
"""

import os
import hashlib
import json
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import sys
import json

# Import your existing PDF QA system components (unchanged)
# Core libraries
import fitz  # pip install PyMuPDF
import nltk
from nltk.tokenize import sent_tokenize
import numpy as np

# Try to import sentence_transformers with fallback
try:
    from sentence_transformers import SentenceTransformer

    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: sentence-transformers import failed: {e}")
    print("Falling back to alternative embedding method...")
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# Alternative embedding using transformers directly
if not SENTENCE_TRANSFORMERS_AVAILABLE:
    try:
        from transformers import AutoTokenizer, AutoModel
        import torch
        import torch.nn.functional as F

        TRANSFORMERS_AVAILABLE = True
    except ImportError:
        print("Error: Neither sentence-transformers nor transformers are available")
        print("Please run: pip install --upgrade sentence-transformers transformers torch")
        sys.exit(1)

# Quadrant Vector DB
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from qdrant_client.http import models

# Ollama for local LLM
import requests

# MCP Client integration
from mcp_client import SyncMCPClient, MCPClientError

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Import all your existing classes unchanged
# (AlternativeEmbedder, PDFProcessor, TextChunker, VectorEmbedder, QuadrantVectorDB, OllamaLLM)

class AlternativeEmbedder:
    """Alternative embedder using transformers directly - UNCHANGED"""

    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        logger.info(f"Loading embedding model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

        # Get embedding dimension
        with torch.no_grad():
            test_input = self.tokenizer("test", return_tensors='pt', truncation=True, padding=True)
            test_output = self.model(**test_input)
            self.embedding_dim = test_output.last_hidden_state.shape[-1]

        logger.info(f"Embedding dimension: {self.embedding_dim}")

    def mean_pooling(self, model_output, attention_mask):
        """Mean pooling to get sentence embeddings"""
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for text"""
        with torch.no_grad():
            encoded_input = self.tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512)
            model_output = self.model(**encoded_input)
            sentence_embedding = self.mean_pooling(model_output, encoded_input['attention_mask'])
            sentence_embedding = F.normalize(sentence_embedding, p=2, dim=1)
            return sentence_embedding.numpy()[0]

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for batch of texts"""
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}/{(len(texts) + batch_size - 1) // batch_size}")

            with torch.no_grad():
                encoded_input = self.tokenizer(batch, return_tensors='pt', truncation=True, padding=True,
                                               max_length=512)
                model_output = self.model(**encoded_input)
                batch_embeddings = self.mean_pooling(model_output, encoded_input['attention_mask'])
                batch_embeddings = F.normalize(batch_embeddings, p=2, dim=1)
                embeddings.append(batch_embeddings.numpy())

        return np.vstack(embeddings)


class PDFProcessor:
    """Handles PDF text extraction and cleaning - UNCHANGED"""

    def __init__(self):
        pass

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract text from PDF with page metadata"""
        doc = fitz.open(pdf_path)
        pages_data = []

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()

            if text.strip():  # Only add pages with content
                pages_data.append({
                    'text': text,
                    'page_number': page_num + 1,
                    'filename': os.path.basename(pdf_path)
                })

        doc.close()
        return pages_data

    def clean_text(self, text: str) -> str:
        """Clean and normalize text using NLTK"""
        # Basic cleaning
        text = text.replace('\n', ' ').replace('\r', ' ')
        text = ' '.join(text.split())  # Remove extra whitespace

        # Remove special characters but keep basic punctuation
        text = ''.join(char for char in text if char.isprintable())

        return text.strip()


class TextChunker:
    """Handles text chunking with overlapping windows - UNCHANGED"""

    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str, metadata: Dict) -> List[Dict]:
        """Split text into overlapping chunks"""
        # Tokenize into sentences for better chunk boundaries
        sentences = sent_tokenize(text)

        chunks = []
        current_chunk = ""
        current_length = 0
        chunk_index = 0

        for sentence in sentences:
            sentence_length = len(sentence.split())

            # If adding this sentence exceeds chunk size, save current chunk
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunks.append({
                    'text': current_chunk.strip(),
                    'chunk_index': chunk_index,
                    'filename': metadata['filename'],
                    'page_number': metadata['page_number'],
                    'chunk_id': f"{metadata['filename']}_p{metadata['page_number']}_c{chunk_index}"
                })

                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk, self.overlap)
                current_chunk = overlap_text + " " + sentence
                current_length = len(current_chunk.split())
                chunk_index += 1
            else:
                current_chunk += " " + sentence
                current_length += sentence_length

        # Add the last chunk
        if current_chunk.strip():
            chunks.append({
                'text': current_chunk.strip(),
                'chunk_index': chunk_index,
                'filename': metadata['filename'],
                'page_number': metadata['page_number'],
                'chunk_id': f"{metadata['filename']}_p{metadata['page_number']}_c{chunk_index}"
            })

        return chunks

    def _get_overlap_text(self, text: str, overlap_words: int) -> str:
        """Get last N words for overlap"""
        words = text.split()
        if len(words) <= overlap_words:
            return text
        return ' '.join(words[-overlap_words:])


class VectorEmbedder:
    """Handles text embedding with automatic fallback - UNCHANGED"""

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name

        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                logger.info(f"Using sentence-transformers: {model_name}")
                self.model = SentenceTransformer(model_name)
                self.embedding_dim = self.model.get_sentence_embedding_dimension()
                self.use_sentence_transformers = True
            except Exception as e:
                logger.error(f"Error loading sentence-transformers: {e}")
                logger.info("Falling back to alternative embedder...")
                self._setup_alternative_embedder()
        else:
            self._setup_alternative_embedder()

        logger.info(f"Embedding dimension: {self.embedding_dim}")

    def _setup_alternative_embedder(self):
        """Setup alternative embedder"""
        full_model_name = f'sentence-transformers/{self.model_name}'
        self.model = AlternativeEmbedder(full_model_name)
        self.embedding_dim = self.model.embedding_dim
        self.use_sentence_transformers = False

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for text"""
        if self.use_sentence_transformers:
            return self.model.encode(text, convert_to_numpy=True)
        else:
            return self.model.embed_text(text)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for batch of texts"""
        if self.use_sentence_transformers:
            return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        else:
            return self.model.embed_batch(texts)


class QuadrantVectorDB:
    """Handles Quadrant Vector DB operations - UNCHANGED"""

    def __init__(self, host: str = "localhost", port: int = 6333, collection_name: str = "pdf_documents"):
        self.collection_name = collection_name

        try:
            self.client = QdrantClient(host=host, port=port)
            # Test connection
            self.client.get_collections()
            logger.info(f"Connected to Quadrant at {host}:{port}")
        except Exception as e:
            logger.error(f"Failed to connect to Quadrant at {host}:{port}")
            logger.error(f"Error: {e}")
            logger.error("Please ensure Quadrant is running. Start it with:")
            logger.error("docker run -p 6333:6333 qdrant/qdrant")
            raise

    def create_collection(self, vector_dim: int):
        """Create collection if it doesn't exist"""
        try:
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]

            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=vector_dim,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created collection: {self.collection_name}")
            else:
                logger.info(f"Collection {self.collection_name} already exists")
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise

    def upsert_vectors(self, vectors: np.ndarray, metadata_list: List[Dict]):
        """Upload vectors with metadata to Quadrant"""
        points = []
        for i, (vector, metadata) in enumerate(zip(vectors, metadata_list)):
            # Generate a unique ID based on chunk_id
            point_id = abs(hash(metadata['chunk_id'])) % (2 ** 31)

            point = PointStruct(
                id=point_id,
                vector=vector.tolist(),
                payload=metadata
            )
            points.append(point)

        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            logger.info(f"Uploaded {len(points)} vectors to Quadrant")
        except Exception as e:
            logger.error(f"Error uploading vectors: {e}")
            raise

    def search_similar(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict]:
        """Search for similar vectors"""
        try:
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector.tolist(),
                limit=top_k,
                with_payload=True
            )

            results = []
            for hit in search_result:
                results.append({
                    'text': hit.payload['text'],
                    'filename': hit.payload['filename'],
                    'page_number': hit.payload['page_number'],
                    'chunk_index': hit.payload['chunk_index'],
                    'score': hit.score
                })

            return results
        except Exception as e:
            logger.error(f"Error searching vectors: {e}")
            return []


class OllamaLLM:
    """Interface for Ollama local LLM - UNCHANGED"""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3"):
        self.base_url = base_url
        self.model = model
        self.api_url = f"{base_url}/api/generate"
        # Keep model loaded to avoid reload delays
        self.keep_alive = "30m"  # Keep for 30 minutes

        # Test connection
        try:
            response = requests.get(f"{base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json()
                available_models = [m['name'] for m in models.get('models', [])]
                if model not in [m.split(':')[0] for m in available_models]:
                    logger.warning(f"Model {model} not found. Available models: {available_models}")
                    logger.warning(f"Run: ollama pull {model}")
                else:
                    logger.info(f"Connected to Ollama with model: {model}")
            else:
                logger.warning("Could not verify Ollama connection")
        except Exception as e:
            logger.error(f"Could not connect to Ollama at {base_url}")
            logger.error(f"Error: {e}")
            logger.error("Please ensure Ollama is running and the model is available:")
            logger.error(f"ollama pull {model}")

    def generate_response_stream(self, prompt: str):
        """Generate streaming response using Ollama"""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,  # Enable streaming
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "num_predict": 256,  # Reduce from 256 to 128
                "num_ctx": 2048,  # Keep this
                "num_thread": 4,  # REDUCE from 8 (less CPU, more GPU)
                "num_gpu": 999,  # Change from 1 to 999 (forces all layers)
                "num_batch": 512,  # Keep this
                "f16_kv": True,  # ADD: Use fp16 for key/value cache
               # "low_vram": False,
                "use_mmap": True,  # Add this - memory mapping
               # "use_mlock": False  # Add this - don't lock memory
            }
        }

        try:
            response = requests.post(self.api_url, json=payload, stream=True, timeout=120)
            response.raise_for_status()

            full_response = ""
            for line in response.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if 'response' in chunk:
                        token = chunk['response']
                        full_response += token
                        print(token, end='', flush=True)  # Print as it generates

                    if chunk.get('done', False):
                        break

            print()  # New line after complete response
            return full_response

        except requests.exceptions.Timeout:
            return "Error: Request timed out. The model might be slow to respond."
        except Exception as e:
            logger.error(f"Error calling Ollama: {e}")
            return f"Error generating response: {e}"


    def generate_response(self, prompt: str) -> str:
        """Generate response using Ollama"""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "num_predict": 256,  # Reduce from 256 to 128
                "num_ctx": 2048,  # Keep this
                "num_thread": 4,  # REDUCE from 8 (less CPU, more GPU)
                "num_gpu": 999,  # Change from 1 to 999 (forces all layers)
                "num_batch": 512,  # Keep this
                "f16_kv": True,  # ADD: Use fp16 for key/value cache
              #  "low_vram": False,  # ADD: Don't limit VRAM usage
                "use_mmap": True,  # Add this - memory mapping
               # "use_mlock": False  # Add this - don't lock memory
            }
        }

        try:
            response = requests.post(self.api_url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "No response generated")
        except requests.exceptions.Timeout:
            return "Error: Request timed out. The model might be slow to respond."
        except Exception as e:
            logger.error(f"Error calling Ollama: {e}")
            return f"Error generating response: {e}"


class EnhancedPDFQASystem:
    """Enhanced PDF QA System with MCP Server Integration"""

    def __init__(self,
                 pdf_folder: str = "pdfs",
                 config_path: str = "config.json",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 quadrant_host: str = "localhost",
                 quadrant_port: int = 6333,
                 ollama_model: str = "llama3.2:3b"):

        self.pdf_folder = Path(pdf_folder)
        self.pdf_folder.mkdir(exist_ok=True)

        # Load configuration
        try:
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        except FileNotFoundError:
            logger.error(f"Configuration file {config_path} not found!")
            raise

        # Initialize components (same as your original system)
        logger.info("Initializing Enhanced PDF QA System with MCP integration...")

        self.pdf_processor = PDFProcessor()
        self.chunker = TextChunker(chunk_size=500, overlap=100)

        # Initialize embedder with error handling
        try:
            self.embedder = VectorEmbedder(embedding_model)
        except Exception as e:
            logger.error(f"Failed to initialize embedder: {e}")
            raise

        # Initialize vector DB with error handling
        try:
            self.vector_db = QuadrantVectorDB(quadrant_host, quadrant_port)
            self.vector_db.create_collection(self.embedder.embedding_dim)
        except Exception as e:
            logger.error(f"Failed to initialize Quadrant Vector DB: {e}")
            raise

        # Initialize LLM
        self.llm = OllamaLLM(model=ollama_model)

        # Initialize MCP Client - NEW INTEGRATION
        try:
            self.mcp_client = SyncMCPClient(self.config)
            logger.info("MCP Client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize MCP Client: {e}")
            if self.config['pdf_qa_integration']['fallback_enabled']:
                logger.warning("Continuing without MCP enhancement (fallback mode)")
                self.mcp_client = None
            else:
                logger.error("MCP server is required. Please start MCP server first.")
                raise

        # Track processed files (unchanged)
        self.processed_files_path = Path("processed_files.json")
        self.processed_files = self._load_processed_files()

        logger.info("Enhanced PDF QA System initialized successfully!")

    def _load_processed_files(self) -> Dict:
        """Load list of processed files with their hashes - UNCHANGED"""
        if self.processed_files_path.exists():
            with open(self.processed_files_path, 'r') as f:
                return json.load(f)
        return {}

    def _save_processed_files(self):
        """Save processed files list - UNCHANGED"""
        with open(self.processed_files_path, 'w') as f:
            json.dump(self.processed_files, f, indent=2)

    def _get_file_hash(self, file_path: str) -> str:
        """Get MD5 hash of file - UNCHANGED"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def process_pdfs(self, reprocess: bool = False):
        """Main PDF preprocessing pipeline - UNCHANGED"""
        pdf_files = list(self.pdf_folder.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDF files found in {self.pdf_folder}")
            logger.info("Please add PDF files to the 'pdfs' folder and try again.")
            return

        logger.info(f"Found {len(pdf_files)} PDF files")

        for pdf_file in pdf_files:
            filename = pdf_file.name
            file_hash = self._get_file_hash(str(pdf_file))

            # Skip if already processed and not reprocessing
            if not reprocess and filename in self.processed_files:
                if self.processed_files[filename] == file_hash:
                    logger.info(f"Skipping {filename} (already processed)")
                    continue

            logger.info(f"Processing {filename}...")

            try:
                # 1. Extract text from PDF
                pages_data = self.pdf_processor.extract_text_from_pdf(str(pdf_file))

                if not pages_data:
                    logger.warning(f"No text found in {filename}")
                    continue

                all_chunks = []
                all_texts = []

                # 2. Process each page
                for page_data in pages_data:
                    # Clean text
                    cleaned_text = self.pdf_processor.clean_text(page_data['text'])

                    if not cleaned_text.strip():
                        continue

                    # Chunk text
                    chunks = self.chunker.chunk_text(cleaned_text, {
                        'filename': page_data['filename'],
                        'page_number': page_data['page_number']
                    })

                    for chunk in chunks:
                        all_chunks.append(chunk)
                        all_texts.append(chunk['text'])

                if not all_texts:
                    logger.warning(f"No processable text extracted from {filename}")
                    continue

                # 3. Generate embeddings
                logger.info(f"Generating {len(all_texts)} embeddings for {filename}...")
                embeddings = self.embedder.embed_batch(all_texts)

                # 4. Upload to Quadrant
                logger.info(f"Uploading to vector database...")
                self.vector_db.upsert_vectors(embeddings, all_chunks)

                # Mark as processed
                self.processed_files[filename] = file_hash
                self._save_processed_files()

                logger.info(f"Successfully processed {filename} ({len(all_chunks)} chunks)")

            except Exception as e:
                logger.error(f"Error processing {filename}: {e}")
                continue

        logger.info("PDF preprocessing completed!")

    def query(self, question: str, top_k: int = 3) -> Dict:
        """Enhanced query method with MCP integration - MAIN CHANGE"""
        logger.info(f"Processing enhanced query: {question}")

        # 1. Generate query embedding (unchanged)
        try:
            query_embedding = self.embedder.embed_text(question)
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}")
            return {
                'answer': f"Error processing query: {e}",
                'sources': [],
                'context_used': "",
                'enhancement_info': {}
            }

        # 2. Search for similar chunks (unchanged)
        similar_chunks = self.vector_db.search_similar(query_embedding, top_k=top_k)

        if not similar_chunks:
            return {
                'answer': "I couldn't find any relevant information in the documents. Please make sure PDFs have been processed.",
                'sources': [],
                'context_used': "",
                'enhancement_info': {}
            }

        # 3. Build context from retrieved chunks (unchanged)
        context_parts = []
        sources = []

        for i, chunk in enumerate(similar_chunks):
            context_parts.append(f"[Context {i + 1}]:\n{chunk['text']}")
            sources.append({
                'filename': chunk['filename'],
                'page_number': chunk['page_number'],
                'score': chunk['score']
            })

        context = "\n\n".join(context_parts)

        # 4. NEW: MCP Enhancement Step
        enhancement_info = {}
        final_prompt = ""

        if self.mcp_client:
            try:
                logger.info("Enhancing context using MCP server...")

                # Connect to MCP server and enhance context
                with self.mcp_client:
                    enhancement_result = self.mcp_client.enhance_pdf_context(
                        question, similar_chunks, context
                    )

                final_prompt = enhancement_result['enhanced_prompt']
                enhancement_info = {
                    'query_analysis': enhancement_result.get('query_analysis', {}),
                    'chunk_analysis': enhancement_result.get('chunk_analysis', {}),
                    'confidence_metrics': enhancement_result.get('confidence_metrics', {}),
                    'api_result': enhancement_result.get('api_result', {}),
                    'processing_info': enhancement_result.get('processing_info', {})
                }

                logger.info(
                    f"Context enhanced successfully. Session: {enhancement_info.get('query_analysis', {}).get('session_id', 'N/A')}")

            except MCPClientError as e:
                logger.error(f"MCP enhancement failed: {e}")
                if self.config['pdf_qa_integration']['fallback_enabled']:
                    logger.warning("Falling back to basic prompt")
                    final_prompt = self._create_basic_prompt(question, context)
                    enhancement_info['error'] = str(e)
                else:
                    return {
                        'answer': f"Enhancement service unavailable: {e}",
                        'sources': sources,
                        'context_used': context,
                        'enhancement_info': {'error': str(e)}
                    }
        else:
            # No MCP client available, use basic prompt
            final_prompt = self._create_basic_prompt(question, context)
            enhancement_info['status'] = 'mcp_disabled'

        # 5. Generate answer using LLM with enhanced prompt
        #answer = self.llm.generate_response(final_prompt)
        answer = self.llm.generate_response_stream(final_prompt)

        return {
            'answer': answer,
            'sources': sources,
            'context_used': context,
            'enhancement_info': enhancement_info
        }

    def _create_basic_prompt(self, question: str, context: str) -> str:
        """Create basic prompt when MCP enhancement is not available"""
        return f"""Based on the following context from PDF documents, please answer the question. If the answer is not found in the context, please say so clearly.

Context:
{context}

Question: {question}

Answer: """

    def test_mcp_connection(self) -> Dict:
        """Test MCP server connection and functionality"""
        if not self.mcp_client:
            return {'status': 'disabled', 'message': 'MCP client not initialized'}

        try:
            with self.mcp_client:
                # Test server info
                server_info = self.mcp_client.get_server_info()

                # Test query classification
                test_classification = self.mcp_client.classify_query("Test query for connection")

                return {
                    'status': 'connected',
                    'server_info': server_info,
                    'test_classification': test_classification
                }

        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }


def main():
    """Enhanced main function with MCP integration"""
    import argparse

    parser = argparse.ArgumentParser(description="Enhanced PDF QA System with MCP Server")
    parser.add_argument("--pdf-folder", default="pdfs", help="Folder containing PDF files")
    parser.add_argument("--config", default="config.json", help="Configuration file path")
    parser.add_argument("--process", action="store_true", help="Process PDFs")
    parser.add_argument("--reprocess", action="store_true", help="Reprocess all PDFs")
    parser.add_argument("--query", type=str, help="Query the system")
    parser.add_argument("--interactive", action="store_true", help="Start interactive mode")
    parser.add_argument("--test-mcp", action="store_true", help="Test MCP server connection")

    args = parser.parse_args()

    try:
        # Initialize enhanced system
        qa_system = EnhancedPDFQASystem(
            pdf_folder=args.pdf_folder,
            config_path=args.config
        )

        if args.test_mcp:
            print("\n🔧 Testing MCP Server Connection...")
            test_result = qa_system.test_mcp_connection()
            print("MCP Test Result:")
            print(json.dumps(test_result, indent=2))
            return

        if args.process or args.reprocess:
            qa_system.process_pdfs(reprocess=args.reprocess)

        if args.query:
            result = qa_system.query(args.query)
            print("\n" + "=" * 60)
            print("🤖 ENHANCED ANSWER:")
            print("=" * 60)
            print(result['answer'])
            print("\n" + "=" * 60)
            print("📚 SOURCES:")
            print("=" * 60)
            for i, source in enumerate(result['sources'], 1):
                print(f"{i}. {source['filename']} (Page {source['page_number']}) - Score: {source['score']:.3f}")

            if result['enhancement_info']:
                print("\n" + "=" * 60)
                print("⚡ ENHANCEMENT INFO:")
                print("=" * 60)

                if 'query_analysis' in result['enhancement_info']:
                    qa = result['enhancement_info']['query_analysis']
                    print(f"Query Classification: {qa.get('domains', [])} | {qa.get('intents', [])}")
                    print(f"Complexity: {qa.get('complexity', 'N/A')} | Session: {qa.get('session_id', 'N/A')}")

                if 'confidence_metrics' in result['enhancement_info']:
                    cm = result['enhancement_info']['confidence_metrics']
                    print(f"Overall Confidence: {cm.get('overall_confidence', 0):.2f}")

        if args.interactive:
            print("\n🚀 Enhanced PDF QA System - Interactive Mode")
            print("Features: MCP-enhanced context, query classification, domain knowledge")
            print("Type 'quit' to exit\n")

            while True:
                try:
                    question = input("❓ Your question: ").strip()
                    if question.lower() in ['quit', 'exit', 'q']:
                        break

                    if not question:
                        continue

                    result = qa_system.query(question)

                    print("\n" + "=" * 60)
                    print("🤖 ENHANCED ANSWER:")
                    print("=" * 60)
                    print(result['answer'])
                    print("\n📚 SOURCES:")
                    for i, source in enumerate(result['sources'], 1):
                        print(
                            f"  {i}. {source['filename']} (Page {source['page_number']}) - Score: {source['score']:.3f}")

                    # Show enhancement info
                    if result['enhancement_info'] and 'query_analysis' in result['enhancement_info']:
                        qa = result['enhancement_info']['query_analysis']
                        print(
                            f"\n⚡ Enhanced with: {qa.get('domains', [])} analysis | Session: {qa.get('session_id', 'N/A')}")

                    print("\n")

                except KeyboardInterrupt:
                    print("\nGoodbye!")
                    break
                except Exception as e:
                    print(f"Error: {e}")

    except Exception as e:
        logger.error(f"System initialization failed: {e}")
        print("\nPlease check that all services are running:")
        print("1. Quadrant Vector DB: docker run -p 6333:6333 qdrant/qdrant")
        print("2. Ollama: ollama pull llama3")
        print("3. MCP Server: python mcp_server.py")
        sys.exit(1)


if __name__ == "__main__":
    main()