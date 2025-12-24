import uuid
import logging
import tempfile
from typing import List, Dict, Any, Optional
from pathlib import Path

import requests
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import PyPDF2
import docx2txt
from fastapi import HTTPException, UploadFile

from config import settings

logger = logging.getLogger(__name__)


class EmbeddingEncoder:
    """Wrapper for sentence-transformers embedding generation"""
    
    def __init__(self, model_name: str):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded successfully")
    
    def encode(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()
    
    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()



class QdrantVectorDB:
    """Qdrant Cloud vector database client"""

    def __init__(self, url: str, api_key: str, collection_name: str):
        logger.info(f"Connecting to Qdrant Cloud: {url}")
        self.client = QdrantClient(
            url=url,
            api_key=api_key,
            timeout=settings.QDRANT_TIMEOUT
        )
        self.collection_name = collection_name
        self._ensure_collection()

    def _ensure_collection(self):
        """Check for existence; create ONLY if missing."""
        from qdrant_client.http.models import VectorParams, Distance
        
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)

        if exists:
            logger.info(f"Using existing collection '{self.collection_name}'")
            return

        logger.info(f"Collection '{self.collection_name}' not found. Creating...")
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=settings.EMBEDDING_DIM,
                distance=Distance.COSINE
            ),
            hnsw_config={
                "m": settings.HNSW_M,
                "ef_construct": settings.HNSW_EF_CONSTRUCT
            }
        )

    def upsert_documents(self, documents: List[Document], embeddings: List[List[float]]):
        """Upload LangChain documents with embeddings to Qdrant"""

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={
                    "text": doc.page_content,
                    "metadata": doc.metadata
                }
            )
            for doc, embedding in zip(documents, embeddings)
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

        logger.info(f"Upserted {len(points)} documents to Qdrant")

    def search(self, query_embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
        """Search for similar documents using the latest Qdrant API"""

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k
        ).points 

        contexts = []
        for result in results:
            payload = result.payload or {}
            metadata = payload.get("metadata", {})
            
            contexts.append({
                "text": payload.get("text", ""),
                "metadata": {
                    "document_id": metadata.get("document_id", ""),
                    "source": metadata.get("source", ""),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "score": result.score
                }
            })

        logger.info(f"Retrieved {len(contexts)} contexts from Qdrant")
        return contexts


class HFSpaceLLMClient:
    """HTTP client for Hugging Face Space LLM using requests library"""
    
    def __init__(self, base_url: str, endpoint: str, token: Optional[str] = None):
        self.url = f"{base_url}{endpoint}"
        self.token = token
        self.session = requests.Session()
        logger.info(f"Initialized LLM client for: {self.url}")
    
    def generate(self, prompt: str) -> str:
        """Generate completion from LLM"""
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        
        payload = {
            "query": prompt  
        }
        
        try:
            logger.info("Calling LLM API...")
            response = self.session.post(
                self.url,
                json=payload,
                headers=headers,
                timeout=settings.LLM_TIMEOUT
            )
            response.raise_for_status()
            
            result = response.json()
            
            answer = result.get("response", "")
            
            if not answer:
                answer = result.get("generated_text", result.get("text", str(result)))
            
            logger.info("LLM response received")
            return answer.strip()
            
        except requests.exceptions.Timeout:
            logger.error("LLM API timeout")
            raise HTTPException(status_code=504, detail="LLM API timeout")
        except requests.exceptions.HTTPError as e:
            logger.error(f"LLM API HTTP error: {e}")
            raise HTTPException(status_code=500, detail=f"LLM API error: {str(e)}")
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")
    
    def __del__(self):
        self.session.close()


class RAGPrompts:
    """LangChain prompt templates for RAG"""
    
    @staticmethod
    def get_qa_prompt() -> PromptTemplate:
        """Get QA prompt template"""
        template = """You are a helpful assistant that answers questions based strictly on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer ONLY using information from the context above
- If the context doesn't contain enough information to answer, respond with: "I cannot answer this question based on the provided context."
- Be concise and direct
- Do not add information not present in the context

Answer:"""
        
        return PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
    
    @staticmethod
    def format_contexts(contexts: List[Dict[str, Any]]) -> str:
        """Format retrieved contexts for prompt"""
        formatted = []
        for i, ctx in enumerate(contexts, 1):
            formatted.append(f"[Document {i}]\n{ctx['text']}")
        return "\n\n".join(formatted)



class DocumentChunker:
    """Smart text chunking using LangChain's RecursiveCharacterTextSplitter"""
    
    def __init__(self, chunk_size: int, overlap: int):
        """
        Initialize chunker with token-aware splitting
        
        Args:
            chunk_size: Target size in tokens (not words!)
            overlap: Overlap size in tokens
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""]
        )
        
        logger.info(f"Initialized DocumentChunker with chunk_size={chunk_size}, overlap={overlap}")
    
    def chunk_document(
        self, 
        text: str, 
        document_id: str, 
        source: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Split document into chunks and return as LangChain Document objects
        
        Args:
            text: Document text to chunk
            document_id: Unique document identifier
            source: Document source (filename, URL, etc.)
            metadata: Additional metadata to attach to chunks
            
        Returns:
            List of LangChain Document objects with metadata
        """
        chunks = self.splitter.split_text(text)
        
        documents = []
        for chunk_index, chunk_text in enumerate(chunks):
            chunk_metadata = {
                "document_id": document_id,
                "source": source,
                "chunk_index": chunk_index,
                "total_chunks": len(chunks)
            }
            
            if metadata:
                chunk_metadata.update(metadata)
            
            doc = Document(
                page_content=chunk_text,
                metadata=chunk_metadata
            )
            documents.append(doc)
        
        logger.info(f"Created {len(documents)} chunks from document {document_id}")
        return documents


class DocumentLoader:
    """Load and extract text from various file formats without LangChain loaders"""
    
    @classmethod
    async def load_file(cls, file: UploadFile) -> tuple[str, str]:
        """
        Load file and extract text content
        
        Args:
            file: FastAPI UploadFile object
            
        Returns:
            Tuple of (extracted_text, file_extension)
        """
        file_extension = Path(file.filename).suffix.lower()
        
        if file_extension not in settings.SUPPORTED_FILE_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {file_extension}. Supported: {settings.SUPPORTED_FILE_TYPES}"
            )
        
        content = await file.read()
        
        if len(content) > settings.MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE / 1024 / 1024}MB"
            )
        
        try:
            logger.info(f"Loading {file_extension} file: {file.filename}")
            
            if file_extension == ".pdf":
                text = cls._extract_pdf(content)
            elif file_extension == ".docx":
                text = cls._extract_docx(content)
            elif file_extension == ".txt":
                text = cls._extract_txt(content)
            elif file_extension == ".md":
                text = cls._extract_txt(content)  
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"No loader available for {file_extension}"
                )
            
            logger.info(f"Successfully extracted {len(text)} characters from {file.filename}")
            return text, file_extension
            
        except Exception as e:
            logger.error(f"Error loading file {file.filename}: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Failed to process file: {str(e)}"
            )
    
    @staticmethod
    def _extract_pdf(content: bytes) -> str:
        """Extract text from PDF"""
        import io
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
        text = []
        for page in pdf_reader.pages:
            text.append(page.extract_text())
        return "\n\n".join(text)
    
    @staticmethod
    def _extract_docx(content: bytes) -> str:
        """Extract text from DOCX"""
        import io
        with io.BytesIO(content) as docx_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            
            try:
                text = docx2txt.process(tmp_path)
                return text
            finally:
                Path(tmp_path).unlink()
    
    @staticmethod
    def _extract_txt(content: bytes) -> str:
        """Extract text from TXT/MD"""
        return content.decode('utf-8', errors='ignore')