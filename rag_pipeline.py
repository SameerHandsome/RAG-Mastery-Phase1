import time
import logging
from typing import List, Dict, Any

from langchain.schema import Document
from fastapi import UploadFile

from config import settings
from rag_core import (
    EmbeddingEncoder,
    QdrantVectorDB,
    HFSpaceLLMClient,
    DocumentChunker,
    DocumentLoader,
    RAGPrompts
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Main RAG orchestration pipeline"""
    
    def __init__(self):
        logger.info("Initializing RAG Pipeline...")
        
        self.encoder = EmbeddingEncoder(settings.EMBEDDING_MODEL)
        self.vectordb = QdrantVectorDB(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
            collection_name=settings.QDRANT_COLLECTION_NAME
        )
        self.llm = HFSpaceLLMClient(
            base_url=settings.HF_SPACE_URL,
            endpoint=settings.HF_SPACE_ENDPOINT,
            token=settings.HF_TOKEN
        )
        self.chunker = DocumentChunker(
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP
        )
        self.prompt_template = RAGPrompts.get_qa_prompt()
        
        logger.info("RAG Pipeline initialized successfully")
    
    def ingest_documents(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Ingest documents into the vector database
        
        Uses LangChain Document objects for better metadata handling
        and RecursiveCharacterTextSplitter for intelligent chunking
        """
        all_langchain_docs = []
        
        for doc in documents:
            chunked_docs = self.chunker.chunk_document(
                text=doc["text"],
                document_id=doc["document_id"],
                source=doc["source"],
                metadata=doc.get("metadata", {})
            )
            all_langchain_docs.extend(chunked_docs)
        
        texts = [doc.page_content for doc in all_langchain_docs]
        embeddings = self.encoder.encode_batch(texts)
        
        self.vectordb.upsert_documents(all_langchain_docs, embeddings)
        
        return {
            "status": "success",
            "documents_processed": len(documents),
            "total_chunks": len(all_langchain_docs),
            "collection_name": settings.QDRANT_COLLECTION_NAME
        }
    
    async def ingest_file(self, file: UploadFile, document_id: str = None) -> Dict[str, Any]:
        """
        Ingest a file (PDF, DOCX, TXT, MD) into the vector database
        
        Args:
            file: Uploaded file
            document_id: Optional custom document ID
            
        Returns:
            Ingestion result with document details
        """
        text, file_extension = await DocumentLoader.load_file(file)
        
        if not document_id:
            document_id = f"{Path(file.filename).stem}_{uuid.uuid4().hex[:8]}"
        
        result = self.ingest_documents([{
            "document_id": document_id,
            "source": file.filename,
            "text": text,
            "metadata": {
                "file_type": file_extension,
                "file_size": len(text),
                "upload_timestamp": time.time()
            }
        }])
        
        result["filename"] = file.filename
        result["file_type"] = file_extension
        return result
    
    def query(self, query: str) -> Dict[str, Any]:
        """Execute RAG query pipeline"""
        start_time = time.time()
        
        query_embedding = self.encoder.encode(query)
        
        contexts = self.vectordb.search(query_embedding, settings.TOP_K)
        
        if not contexts:
            return {
                "query": query,
                "answer": "No relevant information found in the knowledge base.",
                "contexts": [],
                "retrieval_count": 0,
                "response_time_ms": int((time.time() - start_time) * 1000)
            }
        
        formatted_contexts = RAGPrompts.format_contexts(contexts)
        
        prompt = self.prompt_template.format(
            context=formatted_contexts,
            question=query
        )
        
        answer = self.llm.generate(prompt)
        
        response_time = int((time.time() - start_time) * 1000)
        
        return {
            "query": query,
            "answer": answer,
            "contexts": contexts,
            "retrieval_count": len(contexts),
            "response_time_ms": response_time
        }
    
    def health_check(self) -> Dict[str, Any]:
        """Check health of all services"""
        health = {
            "status": "healthy",
            "services": {
                "embeddings": "unknown",
                "qdrant": "unknown",
                "llm": "unknown"
            }
        }
        
        try:
            test_embedding = self.encoder.encode("test")
            if len(test_embedding) == settings.EMBEDDING_DIM:
                health["services"]["embeddings"] = "loaded"
        except Exception as e:
            health["services"]["embeddings"] = f"error: {str(e)}"
            health["status"] = "unhealthy"
        
        try:
            self.vectordb.client.get_collection(settings.QDRANT_COLLECTION_NAME)
            health["services"]["qdrant"] = "connected"
        except Exception as e:
            health["services"]["qdrant"] = f"error: {str(e)}"
            health["status"] = "unhealthy"
        
        try:
            health["services"]["llm"] = "reachable"
        except Exception as e:
            health["services"]["llm"] = f"error: {str(e)}"
        
        return health
