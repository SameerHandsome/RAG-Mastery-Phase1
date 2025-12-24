import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

load_dotenv() 

@dataclass
class Settings:
    QDRANT_URL: str = ""
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION_NAME: str = "documents"

    HF_SPACE_URL: str = ""
    HF_SPACE_ENDPOINT: str = ""
    HF_TOKEN: Optional[str] = None

    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 3

    LLM_TIMEOUT: int = 80
    QDRANT_TIMEOUT: int = 10

    HNSW_M: int = 16
    HNSW_EF_CONSTRUCT: int = 100

    MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024
    SUPPORTED_FILE_TYPES: list = None

    def __post_init__(self):
        self.QDRANT_URL = os.getenv("QDRANT_URL")
        self.QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
        self.QDRANT_COLLECTION_NAME = os.getenv(
            "QDRANT_COLLECTION_NAME", self.QDRANT_COLLECTION_NAME
        )

        self.HF_SPACE_URL = os.getenv("HF_SPACE_URL")
        self.HF_SPACE_ENDPOINT = os.getenv(
            "HF_SPACE_ENDPOINT", self.HF_SPACE_ENDPOINT
        )
        self.HF_TOKEN = os.getenv("HF_TOKEN")

        self.CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", self.CHUNK_SIZE))
        self.CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", self.CHUNK_OVERLAP))
        self.TOP_K = int(os.getenv("TOP_K", self.TOP_K))

        if self.SUPPORTED_FILE_TYPES is None:
            self.SUPPORTED_FILE_TYPES = [".pdf", ".docx", ".txt", ".md"]


settings = Settings()

