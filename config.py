import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL = "gpt-3.5-turbo"
    VECTOR_STORE_TYPE = "faiss"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K = 4
    TEMPERATURE = 0.7
    MAX_TOKENS = 500