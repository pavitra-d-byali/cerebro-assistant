from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # LLM settings
    LLM_PROVIDER: str = "openai"  # or "local"
    OPENAI_API_KEY: Optional[str] = None
    # Embeddings / vector DB
    VECTOR_DB: str = "chroma"  # "pinecone", "weaviate", "chroma"
    CHROMA_DIR: str = "./data/chroma"
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    # Other
    MAX_CONTEXT_TOKENS: int = 2000
    DEFAULT_TOP_K: int = 3

    class Config:
        env_file = ".env"

settings = Settings()
