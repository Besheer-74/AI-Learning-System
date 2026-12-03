from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
  
    APP_NAME: str = "ai-service"
    APP_ENV: str = "development"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "qwen2.5-coder:7b"
    EMBEDDING_MODEL: str = "qwen3-embedding:0.6b"
    LLM_NUM_CTX: int = 4096
    LLM_TEMPERATURE: float = 0.3
    ENABLE_THINKING_DEFAULT: bool = False
    DOCLING_DO_OCR: bool = False
    CHUNK_SIZE: int = 700
    CHUNK_OVERLAP: int = 100
    QDRANT_USE_LOCAL_DISK: bool = True
    QDRANT_LOCAL_PATH: str = "./qdrant_db"
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    COURSE_COLLECTION_NAME: str = "course_materials"
    COMMUNITY_COLLECTION_NAME: str = "community_questions"
    TOP_K_CHUNKS: int = 4
    DUPLICATE_SIMILARITY_THRESHOLD: float = 0.85
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()