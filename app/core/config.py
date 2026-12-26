from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    APP_NAME: str = "ai-service"
    APP_ENV: str = "development"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "qwen3.5:4b"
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
    SUMMARY_MODEL: str = ""
    EMBEDDING_FALLBACK_MODEL: str = ""
    RERANK_ENABLED: bool = False
    RERANK_MODEL: str = ""
    WHISPER_MODEL: str = "small"
    YTDLP_FORMAT: str = "ba[ext=m4a]/bestaudio[ext=m4a]/140/bestaudio/best"
    YTDLP_COOKIES: str = ""
    YTDLP_RETRIES: int = 3
    MAP_REDUCE_TRIGGER_CHARS: int = 12000
    MAP_REDUCE_WINDOW_CHARS: int = 2400
    MAP_REDUCE_OVERLAP_CHARS: int = 250
    MAP_REDUCE_MAX_WINDOWS: int = 16
    CELERY_BROKER_URL: str = ""
    CELERY_RESULT_BACKEND: str = ""
    CORS_ORIGINS: str = "*"
    SERVICE_API_KEY: str = ""
    RATE_LIMIT_REQUESTS: int = 0
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    TUTOR_CONFIDENCE_THRESHOLD: float = 0.30
    EMBEDDING_EXPECTED_DIM: int = 0
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()