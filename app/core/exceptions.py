from http import HTTPStatus


class AIServiceError(Exception):
    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    default_message: str = "AI service error occurred"

    def __init__(self, message: str | None = None, status_code: int | None = None):
        self.message = message or self.default_message
        if status_code is not None:
            self.status_code = status_code
        super().__init__(self.message)


class ModelConnectionError(AIServiceError):
    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    default_message = "Failed to connect to Ollama server"


class ModelOutputError(AIServiceError):
    status_code = HTTPStatus.BAD_GATEWAY
    default_message = "The language model returned an invalid response"


class DocumentProcessingError(AIServiceError):
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    default_message = "Error occurred while processing document"


class VectorStoreError(AIServiceError):
    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    default_message = "Qdrant vector store error"


class PromptInputError(AIServiceError):
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    default_message = "Invalid prompt input"


class PromptNotFoundError(AIServiceError):
    status_code = HTTPStatus.NOT_FOUND

    def __init__(self, prompt_name: str):
        super().__init__(f"Prompt template not found: {prompt_name}")
