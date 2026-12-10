from pydantic import BaseModel, Field


class DocumentIngestionResponse(BaseModel):
    course_id: str
    document_id: str
    filename: str
    chunks_created: int = Field(ge=1)
