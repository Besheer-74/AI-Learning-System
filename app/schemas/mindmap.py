from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class MindMapRequest(BaseModel):
    course_id: str = Field(..., min_length=1)
    document_id: str | None = Field(default=None)
    topic: str | None = Field(default=None)
    max_depth: int = Field(default=3, ge=2, le=5)
    max_nodes: int = Field(default=18, ge=3, le=50)
    target_language: str | None = Field(default=None)

    @field_validator("course_id", mode="before")
    @classmethod
    def _strip_course_id(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("document_id", "topic", "target_language", mode="before")
    @classmethod
    def _clean_optional_str(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


class MindMapNode(BaseModel):
    id: str
    label: str
    level: int = Field(default=0, ge=0)
    summary: str | None = Field(default=None)


class MindMapEdge(BaseModel):
    source: str
    target: str
    relation: str


class MindMapContent(BaseModel):
    root_id: str
    title: str
    nodes: list[MindMapNode] = Field(default_factory=list)
    edges: list[MindMapEdge] = Field(default_factory=list)


class MindMapResponse(BaseModel):
    mind_map: MindMapContent
    sources: list[str] = Field(default_factory=list)
