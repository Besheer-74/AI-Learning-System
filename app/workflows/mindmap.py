from __future__ import annotations

from http import HTTPStatus

from app.core.exceptions import AIServiceError
from app.core.prompt_manager import prompt_manager
from app.models.embeddings import embeddings
from app.models.llm import llm
from app.schemas.mindmap import (
    MindMapContent,
    MindMapEdge,
    MindMapNode,
    MindMapRequest,
    MindMapResponse,
)
from app.workflows.common import (
    DEFAULT_MAX_CONTEXT_CHARS,
    assemble_context_and_sources,
    format_missing_chunks_message,
    parse_llm_json,
    retrieve_chunks,
)


class MindMapNotFoundError(AIServiceError):
    status_code = HTTPStatus.NOT_FOUND
    default_message = "No matching course material chunks found for mind map"


def _sanitize_mind_map(mind_map: MindMapContent) -> MindMapContent:
    unique_nodes: list[MindMapNode] = []
    seen_ids: set[str] = set()
    for node in mind_map.nodes:
        if node.id not in seen_ids:
            seen_ids.add(node.id)
            unique_nodes.append(node)

    root_id = mind_map.root_id
    if unique_nodes and root_id not in seen_ids:
        level_zero = next((n.id for n in unique_nodes if n.level == 0), None)
        root_id = level_zero or unique_nodes[0].id

    valid_edges: list[MindMapEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for edge in mind_map.edges:
        if (
            edge.source in seen_ids
            and edge.target in seen_ids
            and edge.source != edge.target
        ):
            edge_key = (edge.source, edge.target, edge.relation)
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                valid_edges.append(edge)

    return MindMapContent(
        root_id=root_id,
        title=mind_map.title,
        nodes=unique_nodes,
        edges=valid_edges,
    )


async def generate_mind_map(request: MindMapRequest) -> MindMapResponse:
    query_vector: list[float] | None = None
    if request.topic is not None:
        query_vector = await embeddings.aembed(request.topic)

    payloads = await retrieve_chunks(
        request.course_id,
        request.document_id,
        query_vector,
    )
    max_chars = min(DEFAULT_MAX_CONTEXT_CHARS, prompt_manager.max_content_chars - 500)
    combined_content, sources, _ = assemble_context_and_sources(
        payloads,
        max_chars=max_chars,
        spread=request.topic is None,
    )

    if not combined_content:
        raise MindMapNotFoundError(
            format_missing_chunks_message(
                request.course_id,
                request.document_id,
                request.topic,
            )
        )

    messages = prompt_manager.build_mindmap_messages(
        content=combined_content,
        central_topic=request.topic,
        max_nodes=request.max_nodes,
        max_depth=request.max_depth,
        target_language=request.target_language,
        json_schema=MindMapContent,
    )

    raw_output = await llm.agenerate(messages, json_schema=MindMapContent)
    parsed = parse_llm_json(raw_output, MindMapContent, label="mind map")
    mind_map = _sanitize_mind_map(parsed)
    return MindMapResponse(mind_map=mind_map, sources=sources)
