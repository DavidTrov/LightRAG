from __future__ import annotations

from pydantic import BaseModel
from typing import Any, Optional


class GPTKeywordExtractionFormat(BaseModel):
    high_level_keywords: list[str]
    low_level_keywords: list[str]


class EntityRecord(BaseModel):
    """Single entity extraction record."""
    entity_name: str
    entity_type: str
    entity_description: str


class RelationRecord(BaseModel):
    """Single relation extraction record."""
    source_entity: str
    target_entity: str
    relationship_keywords: str
    relationship_description: str


class GPTEntityExtractionFormat(BaseModel):
    """Structured format for entity and relationship extraction.
    
    This schema enforces the output structure for entity extraction,
    replacing the tuple-delimiter based parsing with JSON schema validation.
    """
    entities: list[EntityRecord]
    relationships: list[RelationRecord]


class KnowledgeGraphNode(BaseModel):
    id: str
    labels: list[str]
    properties: dict[str, Any]  # anything else goes here


class KnowledgeGraphEdge(BaseModel):
    id: str
    type: Optional[str]
    source: str  # id of source node
    target: str  # id of target node
    properties: dict[str, Any]  # anything else goes here


class KnowledgeGraph(BaseModel):
    nodes: list[KnowledgeGraphNode] = []
    edges: list[KnowledgeGraphEdge] = []
    is_truncated: bool = False
