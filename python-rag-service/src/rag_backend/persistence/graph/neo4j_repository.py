import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from neo4j import AsyncDriver, AsyncTransaction  # type: ignore

from rag_backend.core.models.graph_read import (
    ChildrenLookup,
    ConceptMentionsLookup,
    GraphEdge,
    GraphNode,
    GraphSummary,
    OutgoingReferencesLookup,
    ParentLookup,
)
from rag_backend.core.rag.ingestion.graph_dto import GraphPayload

logger = logging.getLogger(__name__)


class Neo4jRepository:

    def __init__(self, driver: AsyncDriver):
        self.driver = driver

    async def setup_constraints(self) -> None:
        queries = [
            "CREATE CONSTRAINT law_unit_id IF NOT EXISTS FOR (n:LawUnit) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (n:Concept) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT category_name IF NOT EXISTS FOR (n:Category) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT external_law_id IF NOT EXISTS FOR (n:ExternalLawNode) REQUIRE n.id IS UNIQUE"
        ]

        async with self.driver.session() as session:
            for query in queries:
                try:
                    await session.run(query)
                except Exception as e:
                    logger.error(f"Failed to create constraint: {e}")
        logger.info("Neo4j Constraints verified.")

    # ==========================================
    # READ / ADMIN OPERATIONS
    # ==========================================

    async def count_nodes(self) -> int:
        """Count every node in the graph. Diagnostic; not load-bearing.
        """
        async with self.driver.session() as session:
            result = await session.run("MATCH (n) RETURN count(n) as count")
            record = await result.single()
            if record is None:
                return 0
            return int(record["count"])

    async def get_all_lawunit_ids(self) -> Set[str]:
        """Return the set of all LawUnit node IDs currently in the graph.
        """
        ids: Set[str] = set()
        async with self.driver.session() as session:
            result = await session.run("MATCH (n:LawUnit) RETURN n.id as id")
            async for record in result:
                ids.add(record["id"])
        return ids

    async def wipe_all(self) -> None:
        """Detach-delete every node in the graph. Total tear-down.
        """
        async with self.driver.session() as session:
            await session.run("MATCH (n) DETACH DELETE n")
        logger.info("Neo4j graph wiped (DETACH DELETE on all nodes).")

    async def upsert_payload(self, payload: GraphPayload, corpus_version: str) -> None:
        """
        Unit of Work Pattern: Executes the entire GraphPayload within a single transaction.
        If any part fails, the entire batch rolls back to prevent orphaned nodes.
        """
        async with self.driver.session() as session:
            try:
                await session.execute_write(self._execute_batch_upsert, payload, corpus_version)
            except Exception as e:
                logger.error(f"Neo4j Transaction Failed. Rolled back payload. Error: {e}")
                raise

    async def sweep_stale_lawunits(self, current_version: str) -> int:
        """Delete LawUnit nodes whose corpus_version != current_version.
        """
        query = """
        MATCH (n:LawUnit)
        WHERE n.corpus_version IS NULL OR n.corpus_version <> $current_version
        WITH n, count(n) AS _c
        DETACH DELETE n
        RETURN count(_c) AS deleted
        """
        async with self.driver.session() as session:
            result = await session.run(query, current_version=current_version)
            record = await result.single()
            deleted = record["deleted"] if record else 0
        logger.info(
            "Swept %d stale LawUnit node(s) not matching corpus_version=%s.",
            deleted, current_version[:12],
        )
        return deleted

    # ==========================================
    # READ TRAVERSAL OPERATIONS
    # ==========================================


    async def get_part_of_parents_for(
        self, unit_ids: Sequence[str]
    ) -> Mapping[str, ParentLookup]:
        """Resolve each input id's PART_OF parent in one round-trip."""
        if not unit_ids:
            return {}

        query = """
        UNWIND $ids AS input_id
        OPTIONAL MATCH (n:LawUnit {id: input_id})
        RETURN input_id,
               n IS NOT NULL AS exists,
               [(n)-[:PART_OF]->(p:LawUnit) | p.id] AS parent_ids
        """

        result: Dict[str, ParentLookup] = {}
        async with self.driver.session() as session:
            cursor = await session.run(query, ids=list(unit_ids))
            async for record in cursor:
                input_id = record["input_id"]
                exists = bool(record["exists"])
                parent_ids = record["parent_ids"] or []
                parent_id = sorted(parent_ids)[0] if parent_ids else None
                result[input_id] = ParentLookup(
                    exists=exists,
                    parent_id=parent_id,
                )
        return result

    async def get_part_of_children_for(
        self, unit_ids: Sequence[str]
    ) -> Mapping[str, ChildrenLookup]:
        """Resolve each input id's PART_OF children in one round-trip."""
        if not unit_ids:
            return {}

        query = """
        UNWIND $ids AS input_id
        OPTIONAL MATCH (n:LawUnit {id: input_id})
        RETURN input_id,
               n IS NOT NULL AS exists,
               [(n)<-[:PART_OF]-(c:LawUnit) | c.id] AS child_ids
        """

        result: Dict[str, ChildrenLookup] = {}
        async with self.driver.session() as session:
            cursor = await session.run(query, ids=list(unit_ids))
            async for record in cursor:
                input_id = record["input_id"]
                exists = bool(record["exists"])
                child_ids = record["child_ids"] or []
                result[input_id] = ChildrenLookup(
                    exists=exists,
                    child_ids=tuple(sorted(child_ids)),
                )
        return result

    async def get_outgoing_references_for(
        self, unit_ids: Sequence[str]
    ) -> Mapping[str, OutgoingReferencesLookup]:
        if not unit_ids:
            return {}

        query = """
        UNWIND $ids AS input_id
        OPTIONAL MATCH (n:LawUnit {id: input_id})
        RETURN input_id,
               n IS NOT NULL AS exists,
               [(n)-[:REFERENCES]->(t:LawUnit) | t.id] AS target_ids
        """

        result: Dict[str, OutgoingReferencesLookup] = {}
        async with self.driver.session() as session:
            cursor = await session.run(query, ids=list(unit_ids))
            async for record in cursor:
                input_id = record["input_id"]
                exists = bool(record["exists"])
                target_ids = record["target_ids"] or []
                result[input_id] = OutgoingReferencesLookup(
                    exists=exists,
                    target_ids=tuple(sorted(target_ids)),
                )
        return result

    async def get_lawunits_mentioning_surface_forms(
        self, surface_forms: Sequence[str]
    ) -> Mapping[str, ConceptMentionsLookup]:
        if not surface_forms:
            return {}

        query = """
        UNWIND $forms AS form
        OPTIONAL MATCH (c:Concept) WHERE form IN c.surface_forms
        WITH form, c
        OPTIONAL MATCH (c)<-[:MENTIONS]-(u:LawUnit)
        WITH form, count(DISTINCT c) AS concept_count,
                    collect(DISTINCT u.id) AS raw_unit_ids
        RETURN form,
               concept_count > 0 AS exists,
               [uid IN raw_unit_ids WHERE uid IS NOT NULL] AS source_unit_ids
        """

        result: Dict[str, ConceptMentionsLookup] = {}
        async with self.driver.session() as session:
            cursor = await session.run(query, forms=list(surface_forms))
            async for record in cursor:
                form = record["form"]
                exists = bool(record["exists"])
                ids = record["source_unit_ids"] or []
                result[form] = ConceptMentionsLookup(
                    exists=exists,
                    source_unit_ids=tuple(sorted(ids)),
                )
        return result

    # ==========================================
    # WHOLE-GRAPH READ (inspection surface)
    # ==========================================


    async def dump_graph_summary(
        self,
        node_label_filter: Optional[Sequence[str]] = None,
        edge_type_filter: Optional[Sequence[str]] = None,
    ) -> GraphSummary:
        labels_param: Optional[List[str]] = (
            list(node_label_filter) if node_label_filter else None
        )
        types_param: Optional[List[str]] = (
            list(edge_type_filter) if edge_type_filter else None
        )

        nodes_query = """
        MATCH (n)
        WHERE $labels IS NULL OR any(l IN labels(n) WHERE l IN $labels)
        RETURN elementId(n) AS id,
               labels(n) AS labels,
               properties(n) AS properties
        """
        edges_query = """
        MATCH (s)-[r]->(t)
        WHERE $types IS NULL OR type(r) IN $types
        RETURN elementId(r) AS id,
               type(r) AS type,
               elementId(s) AS source,
               elementId(t) AS target,
               properties(r) AS properties
        """

        nodes: List[GraphNode] = []
        edges: List[GraphEdge] = []
        async with self.driver.session() as session:
            nodes_cursor = await session.run(nodes_query, labels=labels_param)
            async for record in nodes_cursor:
                nodes.append(self._record_to_node(record))

            edges_cursor = await session.run(edges_query, types=types_param)
            async for record in edges_cursor:
                edges.append(self._record_to_edge(record))

        return GraphSummary(nodes=nodes, edges=edges)

    @staticmethod
    def _record_to_node(record: Any) -> GraphNode:
        return GraphNode(
            id=record["id"],
            labels=tuple(record["labels"] or ()),
            properties=dict(record["properties"] or {}),
        )

    @staticmethod
    def _record_to_edge(record: Any) -> GraphEdge:
        return GraphEdge(
            id=record["id"],
            type=record["type"],
            source=record["source"],
            target=record["target"],
            properties=dict(record["properties"] or {}),
        )

    # ==========================================
    # WRITE PATH (transactional)
    # ==========================================

    async def _execute_batch_upsert(self, tx: AsyncTransaction, payload: GraphPayload, corpus_version: str) -> None:
        """
        Executes the optimized UNWIND queries sequentially.
        Nodes MUST be created before Edges.
        """
        # 1. UPSERT NODES
        if payload.law_units:
            await self._upsert_law_units(tx, [u.model_dump(mode='json') for u in payload.law_units], corpus_version)

        if payload.concepts:
            await self._upsert_concepts(tx, [c.model_dump(mode='json') for c in payload.concepts])

        if payload.categories:
            await self._upsert_categories(tx, [c.model_dump(mode='json') for c in payload.categories])

        if payload.external_laws:
            await self._upsert_external_laws(tx, [n.model_dump(mode='json') for n in payload.external_laws])

        # 2. UPSERT EDGES
        if payload.reference_edges:
            await self._upsert_reference_edges(tx, [e.model_dump(mode='json') for e in payload.reference_edges])

        if payload.part_of_edges:
            await self._upsert_part_of_edges(tx, [e.model_dump(mode='json') for e in payload.part_of_edges])

        if payload.mentions_edges:
            await self._upsert_mentions_edges(tx, [e.model_dump(mode='json') for e in payload.mentions_edges])

        if payload.belongs_to_edges:
            await self._upsert_belongs_to_edges(tx, [e.model_dump(mode='json') for e in payload.belongs_to_edges])

        if payload.refers_to_external_edges:
            await self._upsert_refers_to_external_edges(tx, [e.model_dump(mode='json') for e in payload.refers_to_external_edges])

    # ==========================================
    # PRIVATE CYPHER QUERIES (Using UNWIND for Batching)
    # ==========================================

    @staticmethod
    async def _upsert_law_units(tx: AsyncTransaction, data: List[Dict[str, Any]], corpus_version: str) -> None:
        """Upserts LawUnit nodes into the graph, stamping corpus_version.
        """
        query = """
        UNWIND $batch AS row
        MERGE (n:LawUnit {id: row.id})
        SET n.unit_type = row.unit_type,
            n.corpus_version = $corpus_version
        """
        result = await tx.run(query, batch=data, corpus_version=corpus_version)
        await result.consume()

    @staticmethod
    async def _upsert_concepts(tx: AsyncTransaction, data: List[Dict[str, Any]]) -> None:
        """Upserts Concept nodes, merging new surface forms into the existing set."""
        query = """
        UNWIND $batch AS row
        MERGE (n:Concept {name: row.name})
        WITH n, row
        UNWIND (coalesce(n.surface_forms, []) + row.surface_forms) AS form
        WITH n, collect(DISTINCT form) AS unique_forms
        SET n.surface_forms = unique_forms
        """
        result = await tx.run(query, batch=data)
        await result.consume()

    @staticmethod
    async def _upsert_categories(tx: AsyncTransaction, data: List[Dict[str, Any]]) -> None:
        """Upserts static Category ontology nodes."""
        query = """
        UNWIND $batch AS row
        MERGE (n:Category {name: row.name})
        """
        result = await tx.run(query, batch=data)
        await result.consume()

    @staticmethod
    async def _upsert_external_laws(tx: AsyncTransaction, data: List[Dict[str, Any]]) -> None:
        """Upserts ExternalLaw nodes representing legislation outside the code."""
        query = """
        UNWIND $batch AS row
        MERGE (n:ExternalLawNode {id: row.id})
        SET n.name = row.name,
            n.law_type = row.law_type
        """
        result = await tx.run(query, batch=data)
        await result.consume()

    @staticmethod
    async def _upsert_reference_edges(tx: AsyncTransaction, data: List[Dict[str, Any]]) -> None:
        """Creates deterministic cross-reference edges between LawUnits."""
        query = """
        UNWIND $batch AS row
        MATCH (source:LawUnit {id: row.source_id})
        MATCH (target:LawUnit {id: row.target_id})
        MERGE (source)-[:REFERENCES]->(target)
        """
        result = await tx.run(query, batch=data)
        await result.consume()

    @staticmethod
    async def _upsert_part_of_edges(tx: AsyncTransaction, data: List[Dict[str, Any]]) -> None:
        """Creates structural hierarchy edges (e.g., Paragraph part of Article)."""
        query = """
        UNWIND $batch AS row
        MATCH (child:LawUnit {id: row.child_id})
        MATCH (parent:LawUnit {id: row.parent_id})
        MERGE (child)-[:PART_OF]->(parent)
        """
        result = await tx.run(query, batch=data)
        await result.consume()

    @staticmethod
    async def _upsert_mentions_edges(tx: AsyncTransaction, data: List[Dict[str, Any]]) -> None:
        """
        Creates semantic edges between LawUnits and Concepts.
        Maintains an array of extracted_texts to trace exact matches.
        """
        query = """
        UNWIND $batch AS row
        MATCH (source:LawUnit {id: row.source_unit_id})
        MATCH (target:Concept {name: row.target_concept_name})
        MERGE (source)-[rel:MENTIONS]->(target)
        ON CREATE SET rel.extracted_texts = [row.extracted_text]
        ON MATCH SET rel.extracted_texts = CASE 
            WHEN NOT row.extracted_text IN rel.extracted_texts 
            THEN rel.extracted_texts + row.extracted_text 
            ELSE rel.extracted_texts 
        END
        """
        result = await tx.run(query, batch=data)
        await result.consume()

    @staticmethod
    async def _upsert_belongs_to_edges(tx: AsyncTransaction, data: List[Dict[str, Any]]) -> None:
        """Creates classification edges between Concepts and Categories."""
        query = """
        UNWIND $batch AS row
        MATCH (source:Concept {name: row.source_concept_name})
        MATCH (target:Category {name: row.target_category_name})
        MERGE (source)-[:BELONGS_TO]->(target)
        """
        result = await tx.run(query, batch=data)
        await result.consume()

    @staticmethod
    async def _upsert_refers_to_external_edges(tx: AsyncTransaction, data: List[Dict[str, Any]]) -> None:
        """Creates boundary edges pointing to ExternalLaw nodes."""
        query = """
        UNWIND $batch AS row
        MATCH (source:LawUnit {id: row.source_unit_id})
        MATCH (target:ExternalLawNode {id: row.target_external_id})
        MERGE (source)-[:REFERS_TO_EXTERNAL]->(target)
        """
        result = await tx.run(query, batch=data)
        await result.consume()