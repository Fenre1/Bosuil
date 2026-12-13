"""Find passages both directly and by searching their parent document sections."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from itertools import zip_longest
from time import perf_counter
from typing import TypeVar

import numpy as np

from investigation_rag.retrieval.fusion import RRF_K
from investigation_rag.retrieval.keyword_search import to_fts_query
from investigation_rag.retrieval.pipeline import RetrievalPipeline, tag_results
from investigation_rag.retrieval.ranking import SearchResult, row_to_result
from investigation_rag.retrieval.vector_search import format_embedding_query
from investigation_rag.utils.timing import TimingStep


Key = TypeVar("Key", int, str)


def _fusion_scores(*rankings: list[Key]) -> dict[Key, float]:
    scores: dict[Key, float] = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (RRF_K + rank)
    return scores


def _combine(*rankings: list[Key]) -> list[Key]:
    scores = _fusion_scores(*rankings)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def _nearest(query: np.ndarray, vectors: dict[Key, np.ndarray]) -> list[Key]:
    keys = [k for k, v in vectors.items() if v.shape == query.shape]
    if not keys:
        return []
    matrix = np.stack([vectors[k] for k in keys])
    scores = (matrix @ query) / np.maximum(np.linalg.norm(matrix, axis=1), 1e-12)
    return [keys[i] for i in np.argsort(-scores, kind="stable")]


class DocumentSearcher:
    def __init__(self, direct: RetrievalPipeline, *, adaptive: bool = False):
        self.direct = direct
        self.db = direct.db
        self.vector = direct.vector
        self.adaptive = adaptive
        self.final_answer_chunks = direct.final_answer_chunks
        self.last_timing_steps: list[TimingStep] = []
        self.last_process_feedback: list[str] = []

    def search(self, investigation_id: int, query: str, limit: int | None = None,
               folder_paths: list[str] | None = None, source_types: list[str] | None = None) -> list[SearchResult]:
        started = perf_counter()
        limit = limit or self.final_answer_chunks
        hits = self.direct.search(investigation_id, query, max(limit, self.direct.profile.fusion_candidates),
                                  folder_paths, source_types)
        self.last_timing_steps = self.direct.last_timing_steps[:-1]
        section_start = perf_counter()
        sections = self._find_passages(investigation_id, query, folder_paths, source_types)
        direct = {hit.chunk_id: hit for hit in hits}
        scores = _fusion_scores(list(direct), sections)
        combined = sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
        extra = self.db.get_chunks_by_ids_in_folders(
            [cid for cid in combined if cid not in direct], folder_paths, source_types=source_types,
        )
        candidates = {**direct, **{row["id"]: row_to_result(row, score=0) for row in extra}}
        selected = []
        for rank, cid in enumerate(combined, 1):
            if cid not in candidates:
                continue
            result = candidates[cid]
            source = result.retrieval_source
            if cid in sections:
                source = f"{source}+document" if source else "document"
            selected.append(replace(result, score=scores[cid], fused_rank=rank, retrieval_source=source,
                                    retrieval_queries=(query,)))
        self.last_process_feedback = [
            f"Document search: {len(sections)} section passage candidates, "
            f"{len(extra)} additional passages selected."
        ]
        self.last_timing_steps.extend([
            TimingStep("Document retrieval and fusion", perf_counter() - section_start),
            TimingStep("Retrieval total", perf_counter() - started),
        ])
        return selected

    def _find_passages(self, investigation_id: int, query: str,
                       folder_paths: list[str] | None, source_types: list[str] | None) -> list[str]:
        model = self.vector.embeddings.model if self.vector else ""
        fts_query = to_fts_query(query)
        keyword, semantic = self.db.section_candidates(investigation_id, fts_query, model, folder_paths, source_types)
        rows = {r["id"]: r for r in [*keyword, *semantic]}
        if not rows:
            return []
        query_vector = None
        nearest = []
        if self.vector:
            # The direct search has already cached this exact query embedding.
            text = format_embedding_query(query, self.vector.query_instruction)
            query_vector = np.asarray(self.vector.embeddings.embed_texts([text])[0], dtype=np.float32)
            nearest = _nearest(query_vector, {r["id"]: np.frombuffer(r["vector"], np.float32) for r in semantic})
        order = _combine([r["id"] for r in keyword], nearest[:64])[:24]
        groups = [json.loads(rows[sid]["chunk_ids"]) for sid in order]
        ids = [cid for group in groups for cid in group]
        keywords = self.db.keyword_order_in_sections(fts_query, ids)
        closest = []
        if self.vector and query_vector is not None:
            vectors = self.vector.store.get_vectors_for_chunks(ids, investigation_id=investigation_id, embedding_model=model)
            closest = _nearest(query_vector, {k: np.asarray(v, dtype=np.float32) for k, v in vectors.items()})
        # Rank within each section. Take its best passage before taking a second
        # from any section, even when a long transcript dominates the global hits.
        ordered = []
        for group in groups:
            members = set(group)
            matches = _combine([c for c in keywords if c in members], [c for c in closest if c in members])
            ordered.append(matches + [c for c in group if c not in matches])
        return [cid for layer in zip_longest(*ordered) for cid in layer if cid is not None]

    def follow_up(self, investigation_id: int, mode: str, query: str, limit: int,
                  folder_paths: list[str] | None, source_types: list[str] | None) -> list[SearchResult]:
        searcher = self.vector if mode == "semantic" and self.vector else self.direct.keyword
        hits = searcher.search(investigation_id, query, limit=limit, folder_paths=folder_paths, source_types=source_types)
        return tag_results(hits, query, f"follow-up {mode}")
