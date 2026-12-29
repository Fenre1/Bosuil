"""Exact hybrid ranking with local passage context."""
from __future__ import annotations

from time import perf_counter

import numpy as np

from investigation_rag.retrieval.keyword_search import to_fts_query
from investigation_rag.retrieval.ranking import SearchResult, row_to_result
from investigation_rag.retrieval.vector_search import VectorSearcher, format_embedding_query
from investigation_rag.utils.timing import TimingStep

INSTRUCTION = ("Given a question about an investigation, retrieve specific factual "
               "evidence from the available material that answers the question.")


def contextual_scores(similarity, bm25, lengths, files, positions):
    """Inputs are in file and chunk order, restricted to the selected scope."""
    peak = bm25.max(initial=0)
    lexical = bm25 / peak if peak > 0 else np.zeros_like(bm25)
    direct = similarity + 0.06 * lexical + 0.06 * np.minimum(lengths / 2500, 1)
    # A missing neighbor contributes zero relative to an average passage.
    centered = direct - direct.mean()
    scores = direct.copy()
    for gap in (1, 2):
        adjacent = ((files[gap:] == files[:-gap]) &
                    (positions[gap:] - positions[:-gap] == gap))
        scores[gap:] += 0.075 * adjacent * centered[:-gap]
        scores[:-gap] += 0.075 * adjacent * centered[gap:]
    return scores


def select(scores, files, positions, limit):
    """Rank the whole scope together, preserving a continuation in slot five."""
    if limit < 1:
        raise ValueError("limit must be positive")
    order = np.argsort(-scores, kind="stable")[:limit].tolist()
    promoted = None
    if len(order) >= 5:
        best = order[0]
        following = best + 1
        if (
            following < len(files)
            and files[following] == files[best]
            and positions[following] == positions[best] + 1
            and following not in order[:5]
        ):
            if following in order:
                order.remove(following)
            order.insert(4, following)
            promoted = following
    return [(i, "neighbor" if i == promoted else "primary") for i in order[:limit]]


class ContextualSearcher:
    instruction = INSTRUCTION
    source = "contextual"
    timing_label = "Contextual hybrid retrieval"

    def __init__(self, vector: VectorSearcher, final_answer_chunks: int):
        self.vector = vector
        self.db = vector.db
        self.final_answer_chunks = final_answer_chunks
        self.last_timing_steps: list[TimingStep] = []

    def _similarities(self, investigation_id: int, query: str, ids: list[str]) -> np.ndarray:
        embeddings = self.vector.embeddings
        text = format_embedding_query(query, self.instruction)
        vector = np.asarray(embeddings.embed_texts([text])[0], dtype=np.float32)
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError("Invalid query embedding.")
        by_id = {}
        for batch in self.vector.store.iter_active_vectors(investigation_id, embeddings.model):
            column = batch.column("vector")
            matrix = column.flatten().to_numpy().reshape(len(batch), -1)
            if matrix.shape[1] != vector.size:
                raise ValueError("Embedding dimensions changed. Reindex the investigation.")
            by_id.update(zip(batch.column("chunk_id").to_pylist(), matrix @ vector))
        try:
            return np.array([by_id[cid] for cid in ids], dtype=np.float32)
        except KeyError as exc:
            raise ValueError("Missing active passage embeddings. Reindex the investigation.") from exc

    def search(
        self,
        investigation_id: int,
        query: str,
        limit: int | None = None,
        folder_paths: list[str] | None = None,
        source_types: list[str] | None = None,
    ) -> list[SearchResult]:
        started = perf_counter()
        self.last_timing_steps = []
        if folder_paths == [] or source_types == [] or not query.strip():
            return []
        rows = self.db.contextual_passages(investigation_id, folder_paths, source_types)
        if not rows:
            return []
        if any(row["embedding_model"] != self.vector.embeddings.model for row in rows):
            raise ValueError("Contextual hybrid requires all selected passages indexed with the configured model.")
        ids = [row["id"] for row in rows]
        similarity = self._similarities(investigation_id, query, ids)
        lexical = np.zeros(len(rows), dtype=np.float32)
        fts = to_fts_query(query)
        if fts:
            by_rowid = {row["fts_rowid"]: i for i, row in enumerate(rows)}
            with self.db.connection() as conn:
                for rid, rank in conn.execute(
                    "SELECT rowid, rank FROM chunks_fts WHERE chunks_fts MATCH ?", (fts,)
                ):
                    if rid in by_rowid:
                        lexical[by_rowid[rid]] = -rank

        budget = self.final_answer_chunks if limit is None else limit
        scores, selected = self._rank(query, rows, similarity, lexical, budget, folder_paths, source_types)
        return self._results(ids, scores, selected, query, folder_paths, source_types, started)

    def _rank(self, query, rows, similarity, lexical, budget, folder_paths, source_types):
        files = np.array([row["file_id"] for row in rows])
        positions = np.array([row["chunk_index"] for row in rows])
        lengths = np.array([row["chars"] for row in rows])
        scores = contextual_scores(similarity, lexical, lengths, files, positions)
        return scores, select(scores, files, positions, budget)

    def _results(self, ids, scores, selected, query, folder_paths, source_types, started):
        hits = self.db.get_chunks_by_ids_in_folders([ids[i] for i, _ in selected], folder_paths, source_types)
        if len(hits) != len(selected):
            raise RuntimeError("Index changed during retrieval. Please retry.")
        results = []
        for rank, (row, (i, role)) in enumerate(zip(hits, selected), 1):
            hit = row_to_result(row, float(scores[i]))
            hit.retrieval_source = self.source
            hit.retrieval_queries = (query,)
            hit.context_role = role
            hit.fused_rank = rank
            results.append(hit)
        self.last_timing_steps = [TimingStep(self.timing_label, perf_counter() - started)]
        return results
