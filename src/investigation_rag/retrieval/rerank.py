"""Rerank scoped contextual results without modifying the original candidates."""
from dataclasses import replace
from time import perf_counter

from investigation_rag.retrieval.qwen import QwenScorer
from investigation_rag.utils.timing import TimingStep


class QwenSearcher:
    def __init__(self, direct, scorer=None):
        self.direct = direct
        self.scorer = scorer
        self.final_answer_chunks = direct.final_answer_chunks
        self.last_timing_steps = []

    def search(self, investigation_id, query, limit=None, folder_paths=None, source_types=None):
        start = perf_counter()
        self.last_timing_steps = []
        budget = self.final_answer_chunks if limit is None else limit
        if budget < 1:
            raise ValueError("limit must be positive")
        pool = self.direct.search(investigation_id, query, max(80, budget), folder_paths, source_types)
        if not pool:
            return []
        rerank_start = perf_counter()
        if self.scorer is None:
            self.scorer = QwenScorer()
        scores = self.scorer.score(query, [hit.chunk_text for hit in pool])
        pairs = sorted(zip(pool, scores, strict=True), key=lambda pair: -pair[1])
        self.last_timing_steps = [
            TimingStep("Contextual candidates", rerank_start - start),
            TimingStep("Qwen3 reranking", perf_counter() - rerank_start),
            TimingStep("Retrieval total", perf_counter() - start),
        ]
        return [
            replace(hit, score=score, fused_rank=i, retrieval_source="contextual+qwen")
            for i, (hit, score) in enumerate(pairs[:budget], 1)
        ]
