"""Score every scoped file, then return the best passages within retained files."""
from collections import defaultdict
from heapq import merge
from itertools import islice
from pathlib import Path

import numpy as np

from investigation_rag.retrieval.contextual import ContextualSearcher


class AllFilesSearcher(ContextualSearcher):
    def __init__(self, vector, final_answer_chunks, document_limit=20, *, use_qwen=False):
        super().__init__(vector, final_answer_chunks)
        if document_limit < 1:
            raise ValueError("Document limit must be positive.")
        self.instruction = vector.query_instruction
        self.document_limit = document_limit
        self.source = "all-files-qwen" if use_qwen else "all-files"
        self.timing_label = "All files by Qwen3 preview" if use_qwen else "All files by best passage"
        self.use_qwen = use_qwen
        self.scorer = None
        self.last_process_feedback = []

    def _previews(self, groups, rows, folder_paths, source_types):
        ids = [rows[i]["id"] for group in groups for i in group[:2]]
        by_id = {}
        for start in range(0, len(ids), 500):
            batch = self.db.get_chunks_by_ids_in_folders(ids[start:start+500], folder_paths, source_types)
            by_id.update((hit["id"], hit) for hit in batch)
        if len(by_id) != len(ids):
            raise RuntimeError("Index changed during file ranking. Please retry.")
        for group in groups:
            hits = [by_id[rows[i]["id"]] for i in group[:2]]
            name = Path(hits[0]["path"]).stem.replace("_", " ")
            yield "\n".join([name, *(hit["chunk_text"][:320] for hit in hits)])

    def _rank(self, query, rows, similarity, lexical, budget, folder_paths, source_types):
        if budget < 1:
            raise ValueError("Passage limit must be positive.")
        lengths = np.array([r["chars"] for r in rows])
        scores = similarity + 0.06 * lexical / (lexical + 10) + 0.06 * np.minimum(lengths / 2500, 1)
        # Stable insertion order ranks files by their strongest passage and breaks Qwen ties.
        by_file = defaultdict(list)
        for i in np.argsort(-scores, kind="stable"):
            by_file[rows[i]["file_id"]].append(int(i))
        groups = list(by_file.values())
        if self.use_qwen:
            if self.scorer is None:
                from investigation_rag.retrieval.qwen import QwenScorer
                self.scorer = QwenScorer()
            previews = list(self._previews(groups, rows, folder_paths, source_types))
            values = self.scorer.score(query, previews)
            ranked = sorted(zip(values, groups, strict=True), key=lambda pair: -pair[0])
            groups = [group for _, group in ranked]
        kept = groups[:self.document_limit]
        self.last_process_feedback = [f"{self.timing_label}: kept {len(kept)} of {len(groups)} files."]
        order = merge(*kept, key=lambda i: -scores[i])
        return scores, [(i, "primary") for i in islice(order, budget)]
