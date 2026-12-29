from unittest.mock import Mock

from investigation_rag.retrieval.ranking import SearchResult
from investigation_rag.retrieval.rerank import QwenSearcher


def test_qwen_scope_cutoff_and_ties():
    direct = Mock(final_answer_chunks=2)
    pool = [SearchResult(str(i), 1, i, "path", str(i), "pdf", 1, 1, 0) for i in range(3)]
    direct.search.return_value = pool
    scorer = Mock()
    scorer.score.return_value = [-1, 2, 2]
    hits = QwenSearcher(direct, scorer).search(1, "question", folder_paths=["a"], source_types=["pdf"])
    direct.search.assert_called_once_with(1, "question", 80, ["a"], ["pdf"])
    scorer.score.assert_called_once_with("question", ["0", "1", "2"])
    assert [(h.chunk_id,h.fused_rank,h.score) for h in hits] == [("1",1,2),("2",2,2)]
    assert pool[1].score == 0


def test_empty_scope_skips_model():
    direct = Mock(final_answer_chunks=2)
    direct.search.return_value = []
    engine = QwenSearcher(direct)
    assert engine.search(1, "question", folder_paths=[]) == []
    assert engine.scorer is None
