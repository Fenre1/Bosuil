from unittest.mock import Mock, patch

import numpy as np
import pytest

from investigation_rag.cli import build_searcher
from investigation_rag.config import AppConfig
from investigation_rag.retrieval.all_files import AllFilesSearcher
from investigation_rag.retrieval.profiles import profile_from_config


@pytest.mark.parametrize("mode", ["all-files", "all-files-qwen"])
def test_mode_registration(monkeypatch, mode):
    monkeypatch.setenv("RAG_DOCUMENT_LIMIT", "3")
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "test")
    config = AppConfig.from_env()
    assert profile_from_config(config, mode).name == mode
    with patch("investigation_rag.cli.LanceDBStore"):
        engine = build_searcher(config, Mock(), mode)
    assert engine.use_qwen == mode.endswith("-qwen")
    assert engine.document_limit == 3
    assert engine.search(1, "test", folder_paths=[]) == []
    assert engine.scorer is None


def test_file_ranking_and_scope():
    vector = Mock(query_instruction="custom")
    rows = [dict(id=str(i), file_id=f, chars=500) for i,f in enumerate([1,1,1,2,3])]
    args = ("question", rows, np.array([4.,5.,1.,3.,2.]), np.zeros(5), 4, ["root"], ["pdf"])
    direct = AllFilesSearcher(vector, 4, 2)
    assert [i for i,_ in direct._rank(*args)[1]] == [1,0,3,2]
    vector.db.get_chunks_by_ids_in_folders.assert_not_called()
    vector.db.get_chunks_by_ids_in_folders.return_value = [
        dict(id=r["id"], path=f'file_{r["file_id"]}.pdf', chunk_text=r["id"]*400)
        for r in rows if r["id"] != "2"
    ]
    engine = AllFilesSearcher(vector, 4, 2, use_qwen=True)
    engine.scorer = Mock()
    engine.scorer.score.return_value = [0,1,1]
    assert [i for i,_ in engine._rank(*args)[1]] == [3,4]
    vector.db.get_chunks_by_ids_in_folders.assert_called_once_with(["1","0","3","4"], ["root"], ["pdf"])
    engine.scorer.score.assert_called_once_with("question", [
        "file 1\n" + "1"*320 + "\n" + "0"*320, "file 2\n" + "3"*320, "file 3\n" + "4"*320
    ])
