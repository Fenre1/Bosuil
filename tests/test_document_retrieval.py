import json
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest

from investigation_rag.chunking.base import Chunk
from investigation_rag.cli import build_rag_searcher, build_parser, build_searcher
from investigation_rag.config import AppConfig
from investigation_rag.db.lancedb_store import LanceDBStore
from investigation_rag.db.sqlite_db import SQLiteDB
from investigation_rag.embeddings.ollama_client import OllamaClient, OllamaGeneration
from investigation_rag.evaluation import (
    EvaluationOutcome, EvaluationReportParameters, export_evaluation_report,
    load_evaluation_workbook, measure_retrieval,
)
from investigation_rag.ingest.document_metadata import DocumentDescriber, supplier_from_path
from investigation_rag.ingest.pipeline import ScanPipeline
from investigation_rag.ingest.searchable_text import stable_embedding_text
from investigation_rag.rag.prompt_builder import build_strict_prompt
from investigation_rag.rag.runner import RagRunner
from investigation_rag.rag.strict_answering import StrictAnswerer
from investigation_rag.retrieval.ranking import SearchResult, row_to_result


@pytest.fixture
def case(tmp_path, monkeypatch):
    cfg = replace(AppConfig.from_env().for_workspace(tmp_path / "workspace"),
                  ollama_base_url="http://127.0.0.1:11434", ollama_llm_model="test",
                  metadata_llm_model="", metadata_num_ctx=16384, ollama_embed_model="",
                  ollama_embed_query_instruction="", rag_final_answer_chunks=8)
    db = SQLiteDB(cfg.sqlite_path)
    db.initialize()
    folder = tmp_path / "requested information" / "KLM"
    folder.mkdir(parents=True)
    (folder / "interview.txt").write_text("Wij hebben het terrein afgezet.", encoding="utf-8")
    iid = db.create_investigation("Test case", [folder.parent])
    prompts = []

    def generate(self, model, prompt, **kwargs):
        assert kwargs["json_output"] and model == "test"
        prompts.append(prompt)
        return OllamaGeneration(json.dumps({
            "document_type": "Interview", "author": "Onderzoeksteam",
            "interviewee": "Bevelvoerder", "organisation": "Brandweer", "subject": "Uitvoering",
            "summary": "Afzetting van het terrein", "topics": ["Coördinatie"],
            "terminology": ["BR-041"], "questions": ["Wie zorgde voor de perimeter?"],
            "contexts": {"1": "De brandweer beschrijft de afzetting."},
        }))

    monkeypatch.setattr(OllamaClient, "generate_detailed", generate)
    return SimpleNamespace(cfg=cfg, db=db, folder=folder, iid=iid, prompts=prompts)


def scan(case, mode="fast", store=None):
    log = []
    summary = ScanPipeline(case.cfg, case.db, store, log.append).scan_investigation(case.iid, mode)
    assert not summary.failed and not summary.embedding_errors, log
    return summary


def test_metadata_is_cached_and_survives_moves_without_stale_provenance(case):
    scan(case)
    row = case.db.active_chunks_for_investigation(case.iid)[0]
    result = row_to_result(row, score=1)
    assert result.chunk_text == "Wij hebben het terrein afgezet."
    assert "Brandweer" in stable_embedding_text(result.chunk_text, result.metadata)
    prompt = build_strict_prompt("Wat deed KLM?", [result])
    assert "Supplied by (folder): KLM" in prompt
    assert "Represented organisation: Brandweer" in prompt
    assert "Author: Onderzoeksteam" in prompt
    assert scan(case).unchanged == 1
    scan(case, "rebuild")
    new = case.folder.with_name("ILT")
    case.folder.rename(new)
    scan(case)
    assert len(case.prompts) == 1
    searcher = build_rag_searcher(case.cfg, case.db, "documents")
    assert searcher.search(case.iid, "KLM") == []
    assert supplier_from_path(searcher.search(case.iid, "ILT")[0].path) == "ILT"
    assert supplier_from_path("C:/unrelated/random/file.pdf") == ""
    assert supplier_from_path("C:/01 Opgevraagde informatie/Team B/A/a.pdf") == "Team B"
    with case.db.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sections_fts").fetchone()[0] == 1


def test_document_only_hits_recover_source_passages_and_apply_scopes(case):
    scan(case)
    question = "perimeter"
    assert not build_rag_searcher(case.cfg, case.db).search(case.iid, question)
    searcher = build_rag_searcher(case.cfg, case.db, "documents")
    results = searcher.search(case.iid, question, folder_paths=[str(case.folder)], source_types=["txt"])
    assert [r.chunk_text for r in results] == ["Wij hebben het terrein afgezet."]
    assert results[0].retrieval_source == "document"
    assert results[0].score > 0
    assert build_searcher(case.cfg, case.db, "documents").search(case.iid, question) == results
    assert not searcher.search(case.iid, question, folder_paths=[])
    assert not searcher.search(case.iid, question, source_types=["pdf"])
    assert not searcher.search(case.iid, question, folder_paths=[str(case.folder / "empty")])
    assert not searcher.search(case.iid + 1, question)
    (case.folder / "interview.txt").unlink()
    scan(case)
    assert not searcher.search(case.iid, question)
    pending = case.db.list_disappeared_files(case.iid)
    case.db.resolve_disappeared(pending[0]["id"], "update_path", str(case.folder.parent / "ILT" / "new.txt"))
    assert not searcher.search(case.iid, "KLM")
    assert supplier_from_path(searcher.search(case.iid, "ILT")[0].path) == "ILT"


def test_section_embeddings_use_cached_question_and_restore_on_model_change(case, monkeypatch):
    embedded = []

    def embed(self, model, texts):
        embedded.extend(texts)
        return [[1., 0.] if "perimeter" in t or "different" in t else [0., 1.] for t in texts]

    monkeypatch.setattr(OllamaClient, "embed", embed)
    store = LanceDBStore(case.cfg.lancedb_dir)
    case.cfg = replace(case.cfg, ollama_embed_model="synthetic")
    scan(case, store=store)
    assert len(embedded) == 2
    for model in ["synthetic", "other"]:
        case.cfg = replace(case.cfg, ollama_embed_model=model)
        scan(case, store=store)
        searcher = build_rag_searcher(case.cfg, case.db, "document-ledger")
        results = searcher.search(case.iid, "different")
        assert len(results) == 1
        assert results[0].retrieval_source == "vector+document"
        assert not searcher.search(case.iid, "different", folder_paths=[str(case.folder / "absent")])
        assert not searcher.search(case.iid, "different", source_types=["pdf"])
    assert len(case.prompts) == 1
    assert embedded.count("different") == 2


def test_long_document_groups_passages_and_never_blends_attachment_context(case):
    chunks = [Chunk(n, f"Part {n} " + "x" * 2800, "txt", metadata={"source_document_id": "root"})
              for n in range(13)]
    chunks.append(Chunk(13, "Attachment", "txt", metadata={"source_document_id": "0"}))
    describer = DocumentDescriber(case.cfg, case.db)
    assert describer.describe(chunks, lambda: False, print)
    assert 2 < len(case.prompts) < len(chunks)
    assert "Part 12" in case.prompts[-2] and "Part 12" not in case.prompts[-1]
    assert "Bevelvoerder" in case.prompts[1] and "Bevelvoerder" not in case.prompts[-1]
    assert chunks[-1].metadata["document_section"]["start"] == 13
    assert chunks[0].metadata["document_section"] != chunks[12].metadata["document_section"]
    for chunk in chunks:
        value = stable_embedding_text(chunk.text, chunk.metadata)
        assert len(value) <= case.cfg.chunk_max_chars
        assert len(value.encode()) <= case.cfg.chunk_max_tokens * 3


def test_metadata_failure_keeps_original_and_retries_on_rescan(case, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(OllamaClient, "generate_detailed", lambda *a, **k: OllamaGeneration("invalid json"))
        assert scan(case).metadata_pending == 1
        assert len(case.db.active_chunks_for_investigation(case.iid)) == 1
    scan(case)
    assert len(case.prompts) == 1
    assert build_rag_searcher(case.cfg, case.db, "documents").search(case.iid, "perimeter")


def test_document_ledger_carries_provenance_and_actor_into_a_cited_answer(case, monkeypatch):
    scan(case)
    calls = []

    def generate(client, model, prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps({"new_evidence": [{
                "source_chunk_id": case.db.active_chunks_for_investigation(case.iid)[0]["id"],
                "claim": "Het terrein werd afgezet.", "actor": "Brandweer", "reported_by": "Bevelvoerder",
                "quoted_support": "Wij hebben het terrein afgezet.",
            }]})
        return "De brandweer [E1]."

    monkeypatch.setattr(OllamaClient, "generate", generate)
    with RagRunner(case.cfg, case.iid, "document-ledger", "strict", "test") as runner:
        response = runner.answer("perimeter")
    assert len(calls) == 2
    assert "Supplied by (folder): KLM" in calls[0]
    assert "Represented organisation: Brandweer" in calls[0]
    assert "actor=Brandweer" in calls[1] and "reported by=Bevelvoerder" in calls[1]
    assert response.evidence_ledger[0]["source_path"] == str(case.folder / "interview.txt")
    assert response.results[0].retrieval_source == "document"
    assert response.answer == "De brandweer [E1]."


def test_metadata_model_change_replaces_old_section_and_changed_content_is_reindexed(case, monkeypatch):
    scan(case)
    case.cfg = replace(case.cfg, metadata_llm_model="different")
    calls = []

    def generate(self, model, prompt, **kwargs):
        calls.append(model)
        return OllamaGeneration(json.dumps({"summary": "Newsection" if "afgezet" in prompt else "Replacement"}))

    monkeypatch.setattr(OllamaClient, "generate_detailed", generate)
    scan(case)
    searcher = build_rag_searcher(case.cfg, case.db, "documents")
    assert searcher.search(case.iid, "Newsection")
    assert not searcher.search(case.iid, "perimeter")
    (case.folder / "interview.txt").write_text("New source content", encoding="utf-8")
    scan(case)
    assert calls == ["different", "different"]
    assert not searcher.search(case.iid, "Newsection")
    assert searcher.search(case.iid, "Replacement")[0].chunk_text == "New source content"


def test_file_metadata_links_and_preview(case, graph_app):
    from PyQt5.QtCore import QUrl
    from investigation_rag.gui.files_panel import FilesPanel

    scan(case)
    panel = FilesPanel(case.db)
    try:
        panel.preview.set_mode("readable")
        files = case.db.file_browser_files_for_investigation(case.iid)
        item = panel.add_file_item(panel.tree, files[0])
        panel.tree.setCurrentItem(item)
        assert "KLM" in panel.preview.toPlainText()
        assert "perimeter" in panel.preview.toPlainText()
        panel.open_metadata_chunk(QUrl("chunk:0"))
        assert panel.selected_item_data()["kind"] == "chunk"
        assert "terrein afgezet" in panel.preview.toPlainText()
        panel.preview.metadata_button.click()
        assert "Brandweer" in panel.preview.toPlainText()
    finally:
        panel.close()


def test_adaptive_ledger_follows_two_leads_without_exceeding_generation_budget():
    def hit(n):
        return SearchResult(str(n), 1, 1, "x.txt", str(n), "txt", 0, None, 1.0)

    prompts, calls = [], []

    def follow_up(iid, mode, query, limit, folders, types):
        calls.append((iid, mode, query, folders, types))
        return [hit(0), hit(100 + len(calls)), hit(100 + len(calls))]

    def answer(prompt):
        prompts.append(prompt)
        if "next_search" in prompt:
            mode = "keyword" if not calls else "semantic"
            return json.dumps({"new_evidence": [], "next_search": {"mode": mode, "query": f"lead {mode}"}})
        if len(prompts) == 1:
            return json.dumps({"new_evidence": [
                {"source_chunk_id": "0", "claim": "Evacuation", "actor": "Company", "reported_by": "Witness"}]})
        return '{"new_evidence": []}' if len(prompts) <= 10 else "Company [E1]"

    searcher = SimpleNamespace(adaptive=True, follow_up=follow_up,
                               search=lambda *a, **kw: [hit(n) for n in range(50)])
    response = StrictAnswerer(searcher, SimpleNamespace(answer=answer)).answer_with_evidence_ledger(
        1, "Who?", folder_paths=["C:/scope"], source_types=["txt"],
    )
    assert len(prompts) == 11
    assert "actor=Company" in prompts[-1] and "reported by=Witness" in prompts[-1]
    assert calls == [(1, mode, f"lead {mode}", ["C:/scope"], ["txt"]) for mode in ("keyword", "semantic")]
    assert len({r.chunk_id for r in response.results}) == 50
    assert response.results[15].chunk_id == "101" and response.results[35].chunk_id == "102"


def test_export_measures_retrieval_independently_of_score(case, tmp_path):
    from openpyxl import Workbook, load_workbook
    scan(case)
    source = tmp_path / "synthetic.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Question", "Answer", "Points", "Expected documents", "Expected passages"])
    sheet.append(["Who?", "Fire brigade", 1, "KLM/interview.txt\nmissing.pdf", "Terrein   afgezet"])
    workbook.save(source)
    evaluation = load_evaluation_workbook(source)
    row = evaluation.rows[0]
    hits = build_rag_searcher(case.cfg, case.db, "documents").search(case.iid, "perimeter")
    metrics = measure_retrieval(row, hits, 1.234)
    assert metrics.document_ranks == (1, None)
    assert metrics.passage_ranks == (1,)
    outcome = EvaluationOutcome(row, "Different answer", Decimal("0"), retrieval=metrics)
    path = export_evaluation_report(evaluation, {2: outcome}, tmp_path / "report.xlsx",
                                    EvaluationReportParameters("test", "strict", "documents"))
    report = load_workbook(path)
    try:
        assert list(report.active.values)[1][-5:] == (1.234, 0.5, 1, "1, miss", "1")
    finally:
        report.close()


@pytest.mark.parametrize("profile", ["documents", "document-ledger", "adaptive", "hyde", "ledger", "contextual"])
def test_profile_choices(profile):
    args = build_parser().parse_args(["ask", "--name", "Demo", "--retrieval-profile", profile, "Who?"])
    assert args.retrieval_profile == profile


def test_contextual_search_and_rag_share_scoped_ranking(case, monkeypatch):
    with pytest.raises(ValueError, match="OLLAMA_EMBED_MODEL"):
        build_searcher(case.cfg, case.db, "contextual")
    monkeypatch.setattr(OllamaClient, "embed", lambda self, model, texts: [[1., 0.] for _ in texts])
    case.cfg = replace(case.cfg, ollama_embed_model="synthetic", rag_final_answer_chunks=1)
    other = case.folder.parent / "Other"
    other.mkdir()
    (case.folder / "second.txt").write_text("Ook op het terrein.", encoding="utf-8")
    (other / "notes.txt").write_text("Independent account.", encoding="utf-8")
    scan(case, store=LanceDBStore(case.cfg.lancedb_dir))
    searcher = build_searcher(case.cfg, case.db, "contextual")
    hits = searcher.search(case.iid, "terrein", limit=10)
    assert [hit.fused_rank for hit in hits] == [1, 2, 3]
    assert hits[0].retrieval_source == "contextual"
    # Both top matches may come from the same directory.
    assert all("terrein" in hit.chunk_text for hit in hits[:2])
    assert not searcher.search(case.iid, "terrein", source_types=["pdf"])
    scoped = searcher.search(case.iid, "terrein", folder_paths=[str(other)])
    assert [hit.chunk_id for hit in scoped] == [hits[2].chunk_id]
    rag = build_rag_searcher(case.cfg, case.db, "contextual")
    assert [hit.chunk_id for hit in rag.search(case.iid, "terrein")] == [hits[0].chunk_id]
