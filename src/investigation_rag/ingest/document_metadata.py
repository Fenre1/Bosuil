"""Build searchable descriptions once per bounded part of a logical document."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import PureWindowsPath
from typing import Any

from investigation_rag.chunking.base import Chunk
from investigation_rag.config import AppConfig
from investigation_rag.db.sqlite_db import SQLiteDB
from investigation_rag.embeddings.ollama_client import OllamaClient, OllamaError
from investigation_rag.ingest.hashing import sha256_text
from investigation_rag.ingest.searchable_text import estimate_embedding_tokens

IDENTITY_FIELDS = {
    "document_type": "Document type", "title": "Title", "author": "Author",
    "interviewee": "Interviewee", "organisation": "Represented organisation",
    "date": "Date", "period": "Period covered", "subject": "Subject",
}
REQUEST_FOLDERS = {
    "requested information", "requested documents", "opgevraagde informatie",
    "opgevraagde documenten", "opgevraagde stukken", "informatie opgevraagd",
    "aangeleverde informatie", "ontvangen informatie", "informatieverzoeken",
}


def supplier_from_path(path: str) -> str:
    """Only the folder immediately below a collection category denotes a supplier."""
    folders = PureWindowsPath(path).parent.parts
    for index, name in enumerate(folders[:-1]):
        label = re.sub(r"^[\d. _-]+", "", name.casefold())
        if re.sub(r"[_ -]+", " ", label).strip() in REQUEST_FOLDERS:
            return folders[index + 1]
    return ""


def identity_text(identity: dict[str, str]) -> str:
    return "\n".join(f"{label}: {identity[key]}" for key, label in IDENTITY_FIELDS.items() if identity.get(key))


def passage_context(path: str, metadata: dict[str, Any]) -> str:
    lines = []
    supplier = supplier_from_path(path)
    if supplier:
        lines.append(f"Supplied by (folder): {supplier}")
    identity = identity_text(metadata.get("document_identity", {}))
    if identity:
        lines.append(identity)
    if metadata.get("passage_context"):
        lines.append(f"Passage context: {metadata['passage_context']}")
    return "\n".join(lines)


def _windows(chunks: list[Chunk], context_size: int) -> Iterator[list[Chunk]]:
    # Keep room for the prompt, preceding passage, source identity and generated JSON.
    budget = min(11000, max(1200, context_size - 4600))
    group: list[Chunk] = []
    used = 0
    for chunk in chunks:
        cost = estimate_embedding_tokens(chunk.text) + 100
        if group and (used + cost > budget or len(group) >= 10):
            yield group
            group, used = [], 0
        group.append(chunk)
        used += cost
    if group:
        yield group


INSTRUCTIONS = """Index this investigation document. Write field values in its original language.
Use the current passages to describe this part, with prior context to resolve references.
For interviews identify the speaker and their organisation, keep the question with the answer.
For mail, separate sender, recipients and quoted speakers. For minutes include decisions and participants.
For reports and procedures capture scope, versions and dates. For logs keep identifiers, units and times.
For news and social posts distinguish the publisher from the people quoted.
Return one JSON object. Use these keys:
{"document_type":"","title":"","author":"","interviewee":"","organisation":"","date":"",
 "period":"","subject":"","summary":"Short summary of this part",
 "overview":"Update the overall document summary in up to three sentences including earlier parts",
 "topics":["distinct subjects including brief mentions"], "terminology":["codes and aliases"],
 "questions":["two or three specific questions these passages could answer"],
 "contexts":{"1":"One short sentence describing passage 1, naming the speaker, subject and activity"}}
Include a context for every numbered passage, using its number as key. Keep document identity
consistent across parts. Organisation means the organisation represented by the speaker or author.
"""


def _prompt(group: list[Chunk], identity: dict[str, str], previous: str, overview: str) -> str:
    first = group[0].metadata
    fields = ("title", "author", "creation_date", "subject", "sender", "recipients", "date", "attachment_name")
    header = {k: str(first[k])[:240] for k in fields if first.get(k)}
    passages = "\n\n".join(
        f"[{n}] {str(c.metadata.get('heading_path_text') or '')[:180]}\n{c.text}"
        for n, c in enumerate(group, 1)
    )
    return (f"{INSTRUCTIONS}\nHeader: {json.dumps(header, ensure_ascii=False)}\n"
            f"Document identity: {identity_text(identity)}\nEarlier parts: {overview}\n"
            f"Previous passage ending: {previous}\n"
            f"Current passages:\n{passages}")


def _items(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    return [str(item).strip() for item in value if item] if isinstance(value, list) else []


def _extend_embedding(chunk: Chunk, config: AppConfig) -> None:
    meta = chunk.metadata
    existing = str(meta.get("embedding_context") or "")
    extra = "\n".join(filter(None, (meta.get("passage_context"), identity_text(meta.get("document_identity", {})))))
    combined = f"{existing}\n\n{chunk.text}" if existing else chunk.text
    # The chunker has already budgeted the source and structural metadata.
    room = min(config.chunk_max_chars - len(combined) - 2,
               3 * config.chunk_max_tokens - len(combined.encode("utf-8")) - 2, 850)
    if extra and room > 0:
        prefix = extra.encode("utf-8")[:room].decode("utf-8", errors="ignore")
        meta["embedding_context"] = "\n".join(filter(None, (prefix, existing)))


class DocumentDescriber:
    def __init__(self, config: AppConfig, db: SQLiteDB):
        self.config = config
        self.db = db
        self.model = config.metadata_llm_model or config.ollama_llm_model
        self.failures = 0
        self.cache_hits = 0
        self.client = OllamaClient(config.ollama_base_url, timeout=config.ollama_timeout_seconds,
                                   allow_remote=config.ollama_allow_remote, num_ctx=config.metadata_num_ctx)

    def _generate(self, prompt: str) -> dict[str, Any]:
        key = sha256_text(f"{self.model}\n{self.config.metadata_num_ctx}\n{prompt}")
        with self.db.connection() as conn:
            row = conn.execute("SELECT result_json FROM document_metadata_cache WHERE cache_key=?", (key,)).fetchone()
        if row:
            self.cache_hits += 1
            return json.loads(row[0])
        if self.failures >= 3:
            raise OllamaError("Metadata model unavailable for this scan. Retry with Fast rescan.")
        try:
            generation = self.client.generate_detailed(
                self.model, prompt, options={"temperature": 0, "num_predict": 2400}, think=False, json_output=True,
            )
        except OllamaError:
            # Avoid a network timeout for every document when the local server is down.
            self.failures += 1
            raise
        self.failures = 0
        data = json.loads(generation.response)
        if not isinstance(data, dict) or not data:
            raise ValueError("No document metadata returned")
        with self.db.transaction() as conn:
            conn.execute("INSERT OR REPLACE INTO document_metadata_cache VALUES (?,?)", (key, generation.response))
        return data

    def describe(self, chunks: list[Chunk], stop: Callable[[], bool], log: Callable[[str], None]) -> bool:
        sources: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            sources[chunk.metadata.get("source_document_id", "root")].append(chunk)
        complete = True
        for source in sources.values():
            identity: dict[str, str] = {}
            previous = ""
            overview = ""
            for group in _windows(source, self.config.metadata_num_ctx):
                if stop():
                    return False
                try:
                    data = self._generate(_prompt(group, identity, previous, overview))
                except (OllamaError, ValueError) as exc:
                    log(f"Document metadata unavailable at chunk {group[0].chunk_index + 1}: {exc}")
                    complete = False
                    continue
                for key in IDENTITY_FIELDS:
                    if data.get(key):
                        identity.setdefault(key, str(data[key]).strip()[:250])
                section: dict[str, Any] = {key: _items(data.get(key)) for key in ("topics", "terminology", "questions")}
                section["summary"] = str(data.get("summary") or "").strip()
                overview = str(data.get("overview") or overview or section["summary"]).strip()[:850]
                section["start"] = group[0].chunk_index
                contexts = data.get("contexts", {})
                if isinstance(contexts, list):
                    contexts = {str(n): item for n, item in enumerate(contexts, 1)}
                for n, chunk in enumerate(group, 1):
                    context = contexts.get(str(n)) if isinstance(contexts, dict) else ""
                    chunk.metadata.update(document_identity=identity, document_section=section,
                                          metadata_model=self.model, passage_context=str(context or "")[:500])
                previous = group[-1].text[-650:]
            for chunk in source:
                if "document_section" in chunk.metadata:
                    chunk.metadata["document_summary"] = overview
                _extend_embedding(chunk, self.config)
        return complete


def save_sections(db: SQLiteDB, records: list[dict[str, Any]]) -> None:
    sections: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        section = record["metadata"].get("document_section")
        if section:
            sections[section["start"]].append(record)
    with db.transaction() as conn:
        indexed_sources = set()
        for group in sections.values():
            first = group[0]
            meta = first["metadata"]
            section = meta["document_section"]
            source_id = meta.get("source_document_id", "root")
            overview = meta["document_summary"] if source_id not in indexed_sources else ""
            indexed_sources.add(source_id)
            description = "\n".join(dict.fromkeys(filter(None, [
                identity_text(meta["document_identity"]), section["summary"],
                *section["topics"], *section["terminology"], *section["questions"],
                overview,
                *(r["metadata"]["passage_context"] for r in group),
            ])))
            conn.execute(
                """INSERT INTO document_sections(file_id,anchor_id,chunk_ids,description,path)
                   VALUES (?,?,?,?,?)""",
                (first["file_id"], first["id"], json.dumps([r["id"] for r in group]), description, first["path"]),
            )
