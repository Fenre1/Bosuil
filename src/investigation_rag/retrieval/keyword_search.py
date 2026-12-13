from __future__ import annotations

import re

from investigation_rag.db.sqlite_db import SQLiteDB
from investigation_rag.retrieval.ranking import SearchResult, row_to_result


class KeywordSearcher:
    def __init__(self, db: SQLiteDB):
        self.db = db

    def search(
        self,
        investigation_id: int,
        query: str,
        limit: int | None = 20,
        folder_paths: list[str] | None = None,
        source_types: list[str] | None = None,
    ) -> list[SearchResult]:
        fts_query = to_fts_query(query)
        if not fts_query:
            return []
        rows = self.db.keyword_search(
            investigation_id,
            fts_query,
            limit,
            folder_paths=folder_paths,
            source_types=source_types,
        )
        results: list[SearchResult] = []
        for row in rows:
            try:
                rank = float(row["rank"])
            except Exception:
                rank = 0.0
            results.append(row_to_result(row, score=-rank))
        return results


QUESTION_WORDS = frozenset("""
    aan als bij dat de den der die dit door een en er had heeft hebben het hoe in is kan
    met naar of om op over te ten tot uit van voor waar waarom wanneer wat welke welk
    werd werden wie zijn was wordt zouden
    a an and are as at be by can did do does for from had has have how in is it of on or
    that the to were what when where which who why with would
""".split())


def to_fts_query(query: str) -> str:
    # Match individual concepts, quoting identifiers such as BR-041 for SQLite FTS5.
    terms = query_terms(query)
    content = [term for term in terms if term.casefold() not in QUESTION_WORDS or term.isupper()]
    return " OR ".join(f'"{term}"' for term in (content or terms)[:64])


def query_terms(query: str) -> list[str]:
    tokens = re.findall(r"[\w\-]+", query, flags=re.UNICODE)
    terms = []
    seen = set()
    for token in tokens:
        key = token.casefold()
        if key in seen:
            continue
        seen.add(key)
        terms.append(token)
    return terms
