"""Metadata inspection in the Files tree and shared evidence preview."""
from __future__ import annotations

from html import escape
from pathlib import PureWindowsPath
from typing import Any

from investigation_rag.ingest.document_metadata import IDENTITY_FIELDS, supplier_from_path


def _fields(values: dict[str, Any]) -> str:
    rows = []
    for label, value in values.items():
        if isinstance(value, list):
            value = " · ".join(str(item) for item in value)
        if value:
            rows.append(f"<tr><td><b>{escape(label)}</b></td><td>{escape(str(value))}</td></tr>")
    return "<table>" + "".join(rows) + "</table>" if rows else ""


def metadata_html(path: str, passages: list[tuple[int, dict]], *, links: bool = False) -> str:
    html = ["<h2>Document metadata</h2>", _fields({
        "File": PureWindowsPath(path).name, "Folder": str(PureWindowsPath(path).parent),
        "Supplied by (folder)": supplier_from_path(path),
    })]
    sources: dict[str, list[tuple[int, dict]]] = {}
    for number, meta in passages:
        sources.setdefault(meta.get("source_document_id", "root"), []).append((number, meta))
    if not sources:
        html.append("<p>No indexed passages available.</p>")
    for key, group in sources.items():
        first = group[0][1]
        if key != "root":
            name = " / ".join(str(part.get("name", "")) for part in first.get("attachment_chain", []))
            html.append(f"<h3>Attachment · {escape(name or first.get('attachment_name') or key)}</h3>")
        html.append(_fields({
            "Title": first.get("title"), "File author": first.get("author"), "Subject": first.get("subject"),
            "Sender": first.get("sender"), "Recipients": first.get("recipients"),
            "Date": first.get("date") or first.get("creation_date"), "Parent email": first.get("parent_email_subject"),
        }))
        generated = next((meta for _, meta in group if meta.get("metadata_model")), None)
        if generated is None:
            html.append("<p>No generated metadata for this source.</p>")
            continue
        html.append(f"<h3>Document identity · {escape(generated['metadata_model'])}</h3>")
        html.append(_fields({label: generated["document_identity"].get(field)
                             for field, label in IDENTITY_FIELDS.items()}))
        if generated.get("document_summary") != generated.get("document_section", {}).get("summary"):
            html.append(_fields({"Overview": generated.get("document_summary")}))
        current = None
        for number, meta in group:
            section = meta.get("document_section", {})
            if section and section.get("start") != current:
                current = section["start"]
                html.append(f"<h3>Section from chunk {current + 1}</h3>")
                html.append(_fields({
                    "Summary": section.get("summary"), "Topics": section.get("topics"),
                    "Terminology": section.get("terminology"), "Questions": section.get("questions"),
                }))
            label = f"Chunk {number + 1}"
            if meta.get("page_start"):
                label += f" · p. {meta['page_start']}"
            if links:
                label = f'<a href="chunk:{number}">{label}</a>'
            context = str(meta.get("passage_context") or meta.get("heading_path_text") or "")
            html.append(f"<p><b>{label}</b> &nbsp;{escape(context)}</p>")
    return "".join(html)
