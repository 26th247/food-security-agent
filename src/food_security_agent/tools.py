"""Reusable report tools for the food security agent.

Pattern mirrors the course documentation-agent SearchTools class and the
colleague DocumentTools style: state lives on the instance; method signatures
and docstrings become the tool schema for PydanticAI.
"""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Any

from minsearch import Index
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)

# Best configuration from evals/evaluate_retrieval.py: 100% evidence hit@5,
# MRR 0.90 on 24 retrieval questions.
CHUNK_SIZE = 3000
CHUNK_STEP = 1500

REPORTS: dict[str, dict[str, str]] = {
    "ipc_somalia_post_deyr_2025_findings_feb2026.pdf": {
        "source_org": "IPC",
        "title": "Somalia 2025/26 Post Deyr IPC Analysis - Briefing Presentation for All Stakeholders",
        "publication_date": "2026-02-24",
    },
    "ipc_somalia_apr_jun2025_report.pdf": {
        "source_org": "IPC",
        "title": "Somalia IPC Acute Food Insecurity and Acute Malnutrition Analysis - Updated Projection, April-June 2025",
        "publication_date": "2025-03-29",
    },
    "ipc_somalia_jul_dec2026_report.pdf": {
        "source_org": "IPC",
        "title": "Somalia IPC Acute Food Insecurity and Acute Malnutrition Analysis, July-December 2026 (Risk of Famine)",
        "publication_date": "2026-09-23",
    },
    "ipc_somalia_jul_dec2026_snapshot.pdf": {
        "source_org": "IPC",
        "title": "Somalia IPC Acute Food Insecurity and Malnutrition Snapshot, July-December 2026",
        "publication_date": "2026-09-23",
    },
    "fsnau_post_gu_2026_nutrition_summary.pdf": {
        "source_org": "FSNAU",
        "title": "Somalia 2026 Post Gu Key Nutrition Results Summary",
        "publication_date": "2026-09-23",
    },
    "fsnau_cfsva_2026.pdf": {
        "source_org": "FSNAU",
        "title": "Somalia Comprehensive Food Security and Vulnerability Analysis (CFSVA) 2026",
        "publication_date": "2026",
    },
    "wfp_somalia_country_brief_feb2026.pdf": {
        "source_org": "WFP",
        "title": "WFP Somalia Country Brief, February 2026",
        "publication_date": "2026-02",
    },
    "wfp_somalia_country_brief_nov2025.pdf": {
        "source_org": "WFP",
        "title": "WFP Somalia Country Brief, November 2025",
        "publication_date": "2025-11",
    },
}

SOMALIA_REGIONS = [
    "Awdal",
    "Woqooyi Galbeed",
    "Togdheer",
    "Sanaag",
    "Sool",
    "Bari",
    "Nugaal",
    "Mudug",
    "Galgaduud",
    "Hiraan",
    "Middle Shabelle",
    "Banadir",
    "Lower Shabelle",
    "Bay",
    "Bakool",
    "Gedo",
    "Middle Juba",
    "Lower Juba",
]


def extract_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def detect_region(text: str) -> str | None:
    found = {
        region
        for region in SOMALIA_REGIONS
        if re.search(rf"\b{re.escape(region)}\b", text)
    }
    if len(found) == 1:
        return found.pop()
    if len(found) > 1:
        return "multiple"
    return None


def sliding_window(
    text: str,
    size: int = CHUNK_SIZE,
    step: int = CHUNK_STEP,
) -> list[str]:
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + size
        chunks.append(text[start:end])
        if end >= text_length:
            break
        start = end - step

    return chunks


def load_documents(data_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load PDF reports into searchable chunks plus full-text file index."""
    documents: list[dict[str, Any]] = []
    file_index: dict[str, str] = {}

    for filename, meta in REPORTS.items():
        path = data_dir / filename
        if not path.exists():
            continue

        full_text = extract_text(path)
        file_index[filename] = full_text

        for chunk_id, chunk_text in enumerate(
            sliding_window(full_text, size=CHUNK_SIZE, step=CHUNK_STEP)
        ):
            documents.append(
                {
                    "filename": filename,
                    "source_org": meta["source_org"],
                    "title": meta["title"],
                    "publication_date": meta["publication_date"],
                    "region": detect_region(chunk_text),
                    "chunk_id": chunk_id,
                    "content": chunk_text,
                }
            )

    return documents, file_index


def build_index(documents: list[dict[str, Any]]) -> Index:
    index = Index(
        text_fields=["title", "content"],
        keyword_fields=["source_org", "region", "filename"],
    )
    index.fit(documents)
    return index


class ReportTools:
    """Search and fetch tools over Somalia food security reports."""

    def __init__(
        self,
        index: Index,
        file_index: dict[str, str],
        *,
        max_report_chars: int = 12000,
    ) -> None:
        self.index = index
        self.file_index = file_index
        self.max_report_chars = max_report_chars

    @property
    def tools(self):
        """Bound methods the agent can call."""
        return [self.list_reports, self.search_reports, self.get_report]

    def list_reports(self) -> list[dict[str, str]]:
        """List available food security reports with source, title, and date.

        Call this first when you need to discover which reports exist, or to
        pick an exact filename before calling get_report.

        Returns:
            Metadata for each indexed report (filename, source_org, title,
            publication_date).
        """
        rows: list[dict[str, str]] = []
        for filename, meta in REPORTS.items():
            if filename in self.file_index:
                rows.append(
                    {
                        "filename": filename,
                        "source_org": meta["source_org"],
                        "title": meta["title"],
                        "publication_date": meta["publication_date"],
                    }
                )
        return rows

    def search_reports(self, query: str, num_results: int = 8) -> list[dict[str, Any]]:
        """Search IPC/FSNAU/WFP report chunks for passages matching a query.

        Use this for open questions about drivers, regions, seasons, or
        nutrition. Prefer specific queries (region + driver + season).

        Args:
            query: Natural-language search query.
            num_results: Maximum chunks to return (default 8).

        Returns:
            Ranked chunks with filename, source_org, title, publication_date,
            region, chunk_id, and content.
        """
        return self.index.search(query=query, num_results=num_results)

    def get_report(self, filename: str) -> str:
        """Fetch the full text of one report by exact filename.

        Use after list_reports or search_reports when snippets are not enough
        and you need broader context from a specific document.

        Args:
            filename: Exact PDF filename from list_reports / search_reports.

        Returns:
            Report text (truncated for model context), or an error message if
            the filename is unknown.
        """
        if filename not in self.file_index:
            available = ", ".join(sorted(self.file_index))
            return f"Unknown filename '{filename}'. Available: {available}"

        content = self.file_index[filename]
        if len(content) > self.max_report_chars:
            return content[: self.max_report_chars] + "\n\n[truncated]"
        return content


def create_report_tools(data_dir: Path | str, *, use_cache: bool = True) -> ReportTools:
    """Build ReportTools from the local data directory, with optional cache."""
    data_dir = Path(data_dir)
    cache_dir = data_dir.parent / ".cache"
    cache_file = cache_dir / f"report_tools_{CHUNK_SIZE}_{CHUNK_STEP}.pkl"

    if use_cache and cache_file.exists():
        with cache_file.open("rb") as f:
            cache = pickle.load(f)
        return ReportTools(index=cache["index"], file_index=cache["file_index"])

    documents, file_index = load_documents(data_dir)
    if not documents:
        raise FileNotFoundError(f"No report PDFs found in {data_dir}")

    index = build_index(documents)

    if use_cache:
        cache_dir.mkdir(exist_ok=True)
        with cache_file.open("wb") as f:
            pickle.dump({"index": index, "file_index": file_index}, f)

    return ReportTools(index=index, file_index=file_index)
