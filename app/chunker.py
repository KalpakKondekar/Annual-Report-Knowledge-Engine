"""Chunk extracted PDF text and structured financial tables."""

import re
from typing import Any, Sequence
from uuid import uuid4

from langchain_text_splitters import RecursiveCharacterTextSplitter


_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_FINANCIAL_ROW_FIELDS = (
    "particulars",
    "note_reference",
    "march_31_2025",
    "march_31_2024",
)


def _new_chunk_id() -> str:
    return uuid4().hex


def _token_count(text: str) -> int:
    return len(_TOKEN_PATTERN.findall(text))


def _bbox_union(boxes: list[Sequence[float]]) -> list[float] | None:
    if not boxes:
        return None

    return [
        min(float(box[0]) for box in boxes),
        min(float(box[1]) for box in boxes),
        max(float(box[2]) for box in boxes),
        max(float(box[3]) for box in boxes),
    ]


def _chunk_text(
    text: str,
    page_number: int,
    section: str,
    bounding_box: Sequence[float] | None,
    chunk_size: int,
    overlap: int,
) -> list[dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=_token_count,
        keep_separator=True,
        strip_whitespace=False,
    )
    chunks: list[dict[str, Any]] = []

    for chunk_text in splitter.split_text(text):
        chunks.append(
            {
                "chunk_id": _new_chunk_id(),
                "page_number": page_number,
                "section": section,
                "content_type": "text",
                "content": chunk_text,
                "bounding_box": (
                    list(bounding_box) if bounding_box is not None else None
                ),
            }
        )

    return chunks


def _format_table_row(row: Any) -> str:
    if isinstance(row, dict):
        cells = [row.get(field, "") for field in _FINANCIAL_ROW_FIELDS]
    elif isinstance(row, (list, tuple)):
        cells = row
    else:
        raise TypeError("Table rows must be dictionaries, lists, or tuples.")

    return " | ".join("" if value is None else str(value) for value in cells)


def _table_chunk_bbox(
    rows: list[Any],
    table_bbox: Sequence[float] | None,
) -> list[float] | None:
    row_boxes = [
        row["bbox"]
        for row in rows
        if isinstance(row, dict) and row.get("bbox") is not None
    ]
    combined_bbox = _bbox_union(row_boxes)
    if combined_bbox is not None:
        return combined_bbox
    return list(table_bbox) if table_bbox is not None else None


def _chunk_table(
    table: dict[str, Any],
    page_number: int,
    section: str,
    chunk_size: int,
    table_index: int,
) -> list[dict[str, Any]]:
    rows = table.get("rows", [])
    headers = table.get("column_headers", [])
    table_section = str(
        table.get("section")
        or (
            "Consolidated Balance Sheet"
            if table.get("table_type") == "consolidated_balance_sheet"
            else section
        )
    )
    header_line = " | ".join(
        "" if value is None else str(value) for value in headers
    )
    header_tokens = _token_count(header_line)
    chunks: list[dict[str, Any]] = []
    current_rows: list[Any] = []
    current_lines = [header_line] if header_line else []
    current_token_count = header_tokens

    def emit_chunk() -> None:
        nonlocal current_rows, current_lines, current_token_count
        if not current_rows:
            return

        chunks.append(
            {
                "chunk_id": _new_chunk_id(),
                "page_number": page_number,
                "section": table_section,
                "content_type": "table",
                "content": "\n".join(current_lines),
                "bounding_box": _table_chunk_bbox(
                    current_rows,
                    table.get("bbox"),
                ),
                "table_type": table.get("table_type"),
                "table_index": table_index,
                "column_headers": headers,
                "rows": list(current_rows),
            }
        )
        current_rows = []
        current_lines = [header_line] if header_line else []
        current_token_count = header_tokens

    for row in rows:
        row_text = _format_table_row(row)
        row_token_count = _token_count(row_text)
        if (
            current_rows
            and current_token_count + row_token_count > chunk_size
        ):
            emit_chunk()

        current_rows.append(row)
        current_lines.append(row_text)
        current_token_count += row_token_count

        if current_token_count > chunk_size:
            emit_chunk()

    emit_chunk()
    return chunks


def chunk_extracted_content(
    extracted_pages: Sequence[dict[str, Any]],
    chunk_size: int = 180,
    overlap: int = 30,
) -> list[dict[str, Any]]:
    """Create overlapping text chunks and row-preserving table chunks."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1.")

    chunks: list[dict[str, Any]] = []

    for page in extracted_pages:
        if "page_number" not in page:
            raise ValueError("Each extracted page must include page_number.")

        page_number = int(page["page_number"])
        section = str(page.get("section") or "Unknown")
        page_text = page.get("text", "")
        if page_text:
            chunks.extend(
                _chunk_text(
                    str(page_text),
                    page_number,
                    section,
                    page.get("bbox"),
                    chunk_size,
                    overlap,
                )
            )

        financial_tables = page.get("financial_tables") or []
        tables = financial_tables if financial_tables else page.get("tables", [])
        for table_index, table in enumerate(tables):
            chunks.extend(
                _chunk_table(
                    table,
                    page_number,
                    section,
                    chunk_size,
                    table_index,
                )
            )

    return chunks