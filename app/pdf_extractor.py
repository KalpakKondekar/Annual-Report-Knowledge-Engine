"""Local PDF extraction using PyMuPDF."""

import re
from pathlib import Path
from typing import Any

import pymupdf


_BALANCE_SHEET_PAGE_NUMBER = 180
_BALANCE_SHEET_RESOURCE_NAME = "C2_0"
_BALANCE_SHEET_BASE_FONT = "DMUGFM+Calibri-Light"
_BALANCE_SHEET_FONT_NAME = "Calibri-Light"
_BALANCE_SHEET_GLYPH_ID = 1008
_BALANCE_SHEET_TABLE_Y_RANGE = (98.0, 606.0)
_BALANCE_SHEET_COLUMNS = {
    "particulars": (48.0, 350.0),
    "note_reference": (350.0, 410.0),
    "march_31_2025": (410.0, 490.0),
    "march_31_2024": (490.0, 560.0),
}


def _bbox(box: Any) -> list[float]:
    """Convert a PyMuPDF rectangle to a JSON-friendly bounding box."""
    return [round(float(value), 2) for value in box]


def _union_bbox(boxes: list[tuple[float, float, float, float]]) -> list[float] | None:
    if not boxes:
        return None

    return _bbox(
        (
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        )
    )


def _clean_table_cell(value: str | None) -> str:
    if value is None:
        return ""
    return " ".join(value.replace("\n", " ").split())


def _extract_headings(page: pymupdf.Page) -> list[dict[str, Any]]:
    page_dict = page.get_text("dict")
    text_sizes: list[float] = []
    blocks: list[tuple[dict[str, Any], str, float]] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue

        pieces: list[str] = []
        sizes: list[float] = []
        fonts: list[str] = []

        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                if text:
                    pieces.append(text)
                    sizes.append(float(span.get("size", 0)))
                    fonts.append(str(span.get("font", "")))
                    text_sizes.append(float(span.get("size", 0)))

        text = " ".join(pieces).strip()
        if text:
            average_size = sum(sizes) / len(sizes) if sizes else 0.0
            blocks.append((block, text, average_size))

    if not text_sizes:
        return []

    median_size = sorted(text_sizes)[len(text_sizes) // 2]
    headings: list[dict[str, Any]] = []

    for block, text, average_size in blocks:
        first_span = next(
            (
                span
                for line in block.get("lines", [])
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            ),
            {},
        )
        font_name = str(first_span.get("font", "")).lower()
        is_bold = "bold" in font_name or "black" in font_name
        is_large = average_size >= median_size * 1.15
        is_short = len(text) <= 160

        if is_short and (is_bold or is_large):
            headings.append(
                {
                    "text": text,
                    "bbox": _bbox(block["bbox"]),
                }
            )

    return headings


def _xref_from_reference(reference: str) -> int | None:
    match = re.search(r"(\d+)\s+0\s+R", reference)
    return int(match.group(1)) if match else None


def _tounicode_map(document: pymupdf.Document, font_xref: int) -> dict[int, int]:
    kind, reference = document.xref_get_key(font_xref, "ToUnicode")
    if kind != "xref":
        return {}

    cmap_xref = _xref_from_reference(reference)
    if cmap_xref is None:
        return {}

    cmap_stream = document.xref_stream(cmap_xref)
    if cmap_stream is None:
        return {}

    cmap_text = cmap_stream.decode("latin-1")
    return {
        int(source, 16): int(target, 16)
        for source, target in re.findall(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>",
            cmap_text,
        )
    }


def _page_uses_resource_codes(
    document: pymupdf.Document,
    page: pymupdf.Page,
    resource_name: str,
    character_codes: set[int],
) -> bool:
    kind, contents_reference = document.xref_get_key(page.xref, "Contents")
    if kind not in {"xref", "array"}:
        return False

    content_xrefs = re.findall(r"(\d+)\s+0\s+R", contents_reference)
    if not content_xrefs:
        return False

    font_or_text_pattern = re.compile(
        rb"/([A-Za-z0-9_]+)\s+[-+]?(?:\d+(?:\.\d*)?|\.\d+)\s+Tf"
        rb"|<([0-9A-Fa-f]+)>"
    )
    for content_xref in content_xrefs:
        stream = document.xref_stream(int(content_xref))
        if stream is None:
            continue

        active_font: bytes | None = None
        used_codes: set[int] = set()
        for match in font_or_text_pattern.finditer(stream):
            font_name = match.group(1)
            if font_name is not None:
                active_font = font_name
                continue

            if active_font != resource_name.encode("ascii"):
                continue

            encoded_text = match.group(2).decode("ascii")
            source_codes = {
                int(encoded_text[index:index + 4], 16)
                for index in range(0, len(encoded_text) - 3, 4)
            }
            used_codes.update(source_codes)

        if character_codes.issubset(used_codes):
            return True

    return False


def _verified_balance_sheet_font(
    document: pymupdf.Document,
    page: pymupdf.Page,
    page_number: int,
) -> bool:
    if page_number != _BALANCE_SHEET_PAGE_NUMBER:
        return False

    page_text = " ".join(page.get_text("text").split())
    if "Consolidated Balance Sheet" not in page_text:
        return False

    font_resources = document.get_page_fonts(page_number - 1, full=True)
    font_resource = next(
        (
            font
            for font in font_resources
            if font[4] == _BALANCE_SHEET_RESOURCE_NAME
            and font[2] == "Type0"
            and font[3] == _BALANCE_SHEET_BASE_FONT
            and font[5] == "Identity-H"
        ),
        None,
    )
    if font_resource is None:
        return False

    font_xref = int(font_resource[0])
    character_map = _tounicode_map(document, font_xref)
    expected_digit_mappings = {
        **{
            code: ord(digit)
            for code, digit in zip(range(0x03EC, 0x03F0), "0123")
        },
        **{
            code: ord(digit)
            for code, digit in zip(range(0x03F1, 0x03F6), "56789")
        },
    }
    if any(
        character_map.get(code) != character
        for code, character in expected_digit_mappings.items()
    ):
        return False
    if 0x03F0 in character_map or character_map.get(0x003E) != ord("L"):
        return False

    descendant_kind, descendant_reference = document.xref_get_key(
        font_xref,
        "DescendantFonts",
    )
    if descendant_kind != "xref":
        return False
    descendant_array_xref = _xref_from_reference(descendant_reference)
    if descendant_array_xref is None:
        return False

    descendant_xref = _xref_from_reference(
        document.xref_object(descendant_array_xref, compressed=False)
    )
    if descendant_xref is None:
        return False
    if document.xref_get_key(descendant_xref, "Subtype") != (
        "name",
        "/CIDFontType2",
    ):
        return False
    if document.xref_get_key(descendant_xref, "CIDToGIDMap") != (
        "name",
        "/Identity",
    ):
        return False

    descriptor_kind, descriptor_reference = document.xref_get_key(
        descendant_xref,
        "FontDescriptor",
    )
    if descriptor_kind != "xref":
        return False
    descriptor_xref = _xref_from_reference(descriptor_reference)
    if descriptor_xref is None:
        return False
    if document.xref_get_key(descriptor_xref, "FontFile2")[0] != "xref":
        return False

    return _page_uses_resource_codes(
        document,
        page,
        _BALANCE_SHEET_RESOURCE_NAME,
        {0x003E, 0x03F0},
    )


def _row_word_groups(page: pymupdf.Page) -> list[list[dict[str, Any]]]:
    y_min, y_max = _BALANCE_SHEET_TABLE_Y_RANGE
    word_groups: list[list[dict[str, Any]]] = []

    words = sorted(
        (
            {
                "text": word[4],
                "bbox": tuple(float(value) for value in word[:4]),
            }
            for word in page.get_text("words")
            if y_min <= word[1] and word[3] <= y_max
        ),
        key=lambda word: (word["bbox"][1], word["bbox"][0]),
    )

    for word in words:
        word_y = word["bbox"][1]
        if (
            word_groups
            and abs(word_y - word_groups[-1][0]["bbox"][1]) <= 1.5
        ):
            word_groups[-1].append(word)
        else:
            word_groups.append([word])

    return word_groups


def _trace_cell(
    text_trace: list[dict[str, Any]],
    row_center_y: float,
    x_range: tuple[float, float],
    *,
    repair_missing_four: bool,
) -> tuple[str, list[tuple[float, float, float, float]]]:
    characters: list[tuple[float, str, tuple[float, float, float, float]]] = []
    seen_characters: set[tuple[int, int, tuple[float, ...]]] = set()

    for span in text_trace:
        for character in span.get("chars", []):
            unicode_value, glyph_id, _, raw_bbox = character
            char_bbox = tuple(float(value) for value in raw_bbox)
            center_x = (char_bbox[0] + char_bbox[2]) / 2
            center_y = (char_bbox[1] + char_bbox[3]) / 2
            if not x_range[0] <= center_x < x_range[1]:
                continue
            if abs(center_y - row_center_y) > 2.0:
                continue

            character_key = (
                int(unicode_value),
                int(glyph_id),
                tuple(round(value, 3) for value in char_bbox),
            )
            if character_key in seen_characters:
                continue
            seen_characters.add(character_key)

            if (
                repair_missing_four
                and span.get("font") == _BALANCE_SHEET_FONT_NAME
                and glyph_id == _BALANCE_SHEET_GLYPH_ID
                and unicode_value == 0xFFFD
            ):
                char_text = "4"
            elif 0 <= unicode_value <= 0x10FFFF:
                char_text = chr(unicode_value)
            else:
                continue

            characters.append((char_bbox[0], char_text, char_bbox))

    characters.sort(key=lambda character: character[0])
    text = "".join(character[1] for character in characters)
    return text, [character[2] for character in characters]


def _extract_balance_sheet_table(
    document: pymupdf.Document,
    page: pymupdf.Page,
    page_number: int,
    detected_table_bboxes: list[list[float]],
) -> dict[str, Any] | None:
    if not _verified_balance_sheet_font(document, page, page_number):
        return None

    word_groups = _row_word_groups(page)
    text_trace = page.get_texttrace()
    table_rows: list[dict[str, Any]] = []

    for word_group in word_groups:
        word_bboxes = [word["bbox"] for word in word_group]
        row_top = min(bbox[1] for bbox in word_bboxes)
        row_bottom = max(bbox[3] for bbox in word_bboxes)
        row_center_y = (row_top + row_bottom) / 2
        cells: dict[str, str] = {}
        cell_bboxes: dict[str, list[float] | None] = {}

        for column_name, x_range in _BALANCE_SHEET_COLUMNS.items():
            cell_text, character_bboxes = _trace_cell(
                text_trace,
                row_center_y,
                x_range,
                repair_missing_four=column_name
                in {"march_31_2025", "march_31_2024"},
            )
            cell_text = _clean_table_cell(cell_text)
            if column_name.startswith("march_31_"):
                cell_text = re.sub(r"\s+", "", cell_text)
            cells[column_name] = cell_text
            cell_bboxes[column_name] = _union_bbox(character_bboxes)

        if not any(cells.values()):
            continue

        row_bbox_candidates = [
            tuple(float(value) for value in bbox)
            for bbox in cell_bboxes.values()
            if bbox is not None
        ]
        if not row_bbox_candidates:
            row_bbox_candidates = word_bboxes

        table_rows.append(
            {
                **cells,
                "page_number": page_number,
                "bbox": _union_bbox(row_bbox_candidates),
                "cell_bboxes": cell_bboxes,
            }
        )

    if not table_rows:
        return None

    detected_bbox = (
        tuple(detected_table_bboxes[0])
        if detected_table_bboxes
        else (48.5, 82.05, 48.5, 605.77)
    )
    table_words = [
        word
        for group in word_groups
        for word in group
    ]
    full_bbox = _union_bbox(
        [detected_bbox]
        + [word["bbox"] for word in table_words]
        + [
            tuple(row["bbox"])
            for row in table_rows
            if row["bbox"] is not None
        ]
    )

    return {
        "table_type": "consolidated_balance_sheet",
        "page_number": page_number,
        "content_type": "financial_table",
        "bbox": full_bbox,
        "column_headers": [
            "Particulars",
            "Note",
            "As at March 31, 2025",
            "As at March 31, 2024",
        ],
        "column_positions": {
            name: list(x_range)
            for name, x_range in _BALANCE_SHEET_COLUMNS.items()
        },
        "rows": table_rows,
    }


def extract_pdf(
    pdf_path: str | Path,
    max_pages: int | None = None,
) -> list[dict[str, Any]]:
    """Extract page text, headings, and table rows from a PDF."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    extracted_pages: list[dict[str, Any]] = []

    with pymupdf.open(path) as document:
        for page_index, page in enumerate(document):
            if max_pages is not None and page_index >= max_pages:
                break

            heading_blocks = _extract_headings(page)
            section = heading_blocks[0]["text"] if heading_blocks else "Unknown"

            tables: list[dict[str, Any]] = []
            detected_table_bboxes: list[list[float]] = []
            table_finder = page.find_tables()

            for table_index, table in enumerate(table_finder.tables):
                raw_rows = table.extract()
                cleaned_rows = [
                    [_clean_table_cell(cell) for cell in row]
                    for row in raw_rows
                ]

                column_headers = cleaned_rows[0] if cleaned_rows else []
                body_rows = cleaned_rows[1:] if cleaned_rows else []

                tables.append(
                    {
                        "table_index": table_index,
                        "bbox": _bbox(table.bbox),
                        "column_headers": column_headers,
                        "rows": body_rows,
                    }
                )
                detected_table_bboxes.append(_bbox(table.bbox))

            balance_sheet_table = _extract_balance_sheet_table(
                document,
                page,
                page_index + 1,
                detected_table_bboxes,
            )

            extracted_pages.append(
                {
                    "page_number": page_index + 1,
                    "section": section,
                    "content_type": "page",
                    "text": page.get_text("text").strip(),
                    "headings": heading_blocks,
                    "tables": tables,
                    "financial_tables": (
                        [balance_sheet_table]
                        if balance_sheet_table is not None
                        else []
                    ),
                    "bbox": _bbox(page.rect),
                }
            )

    return extracted_pages


if __name__ == "__main__":
    pdf_path = "data/annual_report.pdf"

    try:
        pages = extract_pdf(pdf_path)

        text_blocks = [
            page
            for page in pages
            if str(page.get("text", "")).strip()
        ]
        tables = [
            (page["page_number"], table)
            for page in pages
            for table in page.get("tables", [])
        ]

        print(f"Total pages processed: {len(pages)}")
        print(f"Number of text blocks extracted: {len(text_blocks)}")
        print(f"Number of tables detected: {len(tables)}")

        if text_blocks:
            sample = text_blocks[0]
            sample_text = str(sample["text"]).strip().replace("\n", " ")
            print(
                f"Sample text block - page {sample['page_number']}: "
                f"{sample_text[:300]}"
            )
        else:
            print("Sample text block: No text blocks found.")

        if tables:
            sample_page_number, sample_table = tables[0]
            print(
                f"Sample table - page {sample_page_number}: "
                f"{sample_table['rows'][:5]}"
            )
        else:
            print("Sample table: No tables found.")

    except FileNotFoundError as error:
        print(f"Error: PDF file is missing: {pdf_path}")
        print(f"Details: {error}")
    except Exception as error:
        print(f"Error: PDF extraction failed: {type(error).__name__}: {error}")