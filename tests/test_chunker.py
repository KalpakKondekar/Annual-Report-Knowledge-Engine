import unittest

from app.chunker import chunk_extracted_content


class ChunkExtractedContentTests(unittest.TestCase):
    def test_default_text_window_and_overlap(self) -> None:
        source_tokens = [f"token{index}" for index in range(400)]
        chunks = chunk_extracted_content(
            [
                {
                    "page_number": 1,
                    "section": "Test",
                    "text": " ".join(source_tokens),
                }
            ]
        )
        chunk_tokens = [chunk["content"].split() for chunk in chunks]

        self.assertEqual([len(tokens) for tokens in chunk_tokens], [180, 180, 100])
        self.assertEqual(chunk_tokens[0][-30:], chunk_tokens[1][:30])
        self.assertEqual(chunk_tokens[1][-30:], chunk_tokens[2][:30])

    def test_text_overlap_and_balance_sheet_rows_are_preserved(self) -> None:
        balance_sheet_rows = [
            {
                "particulars": "Property, plant and equipment",
                "note_reference": "10(a)",
                "march_31_2025": "10,978",
                "march_31_2024": "9,376",
                "page_number": 180,
                "bbox": [63.15, 116.37, 542.39, 124.37],
                "cell_bboxes": {},
            },
            {
                "particulars": "Capital work-in-progress",
                "note_reference": "10(a)",
                "march_31_2025": "1,546",
                "march_31_2024": "1,564",
                "page_number": 180,
                "bbox": [63.15, 124.39, 542.43, 132.39],
                "cell_bboxes": {},
            },
            {
                "particulars": "Right-of-use assets",
                "note_reference": "9",
                "march_31_2025": "9,275",
                "march_31_2024": "7,886",
                "page_number": 180,
                "bbox": [63.15, 132.41, 542.40, 140.41],
                "cell_bboxes": {},
            },
            {
                "particulars": "Goodwill",
                "note_reference": "10(b)",
                "march_31_2025": "1,860",
                "march_31_2024": "1,832",
                "page_number": 180,
                "bbox": [63.16, 140.44, 542.60, 148.44],
                "cell_bboxes": {},
            },
            {
                "particulars": "Other intangible assets",
                "note_reference": "10(c)",
                "march_31_2025": "940",
                "march_31_2024": "510",
                "page_number": 180,
                "bbox": [63.16, 148.46, 542.17, 156.46],
                "cell_bboxes": {},
            },
            {
                "particulars": "Loans",
                "note_reference": "8(e)",
                "march_31_2025": "25",
                "march_31_2024": "2",
                "page_number": 180,
                "bbox": [51.15, 196.61, 542.58, 204.61],
                "cell_bboxes": {},
            },
        ]
        extracted_page = {
            "page_number": 180,
            "section": "Consolidated Balance Sheet",
            "content_type": "page",
            "text": " ".join(f"word{index}" for index in range(25)),
            "bbox": [0.0, 0.0, 594.0, 756.0],
            "financial_tables": [
                {
                    "table_type": "consolidated_balance_sheet",
                    "bbox": [48.5, 82.05, 542.75, 605.77],
                    "column_headers": [
                        "Particulars",
                        "Note",
                        "As at March 31, 2025",
                        "As at March 31, 2024",
                    ],
                    "rows": balance_sheet_rows,
                }
            ],
        }

        chunks = chunk_extracted_content(
            [extracted_page],
            chunk_size=10,
            overlap=3,
        )
        text_chunks = [
            chunk for chunk in chunks if chunk["content_type"] == "text"
        ]
        table_chunks = [
            chunk for chunk in chunks if chunk["content_type"] == "table"
        ]

        self.assertGreater(len(text_chunks), 1)
        self.assertEqual(
            text_chunks[0]["content"].split()[-3:],
            text_chunks[1]["content"].split()[:3],
        )
        reconstructed_text_tokens = text_chunks[0]["content"].split()
        for chunk in text_chunks[1:]:
            reconstructed_text_tokens.extend(chunk["content"].split()[3:])
        self.assertEqual(
            reconstructed_text_tokens,
            [f"word{index}" for index in range(25)],
        )
        self.assertTrue(
            all(
                chunk["page_number"] == 180
                and chunk["section"] == "Consolidated Balance Sheet"
                and chunk["bounding_box"] == extracted_page["bbox"]
                for chunk in text_chunks
            )
        )

        reconstructed_rows = [
            row
            for chunk in table_chunks
            for row in chunk["rows"]
        ]
        self.assertEqual(reconstructed_rows, balance_sheet_rows)
        self.assertTrue(all(len(chunk["rows"]) == 1 for chunk in table_chunks))
        for chunk in table_chunks:
            row = chunk["rows"][0]
            row_text = (
                f"{row['particulars']} | {row['note_reference']} | "
                f"{row['march_31_2025']} | {row['march_31_2024']}"
            )
            self.assertIn(row_text, chunk["content"])
        self.assertTrue(
            all(
                chunk["content_type"] == "table"
                and chunk["page_number"] == 180
                and chunk["section"] == "Consolidated Balance Sheet"
                and chunk["bounding_box"] is not None
                for chunk in table_chunks
            )
        )

        values_by_label = {
            row["particulars"]: (
                row["march_31_2025"],
                row["march_31_2024"],
            )
            for row in reconstructed_rows
        }
        self.assertEqual(
            values_by_label["Property, plant and equipment"],
            ("10,978", "9,376"),
        )
        self.assertEqual(
            values_by_label["Capital work-in-progress"],
            ("1,546", "1,564"),
        )
        self.assertEqual(
            values_by_label["Right-of-use assets"],
            ("9,275", "7,886"),
        )
        self.assertEqual(values_by_label["Goodwill"], ("1,860", "1,832"))
        self.assertEqual(
            values_by_label["Other intangible assets"],
            ("940", "510"),
        )
        self.assertEqual(values_by_label["Loans"], ("25", "2"))
        self.assertEqual(
            len({chunk["chunk_id"] for chunk in chunks}),
            len(chunks),
        )


if __name__ == "__main__":
    unittest.main()
