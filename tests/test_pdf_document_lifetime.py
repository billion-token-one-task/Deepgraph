"""Close native PDF resources even when a page cannot be decoded."""
import unittest
from pathlib import Path
from unittest import mock

from ingestion.pdf_parser import extract_text_pymupdf


class PdfDocumentLifetimeTests(unittest.TestCase):
    def test_closes_document_after_page_failure(self):
        page = mock.Mock()
        page.get_text.side_effect = RuntimeError("damaged page")
        document = mock.MagicMock()
        document.__iter__.return_value = iter([page])
        with mock.patch("fitz.open", return_value=document):
            self.assertEqual(extract_text_pymupdf(Path("damaged.pdf")), "")
        document.close.assert_called_once()

    def test_closes_document_after_success(self):
        first, second = mock.Mock(), mock.Mock()
        first.get_text.return_value = "first page"
        second.get_text.return_value = "second page"
        document = mock.MagicMock()
        document.__iter__.return_value = iter([first, second])
        with mock.patch("fitz.open", return_value=document):
            self.assertEqual(extract_text_pymupdf(Path("paper.pdf")), "first page\nsecond page")
        document.close.assert_called_once()

    def test_open_failure_still_returns_empty_text(self):
        with mock.patch("fitz.open", side_effect=RuntimeError("not a PDF")):
            self.assertEqual(extract_text_pymupdf(Path("invalid.pdf")), "")
