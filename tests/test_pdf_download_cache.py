"""A failed network read must never become a reusable PDF cache entry."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ingestion import pdf_parser


class PdfDownloadCacheTests(unittest.TestCase):
    def test_failed_download_leaves_no_cache_entry_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            response = mock.MagicMock()
            response.__enter__.return_value = response
            response.read.side_effect = ConnectionResetError("interrupted response")
            with (
                mock.patch.object(pdf_parser, "PDF_CACHE_DIR", root),
                mock.patch.object(pdf_parser.urllib.request, "urlopen", return_value=response),
                self.assertRaises(ConnectionResetError),
            ):
                pdf_parser.download_pdf("2606.00001", "")
            self.assertEqual(list(root.iterdir()), [])
            with (
                mock.patch.object(pdf_parser, "PDF_CACHE_DIR", root),
                mock.patch.object(pdf_parser.urllib.request, "urlopen", return_value=io.BytesIO(b"%PDF-1.7\ncomplete")),
            ):
                result = pdf_parser.download_pdf("2606.00001", "")
            self.assertEqual(result.read_bytes(), b"%PDF-1.7\ncomplete")
            self.assertEqual(list(root.iterdir()), [result])

    def test_does_not_publish_path_until_download_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final_path = root / "2606.00001.pdf"
            observed = []

            class Response(io.BytesIO):
                def read(self, size=-1):
                    observed.append(final_path.exists())
                    return super().read(size)

            with (
                mock.patch.object(pdf_parser, "PDF_CACHE_DIR", root),
                mock.patch.object(pdf_parser.urllib.request, "urlopen", return_value=Response(b"%PDF-1.7\ncomplete")),
            ):
                pdf_parser.download_pdf("2606.00001", "")
            self.assertTrue(observed)
            self.assertFalse(any(observed))
            self.assertEqual(final_path.read_bytes(), b"%PDF-1.7\ncomplete")

    def test_existing_empty_cache_entry_is_downloaded_again(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final_path = root / "2606.00001.pdf"
            final_path.touch()
            with (
                mock.patch.object(pdf_parser, "PDF_CACHE_DIR", root),
                mock.patch.object(pdf_parser.urllib.request, "urlopen", return_value=io.BytesIO(b"%PDF-1.7\ncomplete")) as download,
            ):
                result = pdf_parser.download_pdf("2606.00001", "")
            download.assert_called_once()
            self.assertEqual(result.read_bytes(), b"%PDF-1.7\ncomplete")

    def test_existing_complete_cache_entry_avoids_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final_path = root / "2606.00001.pdf"
            final_path.write_bytes(b"%PDF-1.7\ncached")
            with (
                mock.patch.object(pdf_parser, "PDF_CACHE_DIR", root),
                mock.patch.object(pdf_parser.urllib.request, "urlopen") as download,
            ):
                result = pdf_parser.download_pdf("2606.00001", "")
            self.assertEqual(result, final_path)
            download.assert_not_called()
