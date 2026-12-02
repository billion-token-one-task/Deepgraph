"""Tests for main-body/appendix splitting in PDF text extraction."""
import unittest

from ingestion.pdf_parser import MAX_MAIN_TEXT_CHARS, split_main_and_appendix_text


class TestPdfParserSplit(unittest.TestCase):
    def test_splits_on_appendix_heading(self):
        text = "Introduction\nCore method details.\nAppendix\nAblation tables and implementation details."
        main_text, appendix_text = split_main_and_appendix_text(text)
        self.assertIn("Core method details.", main_text)
        self.assertTrue(appendix_text.startswith("Appendix"))
        self.assertIn("Ablation tables", appendix_text)

    def test_overflow_moves_to_appendix_when_no_heading(self):
        text = ("A" * (MAX_MAIN_TEXT_CHARS + 50)).strip()
        main_text, appendix_text = split_main_and_appendix_text(text)
        self.assertEqual(len(main_text), MAX_MAIN_TEXT_CHARS)
        self.assertEqual(len(appendix_text), 50)


    def test_preserves_appendix_boundary_with_crlf_and_mixed_newlines(self):
        for separator in ("\r\n", "\r", "\n", "\u2028"):
            with self.subTest(separator=repr(separator)):
                text = separator.join(("Introduction", "Background", "Experimental setup", "Core method details.", "Appendix", "Ablation tables."))
                main_text, appendix_text = split_main_and_appendix_text(text)
                self.assertEqual(main_text, separator.join(("Introduction", "Background", "Experimental setup", "Core method details.")))
                self.assertEqual(appendix_text, separator.join(("Appendix", "Ablation tables.")))

    def test_preserves_appendix_boundary_with_mixed_newlines(self):
        main_text, appendix_text = split_main_and_appendix_text(
            "Introduction\r\nCore method details.\nAppendix\r\nAblation tables."
        )
        self.assertEqual(main_text, "Introduction\r\nCore method details.")
        self.assertEqual(appendix_text, "Appendix\r\nAblation tables.")


if __name__ == "__main__":
    unittest.main()
