"""Tests for GROBID TEI → plaintext."""
import unittest

from ingestion.grobid_tei import tei_xml_to_plaintext

SAMPLE_TEI = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader/>
  <text>
    <body>
      <div>
        <head n="1">Introduction</head>
        <p>We study neural networks for classification.</p>
        <p>Our model reaches 95.2% accuracy on ImageNet.</p>
      </div>
    </body>
  </text>
</TEI>
"""


class TestGrobidTei(unittest.TestCase):
    def test_extracts_paragraphs(self):
        text = tei_xml_to_plaintext(SAMPLE_TEI)
        self.assertIn("Introduction", text)
        self.assertIn("neural networks", text)
        self.assertIn("95.2%", text)

    def test_empty_on_garbage(self):
        self.assertEqual(tei_xml_to_plaintext("not xml"), "")


    def test_nested_list_paragraphs_are_not_duplicated(self):
        xml = '<TEI><text><body><list><item><p>First finding.</p><p>Second finding.</p></item></list></body></text></TEI>'
        self.assertEqual(tei_xml_to_plaintext(xml), "First finding.\n\nSecond finding.")

    def test_item_prefix_and_tail_are_preserved_once(self):
        xml = '<TEI><text><body><list><item>Context <p>Nested <hi>finding</hi>.</p> Conclusion.</item></list></body></text></TEI>'
        text = tei_xml_to_plaintext(xml)
        self.assertEqual(text.count("Nested finding."), 1)
        self.assertIn("Context", text)
        self.assertIn("Conclusion.", text)

    def test_nested_caption_paragraph_is_not_duplicated(self):
        xml = '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><figure><figDesc><p>Measured accuracy.</p></figDesc></figure></body></text></TEI>'
        self.assertEqual(tei_xml_to_plaintext(xml), "Measured accuracy.")


if __name__ == "__main__":
    unittest.main()
