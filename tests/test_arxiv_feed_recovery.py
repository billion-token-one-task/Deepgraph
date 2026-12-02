"""A damaged API response must not discard otherwise usable arXiv papers."""

import io
import unittest
from unittest import mock

from ingestion import arxiv_client


VALID_ENTRY = """<entry><id>https://arxiv.org/abs/2601.12345v2</id>
<title>A useful paper</title><summary>A useful abstract</summary>
<published>2026-01-12T00:00:00Z</published><author><name>A. Author</name></author>
<link title="pdf" href="https://arxiv.org/pdf/2601.12345v2"/></entry>"""


def feed(*entries):
    return ('<feed xmlns="http://www.w3.org/2005/Atom">' + ''.join(entries) + '</feed>').encode()


class ArxivFeedRecoveryTests(unittest.TestCase):
    def test_truncated_xml_is_retried_with_the_existing_request_budget(self):
        with mock.patch.object(arxiv_client.urllib.request, "urlopen", side_effect=[
            io.BytesIO(b"<feed>"), io.BytesIO(feed(VALID_ENTRY)),
        ]) as request, mock.patch.object(arxiv_client.time, "sleep"):
            papers = arxiv_client.search_papers()
        self.assertEqual(request.call_count, 2)
        self.assertEqual([paper["id"] for paper in papers], ["2601.12345"])

    def test_unparseable_responses_stop_after_three_attempts(self):
        with mock.patch.object(arxiv_client.urllib.request, "urlopen", side_effect=[
            io.BytesIO(b"<feed>") for _ in range(3)
        ]) as request, mock.patch.object(arxiv_client.time, "sleep"):
            self.assertEqual(arxiv_client.search_papers(), [])
        self.assertEqual(request.call_count, 3)

    def test_incomplete_and_api_error_entries_do_not_discard_valid_neighbors(self):
        malformed = (
            "<entry/>",
            VALID_ENTRY.replace("<title>A useful paper</title>", ""),
            VALID_ENTRY.replace("<published>2026-01-12T00:00:00Z</published>", ""),
            VALID_ENTRY.replace("https://arxiv.org/abs/2601.12345v2", "http://arxiv.org/api/errors#bad_query"),
        )
        for entry in malformed:
            with self.subTest(entry=entry):
                with mock.patch.object(arxiv_client.urllib.request, "urlopen", return_value=io.BytesIO(feed(entry, VALID_ENTRY))):
                    papers = arxiv_client.search_papers()
                self.assertEqual([paper["id"] for paper in papers], ["2601.12345"])
                self.assertEqual(papers[0]["published_date"], "2026-01-12")

    def test_empty_optional_fields_are_normalized(self):
        entry = VALID_ENTRY.replace("<summary>A useful abstract</summary>", "<summary/>")
        entry = entry.replace("<name>A. Author</name>", "<name/>")
        with mock.patch.object(arxiv_client.urllib.request, "urlopen", return_value=io.BytesIO(feed(entry))):
            paper = arxiv_client.search_papers()[0]
        self.assertEqual(paper["abstract"], "")
        self.assertEqual(paper["authors"], [])
