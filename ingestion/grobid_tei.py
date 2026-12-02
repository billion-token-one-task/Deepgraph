"""Parse GROBID TEI XML into plain text for downstream LLM extraction."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

# TEI P5 namespace used by GROBID
_TEI_NS = "http://www.tei-c.org/ns/1.0"


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def tei_xml_to_plaintext(tei_xml: str | bytes) -> str:
    """
    Extract readable body text from GROBID processFulltextDocument TEI XML.
    Preserves paragraph / heading breaks where possible.
    """
    if isinstance(tei_xml, bytes):
        data = tei_xml
    else:
        data = tei_xml.encode("utf-8")
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return ""

    body = root.find(f".//{{{_TEI_NS}}}body")
    if body is None:
        for el in root.iter():
            if _local_tag(el.tag) == "body":
                body = el
                break
    if body is None:
        return ""

    # Prefer block elements; avoid standalone <formula> (usually inside <p> and would duplicate)
    block_tags = frozenset({"p", "head", "figDesc", "item"})
    parts: list[str] = []

    def block_text(el: ET.Element) -> str:
        chunks = [el.text or ""]
        for child in el:
            text = block_text(child)
            if _local_tag(child.tag) in block_tags:
                text = "\n\n" + text.strip() + "\n\n"
            chunks.extend((text, child.tail or ""))
        return "".join(chunks)

    pending = [body]
    while pending:
        el = pending.pop()
        if _local_tag(el.tag) in block_tags:
            # An item's paragraphs and a caption's nested blocks already belong
            # to this text; do not emit those descendants a second time.
            text = re.sub(r"\n[ \t\r\n]*\n", "\n\n", block_text(el)).strip()
            if text:
                parts.append(text)
        else:
            pending.extend(reversed(list(el)))

    if parts:
        return "\n\n".join(parts)

    # Fallback: all text under body (single block)
    raw = "".join(body.itertext())
    return " ".join(raw.split()).strip()
