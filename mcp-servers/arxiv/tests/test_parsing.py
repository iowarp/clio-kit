"""arXiv Atom parsing, query building, BibTeX and Retry-After bounds on real inputs."""

import xml.etree.ElementTree as ET

import pytest

from arxiv_mcp.capabilities.arxiv_base import (
    _parse_retry_after,
    field_query,
    generate_bibtex,
    parse_arxiv_entry,
)

ENTRY = """
<entry xmlns="http://www.w3.org/2005/Atom">
    <id>http://arxiv.org/abs/1706.03762v5</id>
    <title>Attention Is All You Need</title>
    <summary>  The dominant sequence transduction models are based on complex recurrent
    or convolutional neural networks.  </summary>
    <published>2017-06-12T17:57:34Z</published>
    <updated>2017-12-06T03:30:32Z</updated>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <author><name>Niki Parmar</name></author>
    <category term="cs.CL" />
    <category term="cs.LG" />
    <link href="http://arxiv.org/abs/1706.03762v5" rel="alternate" type="text/html" />
    <link href="http://arxiv.org/pdf/1706.03762v5" rel="related" type="application/pdf" />
</entry>
"""


def test_atom_entry_parses_to_bibtex():
    paper = parse_arxiv_entry(ET.fromstring(ENTRY))

    assert paper["id"] == "http://arxiv.org/abs/1706.03762v5"
    assert paper["title"] == "Attention Is All You Need"
    assert paper["summary"].startswith("The dominant sequence")
    assert paper["published"] == "2017-06-12T17:57:34Z"
    assert paper["updated"] == "2017-12-06T03:30:32Z"
    assert paper["authors"] == ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"]
    assert paper["categories"] == ["cs.CL", "cs.LG"]
    assert [link["type"] for link in paper["links"]] == ["text/html", "application/pdf"]

    bibtex = generate_bibtex(paper)
    assert "@article{1706.03762v5," in bibtex
    assert "author = {Ashish Vaswani and Noam Shazeer and Niki Parmar}" in bibtex
    assert "year = {2017}" in bibtex
    assert "eprint = {1706.03762}," in bibtex
    assert "primaryClass = {cs.CL}" in bibtex


def test_old_style_identifier_bibtex():
    bibtex = generate_bibtex({"id": "http://arxiv.org/abs/hep-th/9901001v3"})
    assert "@article{hep-th/9901001v3," in bibtex
    assert "eprint = {hep-th/9901001}," in bibtex


@pytest.mark.parametrize(
    ("field", "text", "expected"),
    [
        (
            "ti",
            "Attention Is All You Need",
            "(ti:Attention AND ti:All AND ti:You AND ti:Need)",
        ),
        ("abs", "burst buffer I/O", "(abs:burst AND abs:buffer AND abs:I/O)"),
        ("au", "An", "au:An"),
        (
            "ti",
            '"vision transformer" pruning',
            '(ti:"vision transformer" AND ti:pruning)',
        ),
    ],
)
def test_field_query_scopes_every_word(field, text, expected):
    assert field_query(field, text) == expected


def test_untrusted_retry_after_never_yields_a_non_finite_or_negative_delay():
    for value in (
        "inf",
        "Infinity",
        "-inf",
        "nan",
        "banana",
        "",
        "Wed, 21 Oct 2026 07:28:00 GMT",
    ):
        assert _parse_retry_after(value) is None
    assert _parse_retry_after("-5") == 0.0
    assert _parse_retry_after("3") == 3.0
