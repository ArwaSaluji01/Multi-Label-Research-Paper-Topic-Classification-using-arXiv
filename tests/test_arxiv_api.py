import xml.etree.ElementTree as ET

from datetime import date

import pytest

from arxiv_classifier.data.arxiv_api import (
    build_search_query,
    clean_text,
    iter_month_ranges,
    parse_entry,
)

SAMPLE_ENTRY = """
<entry xmlns="http://www.w3.org/2005/Atom"
       xmlns:arxiv="http://arxiv.org/schemas/atom">

    <id>http://arxiv.org/abs/2301.00001v2</id>

    <title>
        Multi Label Classification
    </title>

    <summary>
        This is a sample research paper abstract.
    </summary>

    <author>
        <name>Author One</name>
    </author>

    <author>
        <name>Author Two</name>
    </author>

    <category term="cs.AI" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>

    <arxiv:primary_category term="cs.AI"/>

    <published>2023-01-01T00:00:00Z</published>
    <updated>2023-02-01T00:00:00Z</updated>

</entry>
"""


def test_clean_text():
    assert clean_text("  Hello   World  ") == "Hello World"


def test_build_search_query():
    query = build_search_query(["cs.AI", "cs.LG"])

    assert query == "(cat:cs.AI OR cat:cs.LG)"


def test_build_search_query_with_date_range():
    query = build_search_query(
        ["cs.AI", "cs.LG"],
        date(2026, 12, 1),
        date(2026, 12, 11),
    )

    assert query == (
        "(cat:cs.AI OR cat:cs.LG) AND "
        "submittedDate:[202612010000 TO 202612112359]"
    )


def test_build_search_query_rejects_empty_categories():
    with pytest.raises(ValueError):
        build_search_query([])


def test_build_search_query_requires_both_dates():
    with pytest.raises(ValueError):
        build_search_query(
            ["cs.AI"],
            date(2026, 12, 1),
            None,
        )


def test_build_search_query_rejects_invalid_date_order():
    with pytest.raises(ValueError):
        build_search_query(
            ["cs.AI"],
            date(2026, 12, 11),
            date(2026, 12, 1),
        )


def test_iter_month_ranges():
    ranges = list(
        iter_month_ranges(
            end_date=date(2026, 2, 3),
            earliest_date=date(2026, 2, 1),
        )
    )

    assert ranges == [
        (date(2026, 2, 3), date(2026, 2, 3)),
        (date(2026, 2, 2), date(2026, 2, 2)),
        (date(2026, 2, 1), date(2026, 2, 1)),
    ]


def test_parse_entry():
    entry = ET.fromstring(SAMPLE_ENTRY)

    paper = parse_entry(entry)

    assert paper["id"] == "2301.00001"
    assert paper["title"] == "Multi Label Classification"
    assert paper["abstract"] == (
        "This is a sample research paper abstract."
    )
    assert paper["categories"] == "cs.AI cs.LG"
    assert paper["primary_category"] == "cs.AI"
    assert paper["authors"] == "Author One | Author Two"