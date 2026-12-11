import calendar
import csv
import logging
import re
import time
import xml.etree.ElementTree as ET

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests


logger = logging.getLogger(__name__)

API_URL = "https://export.arxiv.org/api/query"

ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}

CSV_FIELDS = [
    "id",
    "title",
    "abstract",
    "authors",
    "categories",
    "primary_category",
    "published",
    "updated",
    "url",
]

MAX_RESULTS_PER_QUERY = 9000


def clean_text(value):
    """Normalize whitespace in metadata fields."""
    return " ".join((value or "").split())


def parse_entry(entry):
    """Extract relevant metadata from one Atom entry."""

    paper_url = entry.findtext(
        "atom:id",
        default="",
        namespaces=ATOM_NS,
    )

    paper_id = paper_url.rstrip("/").split("/")[-1]
    paper_id = re.sub(r"v\d+$", "", paper_id)

    title = clean_text(
        entry.findtext("atom:title", default="", namespaces=ATOM_NS)
    )

    abstract = clean_text(
        entry.findtext("atom:summary", default="", namespaces=ATOM_NS)
    )

    authors = [
        clean_text(
            author.findtext(
                "atom:name",
                default="",
                namespaces=ATOM_NS,
            )
        )
        for author in entry.findall("atom:author", ATOM_NS)
    ]

    categories = sorted({
        category.attrib["term"]
        for category in entry.findall("atom:category", ATOM_NS)
        if category.attrib.get("term")
    })

    primary = entry.find("arxiv:primary_category", ATOM_NS)

    primary_category = (
        primary.attrib.get("term", "")
        if primary is not None
        else ""
    )

    published = entry.findtext(
        "atom:published",
        default="",
        namespaces=ATOM_NS,
    )

    updated = entry.findtext(
        "atom:updated",
        default="",
        namespaces=ATOM_NS,
    )

    return {
        "id": paper_id,
        "title": title,
        "abstract": abstract,
        "authors": " | ".join(authors),
        "categories": " ".join(categories),
        "primary_category": primary_category,
        "published": published,
        "updated": updated,
        "url": f"https://arxiv.org/abs/{paper_id}",
    }


def parse_feed(xml_content):
    """Parse an arXiv Atom feed."""

    root = ET.fromstring(xml_content)

    entries = root.findall("atom:entry", ATOM_NS)

    papers = [parse_entry(entry) for entry in entries]

    total = root.findtext(
        "opensearch:totalResults",
        default="0",
        namespaces=ATOM_NS,
    )

    return papers, int(total)


def build_search_query(categories, start_date=None, end_date=None):
    """Build a category query, optionally restricted to a date range."""

    if not categories:
        raise ValueError("At least one category is required.")

    category_query = "(" + " OR ".join(
        f"cat:{category}" for category in categories
    ) + ")"

    if start_date is None and end_date is None:
        return category_query

    if start_date is None or end_date is None:
        raise ValueError("Both start_date and end_date are required.")

    if start_date > end_date:
        raise ValueError("start_date cannot be after end_date.")

    date_query = (
        f"submittedDate:[{start_date:%Y%m%d}0000 "
        f"TO {end_date:%Y%m%d}2359]"
    )

    return f"{category_query} AND {date_query}"


def iter_month_ranges(end_date=None, earliest_date=date(2007, 1, 1)):
    """
    Yield one-day submission date ranges, newest first.

    Smaller date partitions avoid large arXiv API result offsets.
    """

    if end_date is None:
        end_date = datetime.now(timezone.utc).date()

    current = end_date

    while current >= earliest_date:
        yield current, current
        current -= timedelta(days=1)


def fetch_page(session, search_query, start, page_size, timeout):
    """Fetch one API page, retrying temporary failures."""

    params = {
        "search_query": search_query,
        "start": start,
        "max_results": page_size,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }

    for attempt in range(5):
        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=timeout,
            )

            response.raise_for_status()

            return parse_feed(response.content)

        except (requests.RequestException, ET.ParseError) as exc:
            if attempt == 4:
                raise RuntimeError(
                    f"Unable to retrieve arXiv results at offset {start}."
                ) from exc

            wait_time = min(15 * (attempt + 1), 60)

            logger.warning(
                "Request failed at offset %s: %s. Retrying in %s seconds.",
                start,
                exc,
                wait_time,
            )

            time.sleep(wait_time)


def load_existing_papers(output_path):
    """Load a previous checkpoint, if one exists."""

    if not output_path.exists():
        return []

    with output_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(
                "Existing CSV has an unexpected schema. "
                "Use --fresh to start a new download."
            )

        papers = [
            row for row in reader
            if row.get("id")
        ]

    return papers


def save_checkpoint(output_path, papers):
    """Atomically save all collected records."""

    temporary_path = output_path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(papers)

    temporary_path.replace(output_path)


def download_metadata(
    output_path,
    categories,
    max_samples=20000,
    page_size=500,
    delay=3,
    timeout=60,
    earliest_date=date(2007, 1, 1),
):
    """Download a bounded, resumable arXiv metadata dataset."""

    if max_samples <= 0:
        raise ValueError("max_samples must be positive.")

    if not 1 <= page_size <= 2000:
        raise ValueError("page_size must be between 1 and 2000.")

    if delay < 3:
        raise ValueError("Use a delay of at least 3 seconds.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_papers = load_existing_papers(output_path)

    seen_ids = {
        paper["id"] for paper in all_papers
    }

    logger.info("Starting arXiv metadata download.")
    logger.info("Categories: %s", ", ".join(categories))
    logger.info("Maximum records: %s", max_samples)
    logger.info("Existing checkpoint records: %s", len(all_papers))

    if len(all_papers) >= max_samples:
        logger.info("Dataset already meets the requested limit.")
        return all_papers[:max_samples]

    session = requests.Session()

    session.headers.update({
        "User-Agent": "ArxivMultiLabelClassifier/1.0 (research project)"
    })

    try:
        date_ranges = iter_month_ranges(
            earliest_date=earliest_date,
        )

        for month_start, month_end in date_ranges:

            if len(all_papers) >= max_samples:
                break

            search_query = build_search_query(
                categories,
                month_start,
                month_end,
            )

            offset = 0

            logger.info(
                "Searching submission dates: %s to %s",
                month_start,
                month_end,
            )

            while len(all_papers) < max_samples:

                remaining = max_samples - len(all_papers)

                current_page_size = min(
                    page_size,
                    remaining,
                )

                if offset + current_page_size > MAX_RESULTS_PER_QUERY:
                    raise RuntimeError(
                        "Monthly query exceeded the API result limit. "
                        "Use smaller date ranges."
                    )

                papers, total = fetch_page(
                    session=session,
                    search_query=search_query,
                    start=offset,
                    page_size=current_page_size,
                    timeout=timeout,
                )

                logger.info(
                    "Monthly query reports %s matching papers.",
                    total,
                )

                if not papers:
                    break

                newly_added = 0

                for paper in papers:

                    paper_id = paper["id"]

                    if not paper_id or paper_id in seen_ids:
                        continue

                    if not paper["title"] or not paper["abstract"]:
                        continue

                    seen_ids.add(paper_id)
                    all_papers.append(paper)
                    newly_added += 1

                # Save after every successful page.
                save_checkpoint(output_path, all_papers)

                logger.info(
                    "Collected %s / %s papers (+%s this page).",
                    len(all_papers),
                    max_samples,
                    newly_added,
                )

                offset += len(papers)

                if len(papers) < current_page_size:
                    break

                if offset >= MAX_RESULTS_PER_QUERY:
                    break

                time.sleep(delay)

            if len(all_papers) < max_samples:
                time.sleep(delay)

    finally:
        session.close()

    if not all_papers:
        raise RuntimeError(
            "No valid papers were retrieved. Check API connectivity."
        )

    save_checkpoint(output_path, all_papers)

    logger.info("Download completed.")
    logger.info("Unique papers saved: %s", len(all_papers))
    logger.info("Dataset saved to: %s", output_path)

    return all_papers[:max_samples]