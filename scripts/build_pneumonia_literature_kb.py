"""Build a pneumonia imaging literature corpus for local RAG.

The script intentionally stores article metadata, abstracts, and open-access
links. It does not bulk-download publisher PDFs or copyrighted full text.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_EUROPE_PMC_QUERIES = [
    '(pneumonia OR "pulmonary infection") AND ("chest x-ray" OR "chest radiograph" OR radiograph OR CXR) '
    'AND ("deep learning" OR "machine learning" OR "artificial intelligence" OR detection OR segmentation '
    'OR "computer aided diagnosis") HAS_ABSTRACT:y',
    '(pneumonia OR "COVID-19 pneumonia") AND ("computed tomography" OR "chest CT" OR CT) '
    'AND ("deep learning" OR detection OR segmentation OR classification) HAS_ABSTRACT:y',
    'pneumonia AND (radiology OR imaging OR "medical image") AND ("object detection" OR localization '
    'OR segmentation OR classification) HAS_ABSTRACT:y',
    '("pneumonia detection" OR "pneumonia diagnosis") AND ("chest x-ray" OR CXR OR radiograph OR CT) HAS_ABSTRACT:y',
]

DEFAULT_ARXIV_QUERIES = [
    'all:"pneumonia detection" AND (all:"chest x-ray" OR all:CXR OR all:radiograph)',
    'all:pneumonia AND all:"deep learning" AND (all:"chest x-ray" OR all:"chest radiograph" OR all:CT)',
    'all:pneumonia AND (all:segmentation OR all:localization OR all:"object detection") AND all:imaging',
]

DEFAULT_OPENALEX_SEARCHES = [
    'pneumonia detection chest x-ray deep learning',
    'pneumonia diagnosis chest radiograph artificial intelligence',
    'pneumonia segmentation chest x-ray localization',
    'covid-19 pneumonia chest CT deep learning detection',
    'pneumonia medical image classification convolutional neural network',
    '肺炎 检测 胸片 深度学习',
    '肺炎 影像 诊断 人工智能',
    '肺炎 CT 检测 深度学习 中国',
]

DEFAULT_CROSSREF_QUERIES = [
    'pneumonia detection chest x-ray deep learning',
    'pneumonia diagnosis chest radiograph artificial intelligence',
    'pneumonia segmentation chest x-ray localization',
    'covid-19 pneumonia chest CT deep learning detection',
    '肺炎 检测 胸片 深度学习',
    '肺炎 影像 诊断 人工智能',
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PNEUMONIA_TERMS = [
    "pneumonia",
    "pneumonic",
    "pulmonary infection",
    "lung infection",
    "covid-19 pneumonia",
    "viral pneumonia",
    "bacterial pneumonia",
    "肺炎",
    "新冠肺炎",
    "病毒性肺炎",
    "细菌性肺炎",
]

IMAGING_TERMS = [
    "chest x-ray",
    "chest xray",
    "chest radiograph",
    "radiograph",
    "radiography",
    "cxr",
    "x-ray",
    "xray",
    "computed tomography",
    "chest ct",
    " ct ",
    "radiology",
    "medical image",
    "imaging",
    "胸片",
    "胸部x线",
    "胸部 x 线",
    "胸部x光",
    "胸部 x 光",
    "胸部ct",
    "医学影像",
    "影像",
    "放射",
]

DETECTION_TERMS = [
    "deep learning",
    "machine learning",
    "artificial intelligence",
    "neural network",
    "convolutional",
    "transformer",
    "computer-aided",
    "computer aided",
    "detection",
    "diagnosis",
    "classification",
    "segmentation",
    "localization",
    "localisation",
    "screening",
    "prediction",
    "model",
    "algorithm",
    "深度学习",
    "机器学习",
    "人工智能",
    "检测",
    "诊断",
    "分类",
    "分割",
    "定位",
    "筛查",
    "模型",
    "算法",
]


@dataclass
class LiteratureRecord:
    record_id: str
    source: str
    title: str
    abstract: str
    year: str = ""
    journal: str = ""
    authors: str = ""
    doi: str = ""
    pmid: str = ""
    pmcid: str = ""
    arxiv_id: str = ""
    source_url: str = ""
    full_text_url: str = ""
    is_open_access: bool = False
    license: str = ""
    query: str = ""
    retrieved_at: str = ""

    def dedupe_key(self) -> str:
        for value in (self.doi, self.pmid, self.pmcid, self.arxiv_id):
            clean = normalize_key(value)
            if clean:
                return clean
        return normalize_key(self.title)


def has_any(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def is_relevant_pneumonia_imaging_record(title: str, abstract: str) -> bool:
    text = f" {title} {abstract} ".lower()
    if not has_any(text, PNEUMONIA_TERMS):
        return False
    if not has_any(text, IMAGING_TERMS):
        return False
    if not has_any(text, DETECTION_TERMS):
        return False
    return True


def parse_args() -> argparse.Namespace:
    default_out = PROJECT_ROOT / "knowledge" / f"pneumonia_literature_kb_{datetime.now():%Y%m%d}"
    parser = argparse.ArgumentParser(description="Collect pneumonia imaging literature metadata and abstracts for RAG.")
    parser.add_argument("--out-dir", default=str(default_out), help="Output corpus directory.")
    parser.add_argument("--target-records", type=int, default=1200, help="Minimum target record count.")
    parser.add_argument("--europepmc-page-size", type=int, default=100, help="Europe PMC page size.")
    parser.add_argument("--arxiv-max-results", type=int, default=200, help="Max arXiv records to add.")
    parser.add_argument("--openalex-max-results", type=int, default=1000, help="Max OpenAlex records to add.")
    parser.add_argument("--crossref-max-results", type=int, default=600, help="Max Crossref records to add.")
    parser.add_argument("--timeout-sec", type=int, default=40)
    parser.add_argument("--sleep-sec", type=float, default=0.25)
    parser.add_argument("--min-abstract-chars", type=int, default=120)
    parser.add_argument("--no-arxiv", action="store_true", help="Skip arXiv metadata.")
    parser.add_argument("--no-openalex", action="store_true", help="Skip OpenAlex metadata.")
    parser.add_argument("--no-crossref", action="store_true", help="Skip Crossref metadata.")
    parser.add_argument("--query-file", default="", help="Optional UTF-8 file with one Europe PMC query per line.")
    parser.add_argument(
        "--seed-records",
        default="",
        help="Optional existing literature_records.jsonl or corpus directory to merge before collecting new records.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def normalize_key(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def strip_markup(text: str) -> str:
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def request_json(url: str, params: dict[str, Any], timeout: int) -> dict[str, Any]:
    query = urllib.parse.urlencode(params, doseq=True)
    request = urllib.request.Request(
        f"{url}?{query}",
        headers={
            "User-Agent": "biyesheji-pneumonia-kb-builder/1.0 (local academic RAG corpus)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read().decode("utf-8", errors="replace")
    return json.loads(payload)


def request_text(url: str, params: dict[str, Any], timeout: int) -> str:
    query = urllib.parse.urlencode(params, doseq=True)
    request = urllib.request.Request(
        f"{url}?{query}",
        headers={"User-Agent": "biyesheji-pneumonia-kb-builder/1.0 (local academic RAG corpus)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def safe_request_json(url: str, params: dict[str, Any], timeout: int, attempts: int = 3) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return request_json(url, params, timeout)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(min(2 * attempt, 6))
    raise RuntimeError(f"Request failed after {attempts} attempts: {last_error}") from last_error


def safe_request_text(url: str, params: dict[str, Any], timeout: int, attempts: int = 3) -> str:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return request_text(url, params, timeout)
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(min(2 * attempt, 6))
    raise RuntimeError(f"Request failed after {attempts} attempts: {last_error}") from last_error


def load_queries(query_file: str) -> list[str]:
    if not query_file:
        return list(DEFAULT_EUROPE_PMC_QUERIES)
    path = Path(query_file)
    queries = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [query for query in queries if query and not query.startswith("#")]


def first_url(full_text_url_list: Any) -> str:
    if not isinstance(full_text_url_list, dict):
        return ""
    entries = full_text_url_list.get("fullTextUrl")
    if not entries:
        return ""
    if isinstance(entries, dict):
        entries = [entries]
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        url = str(entry.get("url", "")).strip()
        if url:
            return url
    return ""


def first_nonempty(values: Iterable[str]) -> str:
    for value in values:
        clean = str(value or "").strip()
        if clean:
            return clean
    return ""


def normalize_lang(value: Any) -> str:
    if isinstance(value, list):
        return ",".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "").strip()


def resolve_seed_records_path(seed_records: str) -> Path | None:
    if not seed_records:
        return None
    path = Path(seed_records)
    if path.is_dir():
        candidate = path / "literature_records.jsonl"
        return candidate if candidate.exists() else None
    return path if path.exists() else None


def load_seed_records(seed_records: str) -> list[LiteratureRecord]:
    path = resolve_seed_records_path(seed_records)
    if path is None:
        return []
    records: list[LiteratureRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        title = strip_markup(payload.get("title", ""))
        abstract = strip_markup(payload.get("abstract", ""))
        if not title or not abstract:
            continue
        records.append(
            LiteratureRecord(
                record_id=str(payload.get("record_id", f"seed:{title[:80]}")).strip(),
                source=str(payload.get("source", "seed")).strip(),
                title=title,
                abstract=abstract,
                year=str(payload.get("year", "")).strip(),
                journal=str(payload.get("journal", "")).strip(),
                authors=str(payload.get("authors", "")).strip(),
                doi=str(payload.get("doi", "")).strip(),
                pmid=str(payload.get("pmid", "")).strip(),
                pmcid=str(payload.get("pmcid", "")).strip(),
                arxiv_id=str(payload.get("arxiv_id", "")).strip(),
                source_url=str(payload.get("source_url", "")).strip(),
                full_text_url=str(payload.get("full_text_url", "")).strip(),
                is_open_access=bool(payload.get("is_open_access", False)),
                license=str(payload.get("license", "")).strip(),
                query=str(payload.get("query", "seed_records")).strip(),
                retrieved_at=str(payload.get("retrieved_at", "")).strip(),
            )
        )
    return records


def europe_pmc_record(item: dict[str, Any], query: str, retrieved_at: str, min_abstract_chars: int) -> LiteratureRecord | None:
    title = strip_markup(item.get("title", ""))
    abstract = strip_markup(item.get("abstractText", ""))
    if len(abstract) < min_abstract_chars or not title:
        return None
    if not is_relevant_pneumonia_imaging_record(title, abstract):
        return None
    source = str(item.get("source", "Europe PMC")).strip() or "Europe PMC"
    article_id = str(item.get("id", "")).strip()
    pmid = str(item.get("pmid", "") or (article_id if source.upper() == "MED" else "")).strip()
    pmcid = str(item.get("pmcid", "")).strip()
    doi = str(item.get("doi", "")).strip()
    record_id = f"europepmc:{source}:{article_id or doi or pmid or title[:80]}"
    authors = str(item.get("authorString", "")).strip()
    journal = str(item.get("journalTitle", "") or item.get("bookOrReportDetails", "")).strip()
    year = str(item.get("pubYear", "") or item.get("firstPublicationDate", "")[:4]).strip()
    source_url = f"https://europepmc.org/article/{source}/{article_id}" if article_id else ""
    return LiteratureRecord(
        record_id=record_id,
        source=f"Europe PMC/{source}",
        title=title,
        abstract=abstract,
        year=year,
        journal=journal,
        authors=authors,
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        source_url=source_url,
        full_text_url=first_url(item.get("fullTextUrlList")),
        is_open_access=str(item.get("isOpenAccess", "")).upper() == "Y",
        license=str(item.get("license", "")).strip(),
        query=query,
        retrieved_at=retrieved_at,
    )


def collect_europe_pmc(args: argparse.Namespace, queries: list[str]) -> tuple[list[LiteratureRecord], list[str]]:
    endpoint = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    records: list[LiteratureRecord] = []
    logs: list[str] = []
    seen: set[str] = set()
    per_query_target = max(args.target_records // max(len(queries), 1) + args.europepmc_page_size, args.europepmc_page_size)
    retrieved_at = datetime.now(timezone.utc).isoformat()

    for query in queries:
        if len(records) >= args.target_records:
            break
        cursor = "*"
        query_count = 0
        hit_count = "unknown"
        while len(records) < args.target_records and query_count < per_query_target:
            params = {
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": args.europepmc_page_size,
                "cursorMark": cursor,
            }
            data = safe_request_json(endpoint, params, args.timeout_sec)
            hit_count = str(data.get("hitCount", hit_count))
            results = data.get("resultList", {}).get("result", [])
            if not isinstance(results, list) or not results:
                break
            added = 0
            for item in results:
                if not isinstance(item, dict):
                    continue
                record = europe_pmc_record(item, query, retrieved_at, args.min_abstract_chars)
                if record is None:
                    continue
                key = record.dedupe_key()
                if not key or key in seen:
                    continue
                seen.add(key)
                records.append(record)
                added += 1
                query_count += 1
                if len(records) >= args.target_records:
                    break
            next_cursor = str(data.get("nextCursorMark", ""))
            logs.append(f"Europe PMC query added={added}, total_for_query={query_count}, hit_count={hit_count}: {query}")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
            time.sleep(args.sleep_sec)
    return records, logs


def parse_arxiv_feed(xml_text: str, query: str, retrieved_at: str, min_abstract_chars: int) -> list[LiteratureRecord]:
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    records: list[LiteratureRecord] = []
    for entry in root.findall("atom:entry", ns):
        title = strip_markup(entry.findtext("atom:title", default="", namespaces=ns))
        abstract = strip_markup(entry.findtext("atom:summary", default="", namespaces=ns))
        if len(abstract) < min_abstract_chars or not title:
            continue
        if not is_relevant_pneumonia_imaging_record(title, abstract):
            continue
        arxiv_url = strip_markup(entry.findtext("atom:id", default="", namespaces=ns))
        arxiv_id = arxiv_url.rstrip("/").split("/")[-1] if arxiv_url else ""
        authors = []
        for author in entry.findall("atom:author", ns):
            name = strip_markup(author.findtext("atom:name", default="", namespaces=ns))
            if name:
                authors.append(name)
        published = strip_markup(entry.findtext("atom:published", default="", namespaces=ns))
        pdf_url = ""
        for link in entry.findall("atom:link", ns):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", "")
                break
        records.append(
            LiteratureRecord(
                record_id=f"arxiv:{arxiv_id or title[:80]}",
                source="arXiv",
                title=title,
                abstract=abstract,
                year=published[:4],
                journal="arXiv preprint",
                authors=", ".join(authors),
                arxiv_id=arxiv_id,
                source_url=arxiv_url,
                full_text_url=pdf_url,
                is_open_access=True,
                license="arXiv preprint metadata/abstract; check paper license before full-text redistribution",
                query=query,
                retrieved_at=retrieved_at,
            )
        )
    return records


def collect_arxiv(args: argparse.Namespace, existing_keys: set[str]) -> tuple[list[LiteratureRecord], list[str]]:
    endpoint = "https://export.arxiv.org/api/query"
    records: list[LiteratureRecord] = []
    logs: list[str] = []
    retrieved_at = datetime.now(timezone.utc).isoformat()
    if args.no_arxiv or args.arxiv_max_results <= 0:
        return records, logs
    per_query = max(1, args.arxiv_max_results // len(DEFAULT_ARXIV_QUERIES))
    for query in DEFAULT_ARXIV_QUERIES:
        params = {
            "search_query": query,
            "start": 0,
            "max_results": per_query,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        try:
            xml_text = safe_request_text(endpoint, params, args.timeout_sec)
        except Exception as exc:
            logs.append(f"arXiv query error: {query} | {exc}")
            continue
        added = 0
        for record in parse_arxiv_feed(xml_text, query, retrieved_at, args.min_abstract_chars):
            key = record.dedupe_key()
            if not key or key in existing_keys:
                continue
            existing_keys.add(key)
            records.append(record)
            added += 1
            if len(records) >= args.arxiv_max_results:
                break
        logs.append(f"arXiv query added={added}: {query}")
        time.sleep(max(args.sleep_sec, 1.0))
    return records, logs


def inverted_index_to_text(index: Any) -> str:
    if not isinstance(index, dict):
        return ""
    positions: list[tuple[int, str]] = []
    for word, word_positions in index.items():
        if not isinstance(word_positions, list):
            continue
        for position in word_positions:
            try:
                positions.append((int(position), str(word)))
            except (TypeError, ValueError):
                continue
    return strip_markup(" ".join(word for _, word in sorted(positions)))


def collect_openalex(args: argparse.Namespace, existing_keys: set[str]) -> tuple[list[LiteratureRecord], list[str]]:
    endpoint = "https://api.openalex.org/works"
    records: list[LiteratureRecord] = []
    logs: list[str] = []
    if args.no_openalex or args.openalex_max_results <= 0:
        return records, logs
    per_query = max(1, args.openalex_max_results // len(DEFAULT_OPENALEX_SEARCHES))
    retrieved_at = datetime.now(timezone.utc).isoformat()
    for search in DEFAULT_OPENALEX_SEARCHES:
        if len(records) >= args.openalex_max_results:
            break
        cursor = "*"
        query_count = 0
        while len(records) < args.openalex_max_results and query_count < per_query:
            try:
                data = safe_request_json(
                    endpoint,
                    {
                        "search": search,
                        "per-page": min(200, max(25, per_query - query_count)),
                        "cursor": cursor,
                        "mailto": "local@example.com",
                    },
                    args.timeout_sec,
                )
            except Exception as exc:
                logs.append(f"OpenAlex query error after total_for_query={query_count}: {search} | {exc}")
                break
            results = data.get("results", [])
            if not isinstance(results, list) or not results:
                break
            added = 0
            for item in results:
                if not isinstance(item, dict):
                    continue
                title = strip_markup(item.get("display_name", ""))
                abstract = inverted_index_to_text(item.get("abstract_inverted_index"))
                if len(abstract) < args.min_abstract_chars or not title:
                    continue
                if not is_relevant_pneumonia_imaging_record(title, abstract):
                    continue
                doi = str(item.get("doi", "")).replace("https://doi.org/", "").strip()
                ids = item.get("ids") if isinstance(item.get("ids"), dict) else {}
                pmid = str(ids.get("pmid", "")).replace("https://pubmed.ncbi.nlm.nih.gov/", "").strip()
                pmcid = str(ids.get("pmcid", "")).replace("https://www.ncbi.nlm.nih.gov/pmc/articles/", "").strip("/")
                key = first_nonempty([doi, pmid, pmcid, title.lower()])
                if not key or normalize_key(key) in existing_keys:
                    continue
                existing_keys.add(normalize_key(key))
                primary_location = item.get("primary_location") if isinstance(item.get("primary_location"), dict) else {}
                source = primary_location.get("source") if isinstance(primary_location.get("source"), dict) else {}
                open_access = item.get("open_access") if isinstance(item.get("open_access"), dict) else {}
                authorships = item.get("authorships") if isinstance(item.get("authorships"), list) else []
                authors = []
                for authorship in authorships[:12]:
                    author = authorship.get("author") if isinstance(authorship, dict) else {}
                    if isinstance(author, dict) and author.get("display_name"):
                        authors.append(str(author["display_name"]))
                record = LiteratureRecord(
                    record_id=f"openalex:{str(item.get('id', title[:80])).strip()}",
                    source="OpenAlex",
                    title=title,
                    abstract=abstract,
                    year=str(item.get("publication_year", "")).strip(),
                    journal=str(source.get("display_name", "")).strip() if isinstance(source, dict) else "",
                    authors=", ".join(authors),
                    doi=doi,
                    pmid=pmid,
                    pmcid=pmcid,
                    source_url=str(item.get("id", "")).strip(),
                    full_text_url=str(primary_location.get("landing_page_url", "") or primary_location.get("pdf_url", "")).strip(),
                    is_open_access=bool(open_access.get("is_oa", False)) if isinstance(open_access, dict) else False,
                    license=normalize_lang(primary_location.get("license", "")),
                    query=search,
                    retrieved_at=retrieved_at,
                )
                records.append(record)
                added += 1
                query_count += 1
                if query_count >= per_query or len(records) >= args.openalex_max_results:
                    break
            logs.append(f"OpenAlex query added={added}, total_for_query={query_count}: {search}")
            next_cursor = str(data.get("meta", {}).get("next_cursor", ""))
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
            time.sleep(args.sleep_sec)
    return records, logs


def crossref_authors(author_items: Any) -> str:
    if not isinstance(author_items, list):
        return ""
    authors = []
    for item in author_items[:12]:
        if not isinstance(item, dict):
            continue
        name = first_nonempty(
            [
                " ".join(part for part in [str(item.get("given", "")).strip(), str(item.get("family", "")).strip()] if part),
                str(item.get("name", "")).strip(),
            ]
        )
        if name:
            authors.append(name)
    return ", ".join(authors)


def crossref_year(item: dict[str, Any]) -> str:
    for field in ("published-print", "published-online", "published", "issued", "created"):
        value = item.get(field)
        if not isinstance(value, dict):
            continue
        parts = value.get("date-parts")
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
            return str(parts[0][0])
    return ""


def collect_crossref(args: argparse.Namespace, existing_keys: set[str]) -> tuple[list[LiteratureRecord], list[str]]:
    endpoint = "https://api.crossref.org/works"
    records: list[LiteratureRecord] = []
    logs: list[str] = []
    if args.no_crossref or args.crossref_max_results <= 0:
        return records, logs
    per_query = max(1, args.crossref_max_results // len(DEFAULT_CROSSREF_QUERIES))
    retrieved_at = datetime.now(timezone.utc).isoformat()
    for query in DEFAULT_CROSSREF_QUERIES:
        if len(records) >= args.crossref_max_results:
            break
        try:
            data = safe_request_json(
                endpoint,
                {
                    "query.bibliographic": query,
                    "rows": min(200, per_query),
                    "select": "DOI,title,abstract,container-title,published-print,published-online,published,issued,created,author,URL,license,subject",
                    "mailto": "local@example.com",
                },
                args.timeout_sec,
            )
        except Exception as exc:
            logs.append(f"Crossref query error: {query} | {exc}")
            continue
        items = data.get("message", {}).get("items", [])
        added = 0
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            title = strip_markup(first_nonempty(item.get("title", []) if isinstance(item.get("title"), list) else [item.get("title", "")]))
            abstract = strip_markup(item.get("abstract", ""))
            if len(abstract) < args.min_abstract_chars or not title:
                continue
            if not is_relevant_pneumonia_imaging_record(title, abstract):
                continue
            doi = str(item.get("DOI", "")).strip()
            key = normalize_key(doi or title)
            if not key or key in existing_keys:
                continue
            existing_keys.add(key)
            container = first_nonempty(item.get("container-title", []) if isinstance(item.get("container-title"), list) else [item.get("container-title", "")])
            license_items = item.get("license") if isinstance(item.get("license"), list) else []
            license_text = ""
            if license_items and isinstance(license_items[0], dict):
                license_text = str(license_items[0].get("URL", "")).strip()
            records.append(
                LiteratureRecord(
                    record_id=f"crossref:{doi or title[:80]}",
                    source="Crossref",
                    title=title,
                    abstract=abstract,
                    year=crossref_year(item),
                    journal=container,
                    authors=crossref_authors(item.get("author")),
                    doi=doi,
                    source_url=str(item.get("URL", "")).strip(),
                    full_text_url=str(item.get("URL", "")).strip(),
                    is_open_access=bool(license_text),
                    license=license_text,
                    query=query,
                    retrieved_at=retrieved_at,
                )
            )
            added += 1
            if added >= per_query or len(records) >= args.crossref_max_results:
                break
        logs.append(f"Crossref query added={added}: {query}")
        time.sleep(args.sleep_sec)
    return records, logs


def classify_topics(record: LiteratureRecord) -> list[str]:
    text = f"{record.title} {record.abstract}".lower()
    topics = ["pneumonia"] if has_any(text, PNEUMONIA_TERMS) else []
    for keyword, topic in [
        ("chest x-ray", "chest_xray"),
        ("radiograph", "chest_xray"),
        ("cxr", "chest_xray"),
        ("computed tomography", "ct"),
        (" chest ct", "ct"),
        ("deep learning", "deep_learning"),
        ("machine learning", "machine_learning"),
        ("object detection", "object_detection"),
        ("localization", "localization"),
        ("segmentation", "segmentation"),
        ("classification", "classification"),
        ("computer-aided", "computer_aided_diagnosis"),
        ("covid", "covid19"),
        ("report", "report_generation"),
    ]:
        if keyword in text and topic not in topics:
            topics.append(topic)
    return topics


def chinese_evidence_summary(record: LiteratureRecord) -> list[str]:
    topics = classify_topics(record)
    text = f"{record.title} {record.abstract}".lower()
    lines = []
    if "chest_xray" in topics:
        lines.append("该文献涉及胸片/胸部X线肺炎相关影像分析。")
    if "ct" in topics:
        lines.append("该文献涉及胸部CT肺炎相关影像分析。")
    if "object_detection" in topics or "localization" in topics:
        lines.append("可作为病灶检测框、定位或候选区域解释的背景证据。")
    if "segmentation" in topics:
        lines.append("可作为肺炎病灶分割、边界或受累范围描述的背景证据。")
    if "classification" in topics or "deep_learning" in topics or "machine_learning" in topics:
        lines.append("可作为肺炎影像分类/筛查模型设计与性能讨论的背景证据。")
    if "covid" in text or "新冠" in text:
        lines.append("该文献可能偏向新冠肺炎场景，报告生成时不得直接泛化为普通肺炎诊断。")
    if not lines:
        lines.append("可作为肺炎影像检测相关背景文献，需结合具体影像事实谨慎使用。")
    lines.append("最终医学报告必须使用中文，并且只能把该文献作为一般证据，不得替代患者影像所见。")
    return lines


def corpus_content(record: LiteratureRecord) -> str:
    topics = "、".join(classify_topics(record))
    citation = []
    if record.authors:
        citation.append(record.authors)
    if record.year:
        citation.append(record.year)
    if record.journal:
        citation.append(record.journal)
    ids = []
    if record.doi:
        ids.append(f"DOI={record.doi}")
    if record.pmid:
        ids.append(f"PMID={record.pmid}")
    if record.pmcid:
        ids.append(f"PMCID={record.pmcid}")
    if record.arxiv_id:
        ids.append(f"arXiv={record.arxiv_id}")
    return "\n".join(
        [
            f"文献标题：{record.title}",
            f"主题标签：{topics}",
            f"来源：{record.source}",
            f"出版信息：{' | '.join(citation) if citation else '未提供'}",
            f"标识符：{'; '.join(ids) if ids else '未提供'}",
            f"开放获取：{'是' if record.is_open_access else '否或未确认'}",
            f"全文链接：{record.full_text_url or record.source_url or '未提供'}",
            "中文证据要点：",
            *[f"- {line}" for line in chinese_evidence_summary(record)],
            "摘要：",
            record.abstract,
            "RAG使用边界：该条目用于肺炎影像检测/诊断知识检索；最终医学报告必须是中文；若报告生成涉及治疗、用药或最终诊断，必须结合临床信息、实验室检查和医生复核。",
        ]
    )


def qa_record(record: LiteratureRecord) -> dict[str, str]:
    topics = "、".join(classify_topics(record))
    ids = record.doi or record.pmid or record.pmcid or record.arxiv_id or record.source_url
    return {
        "instruction": "根据给定肺炎影像检测文献摘要，提炼可用于医学影像报告RAG的证据。禁止编造摘要之外的结论。",
        "input": f"标题：{record.title}\n主题：{topics}\n文献标识：{ids}\n摘要：{record.abstract}",
        "output": (
            f"该文献与{topics}相关。可检索证据主要来自题名和摘要，适合作为肺炎影像检测、分类、定位或分割任务的背景知识。"
            "在生成患者报告时，只能把它作为一般文献依据，不能替代具体影像框、临床症状和医师诊断。"
        ),
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_outputs(out_dir: Path, records: list[LiteratureRecord], logs: list[str], queries: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rag_source_dir = out_dir / "rag_source"
    rag_source_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "literature_records.jsonl"
    corpus_path = out_dir / "rag_corpus.jsonl"
    rag_source_path = rag_source_dir / "rag_corpus.jsonl"
    sft_path = out_dir / "sft_seed_qa.jsonl"
    manifest_path = out_dir / "manifest.json"
    readme_path = out_dir / "README.md"
    command_path = out_dir / "rebuild_rag_index.ps1"

    write_jsonl(raw_path, (asdict(record) for record in records))
    corpus_rows = [
        {
            "title": record.title,
            "content": corpus_content(record),
            "source": record.source,
            "source_url": record.source_url,
            "doi": record.doi,
            "pmid": record.pmid,
            "pmcid": record.pmcid,
            "arxiv_id": record.arxiv_id,
            "is_open_access": record.is_open_access,
            "license": record.license,
        }
        for record in records
    ]
    write_jsonl(corpus_path, corpus_rows)
    write_jsonl(rag_source_path, corpus_rows)
    write_jsonl(sft_path, (qa_record(record) for record in records))

    source_counts: dict[str, int] = {}
    open_access_count = 0
    for record in records:
        source_counts[record.source] = source_counts.get(record.source, 0) + 1
        open_access_count += int(record.is_open_access)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "record_count": len(records),
        "open_access_count": open_access_count,
        "source_counts": source_counts,
        "queries": queries,
        "files": {
            "literature_records": str(raw_path),
            "rag_corpus": str(corpus_path),
            "rag_source_dir": str(rag_source_dir),
            "sft_seed_qa": str(sft_path),
            "rebuild_rag_command": str(command_path),
        },
        "copyright_policy": (
            "This corpus stores metadata, abstracts, and links. It does not bulk-copy publisher PDFs or non-open full text. "
            "Only use full text when the article license permits reuse."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    readme_path.write_text(
        "\n".join(
            [
                "# Pneumonia Literature RAG Corpus",
                "",
                f"- 记录数：{len(records)}",
                f"- 开放获取标记数：{open_access_count}",
                f"- 数据文件：`{corpus_path.name}`",
                f"- 纯RAG输入目录：`{rag_source_dir.name}`",
                f"- 原始元数据：`{raw_path.name}`",
                f"- SFT种子样本：`{sft_path.name}`",
                "",
                "## 使用建议",
                "- 优先用于 RAG 检索，不建议直接把论文摘要当作医学报告风格微调的唯一训练集。",
                "- 报告生成仍应以检测框、原图复核、患者事实和质量门控为主。",
                "- 如果要微调，只把 `sft_seed_qa.jsonl` 当种子集，需人工抽查后再训练。",
                "",
                "## 采集日志",
                *[f"- {line}" for line in logs],
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    db_path = PROJECT_ROOT / "knowledge" / f"medical_rag_faiss_db_pneumonia_lit_{datetime.now():%Y%m%d}"
    command_path.write_text(
        "\n".join(
            [
                "$env:PYTHONPATH=\"$PWD\"",
                ".\\venv\\Scripts\\python.exe -u .\\rag_inference_qwen.py `",
                f"  --rebuild-db `",
                f"  --rebuild-only `",
                f"  --db-path {db_path} `",
                "  --embedding-model E:\\bge-base-zh-v1.5 `",
                f"  --papers-root E:\\biyesheji\\knowledge\\__none__ `",
                f"  --knowledge-root {rag_source_dir} `",
                "  --skip-rag-generation",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    queries = load_queries(args.query_file)
    print(f"Output dir: {args.out_dir}")
    print(f"Target records: {args.target_records}")
    if args.dry_run:
        print("Europe PMC queries:")
        for query in queries:
            print(f"- {query}")
        print("OpenAlex searches:")
        for query in DEFAULT_OPENALEX_SEARCHES:
            print(f"- {query}")
        print("Crossref queries:")
        for query in DEFAULT_CROSSREF_QUERIES:
            print(f"- {query}")
        return

    seed_records = load_seed_records(args.seed_records)
    records = list(seed_records)
    logs = [f"Loaded seed records: {len(seed_records)} from {args.seed_records}"] if seed_records else []
    seen = {record.dedupe_key() for record in records if record.dedupe_key()}

    europe_records, europe_logs = collect_europe_pmc(args, queries)
    records.extend(europe_records)
    logs.extend(europe_logs)
    seen = {record.dedupe_key() for record in records if record.dedupe_key()}

    arxiv_records, arxiv_logs = collect_arxiv(args, seen)
    records.extend(arxiv_records)
    logs.extend(arxiv_logs)
    seen = {record.dedupe_key() for record in records if record.dedupe_key()}

    openalex_records, openalex_logs = collect_openalex(args, seen)
    records.extend(openalex_records)
    logs.extend(openalex_logs)
    seen = {record.dedupe_key() for record in records if record.dedupe_key()}

    crossref_records, crossref_logs = collect_crossref(args, seen)
    records.extend(crossref_records)
    logs.extend(crossref_logs)

    records = sorted(records, key=lambda item: (item.year or "0000", item.title), reverse=True)
    out_dir = Path(args.out_dir)
    write_outputs(out_dir, records, logs, queries)
    print(f"Collected records: {len(records)}")
    print(f"Saved corpus to: {out_dir}")
    if len(records) < args.target_records:
        print("Warning: collected fewer records than target. Broaden queries or reduce min abstract length.")


if __name__ == "__main__":
    main()
