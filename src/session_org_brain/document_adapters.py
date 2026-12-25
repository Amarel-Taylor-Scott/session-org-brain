"""Pure-stdlib multi-format document and dossier adapter (PDF, DOCX, PPTX, TXT)."""

from __future__ import annotations

import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .canonical import (
    TextCanonicalizerAndFirewall,
    canonical_sha256,
    normalize_timestamp,
    sha256_text,
    short_id,
)
from .grid_runtime import NodeGrid, load_grid, load_json_config
from .models import CanonicalSession, CanonicalTurn

_DOC_GRID_FILENAME = "document_adapter_grid.json"
_PDF_MAGIC = b"%PDF"
_ZIP_MAGIC = b"PK\x03\x04"
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_PDF_TEXT_PAREN_RE = re.compile(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj")
_PDF_TJ_ARRAY_RE = re.compile(rb"\[(.*?)\]\s*TJ", re.DOTALL)
_PDF_ARRAY_STR_RE = re.compile(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)")
_SLIDE_NUM_RE = re.compile(r"slide(\d+)\.xml$", re.IGNORECASE)
_NOTES_NUM_RE = re.compile(r"notesSlide(\d+)\.xml$", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n\n+")


@dataclass(frozen=True)
class DocumentSection:
    """Single logical section, page block, slide, or Q&A exchange inside a document."""

    section_id: str
    ordinal: int
    heading: str
    role: str
    page_start: int
    page_end: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocumentRecord:
    """Normalized representation of an ingested PDF, DOCX, PPTX, or text document."""

    doc_id: str
    source_path: str
    filename: str
    format_kind: str
    genre: str
    title: str
    modified_utc: str
    size_bytes: int
    total_pages: int
    text_pages: int
    image_only_pages: int
    text_coverage_0_100: int
    char_count: int
    word_count: int
    redaction_marker_count: int
    redaction_integrity_0_100: int
    extraction_method: str
    sections: tuple[DocumentSection, ...] = field(default_factory=tuple)
    doc_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["sections"] = [sec.to_dict() for sec in self.sections]
        return payload


def load_document_adapter_config() -> dict[str, Any]:
    """Load declarative document adapter NodeGrid specification."""
    return load_json_config(_DOC_GRID_FILENAME)


def _resolve_doc_cell(cfg: dict[str, Any], regime: str | None) -> dict[str, Any]:
    regimes = cfg.get("regimes", {})
    chosen = regime or str(cfg.get("default_regime", "default"))
    if chosen not in regimes:
        chosen = str(cfg.get("default_regime", "default"))
    return dict(regimes.get(chosen, {}))


def sniff_document_kind(path: Path) -> str:
    """Detect document format by magic bytes and OOXML contents (handles extensionless files)."""
    if not path.is_file():
        return ""
    suffix = path.suffix.lower()
    try:
        with path.open("rb") as handle:
            head = handle.read(len(_PDF_MAGIC))
    except OSError:
        return ""

    if head.startswith(_PDF_MAGIC):
        return "pdf"
    if head.startswith(_ZIP_MAGIC):
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                if "word/document.xml" in names:
                    return "docx"
                if any(name.startswith("ppt/slides/") and name.endswith(".xml") for name in names):
                    return "pptx"
        except (OSError, zipfile.BadZipFile):
            return ""
        return ""
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".docx":
        return "docx"
    if suffix == ".pptx":
        return "pptx"
    if suffix in {".txt", ".md"}:
        return "text"
    return ""


def _xml_text_from_docx_part(xml_bytes: bytes, w_ns: str) -> list[str]:
    lines: list[str] = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return lines
    p_tag = f"{{{w_ns}}}p"
    t_tag = f"{{{w_ns}}}t"
    br_tag = f"{{{w_ns}}}br"
    tab_tag = f"{{{w_ns}}}tab"
    for para in root.iter(p_tag):
        buf: list[str] = []
        for elem in para.iter():
            if elem.tag == t_tag and elem.text:
                buf.append(elem.text)
            elif elem.tag == tab_tag:
                buf.append(" ")
            elif elem.tag == br_tag:
                buf.append("\n")
        joined = _MULTI_SPACE_RE.sub(" ", "".join(buf)).strip()
        if joined:
            lines.append(joined)
    return lines


def _extract_docx_pages(path: Path, cfg: dict[str, Any]) -> tuple[list[str], str]:
    ns_map = cfg.get("constants", {}).get("xml_namespaces", {})
    w_ns = str(ns_map["w"])
    lines: list[str] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = sorted(zf.namelist())
            ordered_parts = ["word/document.xml"]
            for name in names:
                if name.startswith("word/header") and name.endswith(".xml"):
                    ordered_parts.append(name)
                elif name in {"word/comments.xml", "word/footnotes.xml", "word/endnotes.xml"}:
                    ordered_parts.append(name)
            seen: set[str] = set()
            for part in ordered_parts:
                if part in seen or part not in names:
                    continue
                seen.add(part)
                part_lines = _xml_text_from_docx_part(zf.read(part), w_ns)
                if part != "word/document.xml" and part_lines:
                    lines.append(f"[{part}]")
                lines.extend(part_lines)
    except (OSError, zipfile.BadZipFile, KeyError):
        return ([], "docx_error")
    full_text = "\n".join(lines).strip()
    return ([full_text] if full_text else [], "stdlib_ooxml_docx")


def _slide_sort_key(name: str) -> int:
    match = _SLIDE_NUM_RE.search(name)
    return int(match.group(1)) if match else 0


def _notes_num(name: str) -> int:
    match = _NOTES_NUM_RE.search(name)
    return int(match.group(1)) if match else 0


def _extract_pptx_pages(path: Path, cfg: dict[str, Any]) -> tuple[list[str], str]:
    ns_map = cfg.get("constants", {}).get("xml_namespaces", {})
    a_ns = str(ns_map["a"])
    p_tag = f"{{{a_ns}}}p"
    t_tag = f"{{{a_ns}}}t"
    pages: list[str] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            slides = sorted(
                (n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")),
                key=_slide_sort_key,
            )
            notes_by_num: dict[int, str] = {}
            for name in names:
                if name.startswith("ppt/notesSlides/notesSlide") and name.endswith(".xml"):
                    num = _notes_num(name)
                    if num > 0:
                        notes_by_num[num] = name
            for idx, slide_name in enumerate(slides):
                slide_num = _slide_sort_key(slide_name) or (idx + 1)
                slide_lines = [f"Slide {slide_num}"]
                try:
                    root = ET.fromstring(zf.read(slide_name))
                    for para in root.iter(p_tag):
                        chunk = "".join(el.text for el in para.iter(t_tag) if el.text).strip()
                        if chunk:
                            slide_lines.append(chunk)
                except ET.ParseError:
                    pass
                notes_part = notes_by_num.get(slide_num)
                if notes_part:
                    try:
                        nroot = ET.fromstring(zf.read(notes_part))
                        note_chunks = [
                            "".join(el.text for el in para.iter(t_tag) if el.text).strip()
                            for para in nroot.iter(p_tag)
                        ]
                        non_empty_notes = [c for c in note_chunks if c]
                        if non_empty_notes:
                            slide_lines.append("Notes: " + " ".join(non_empty_notes))
                    except ET.ParseError:
                        pass
                pages.append("\n".join(slide_lines).strip())
    except (OSError, zipfile.BadZipFile, KeyError):
        return ([], "pptx_error")
    return (pages, "stdlib_ooxml_pptx")


def _unescape_pdf_string(raw: bytes) -> str:
    cleaned = raw.replace(b"\\n", b"\n").replace(b"\\r", b" ").replace(b"\\t", b" ")
    cleaned = cleaned.replace(b"\\(", b"(").replace(b"\\)", b")").replace(b"\\\\", b"\\")
    return cleaned.decode("latin-1", errors="ignore")


def _extract_pdf_stream_fallback(path: Path, cfg: dict[str, Any]) -> tuple[list[str], str]:
    consts = cfg.get("constants", {})
    max_blocks = int(consts.get("pdf_flate_stream_max_blocks", 0))
    min_printable_pct = int(consts.get("pdf_min_printable_ratio_pct", 0))
    scale_max = int(load_grid().const("analog_scale_max"))
    try:
        raw = path.read_bytes()
    except OSError:
        return ([], "pdf_error")

    chunks: list[str] = []
    processed = 0
    for match in _PDF_STREAM_RE.finditer(raw):
        if max_blocks > 0 and processed >= max_blocks:
            break
        processed += 1
        data = match.group(1)
        try:
            inflated = zlib.decompress(data)
        except zlib.error:
            inflated = data
        parts: list[str] = []
        for sm in _PDF_TEXT_PAREN_RE.finditer(inflated):
            parts.append(_unescape_pdf_string(sm.group(1)))
        for am in _PDF_TJ_ARRAY_RE.finditer(inflated):
            inner = [_unescape_pdf_string(x.group(1)) for x in _PDF_ARRAY_STR_RE.finditer(am.group(1))]
            if inner:
                parts.append("".join(inner))
        text = " ".join(p.strip() for p in parts if p.strip())
        if not text:
            continue
        printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\t")
        ratio_pct = int((printable * scale_max) / max(1, len(text)))
        if ratio_pct >= min_printable_pct:
            chunks.append(text)
    if not chunks:
        return ([""], "stdlib_pdf_stream_empty")
    return (["\n".join(chunks)], "stdlib_pdf_stream_fallback")


def _extract_pdf_pages(path: Path, cfg: dict[str, Any], cell: dict[str, Any]) -> tuple[list[str], str]:
    pdftotext_bin = shutil.which("pdftotext")
    max_pages = int(cell.get("max_pages_per_pdf", 0))
    timeout_s = int(cell.get("pdftotext_timeout_seconds", 0))
    if pdftotext_bin:
        cmd = [pdftotext_bin, "-enc", "UTF-8"]
        if max_pages > 0:
            cmd.extend(["-f", "1", "-l", str(max_pages)])
        cmd.extend([str(path), "-"])
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s if timeout_s > 0 else None,
                check=False,
            )
            if proc.returncode == 0:
                decoded = proc.stdout.decode("utf-8", errors="replace")
                raw_pages = decoded.split("\x0c")
                if raw_pages and not raw_pages[-1].strip():
                    raw_pages.pop()
                if not raw_pages:
                    raw_pages = [""]
                return (raw_pages, "poppler_pdftotext")
        except (OSError, subprocess.SubprocessError):
            pass

    if bool(cell.get("enable_pdf_stream_fallback", True)):
        return _extract_pdf_stream_fallback(path, cfg)
    return ([""], "pdf_extractor_unavailable")


def _classify_genre(filename: str, sample_text: str, cfg: dict[str, Any]) -> str:
    low_name = filename.lower()
    low_body = sample_text.lower()
    best_genre = "general_document"
    best_score = 0
    for rule in cfg.get("constants", {}).get("genre_rules", []):
        score = 0
        for kw in rule.get("title_keywords", []):
            if str(kw).lower() in low_name:
                score += 1
                score += 1
        for kw in rule.get("body_keywords", []):
            if str(kw).lower() in low_body:
                score += 1
        if score > best_score:
            best_score = score
            best_genre = str(rule.get("genre", "general_document"))
    return best_genre


def _count_redaction_markers(text: str, cfg: dict[str, Any]) -> int:
    total = 0
    for pat in cfg.get("constants", {}).get("redaction_marker_patterns", []):
        total += len(re.findall(str(pat), text))
    return total


def _segment_pages_into_sections(
    *,
    doc_id: str,
    pages: list[str],
    format_kind: str,
    genre: str,
    cfg: dict[str, Any],
    cell: dict[str, Any],
    grid: NodeGrid,
) -> list[DocumentSection]:
    consts = cfg.get("constants", {})
    heading_max_chars = int(consts.get("heading_max_chars", 0))
    heading_max_words = int(consts.get("heading_max_words", 0))
    max_chars = int(cell.get("max_chars_per_section_turn", 0))
    min_chars = int(cell.get("min_chars_per_section_turn", 0))
    max_sections = int(cell.get("max_sections_per_document", 0))

    heading_res = [re.compile(str(p), re.IGNORECASE) for p in consts.get("section_heading_patterns", [])]
    q_res = [re.compile(str(p), re.IGNORECASE) for p in consts.get("interrogatory_question_patterns", [])]
    a_res = [re.compile(str(p), re.IGNORECASE) for p in consts.get("interrogatory_answer_patterns", [])]

    sections: list[DocumentSection] = []
    cur_heading = "Opening Overview"
    cur_role = "assistant"
    cur_page_start = 1
    cur_page_end = 1
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if max_sections > 0 and len(sections) >= max_sections:
            buf = []
            buf_len = 0
            return
        body = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(buf)).strip()
        if len(body) >= min_chars:
            ordinal = len(sections)
            sec_id = f"sec_{short_id(f'{doc_id}|{ordinal}|{cur_heading}|{cur_page_start}', grid=grid)}"
            sections.append(
                DocumentSection(
                    section_id=sec_id,
                    ordinal=ordinal,
                    heading=cur_heading,
                    role=cur_role,
                    page_start=cur_page_start,
                    page_end=cur_page_end,
                    text=body,
                )
            )
        buf = []
        buf_len = 0

    for page_idx, raw_page in enumerate(pages):
        page_num = page_idx + 1
        if format_kind == "pptx":
            flush()
            cur_heading = f"Slide {page_num}"
            cur_role = "assistant"
            cur_page_start = page_num
            cur_page_end = page_num
        lines = raw_page.splitlines()
        for raw_line in lines:
            line = _MULTI_SPACE_RE.sub(" ", raw_line).strip()
            if not line:
                continue
            words = line.split()
            is_q = any(r.match(line) for r in q_res)
            is_a = any(r.match(line) for r in a_res)
            is_heading = (
                len(line) <= heading_max_chars
                and len(words) <= heading_max_words
                and any(r.match(line) for r in heading_res)
            )
            if is_q:
                flush()
                cur_heading = line[:heading_max_chars]
                cur_role = "user"
                cur_page_start = page_num
                cur_page_end = page_num
                buf.append(line)
                buf_len += len(line)
                continue
            if is_a:
                flush()
                cur_heading = line[:heading_max_chars]
                cur_role = "assistant"
                cur_page_start = page_num
                cur_page_end = page_num
                buf.append(line)
                buf_len += len(line)
                continue
            if is_heading and buf_len >= min_chars:
                flush()
                cur_heading = line[:heading_max_chars]
                cur_role = "user" if genre == "written_interrogatory" and line.endswith("?") else "assistant"
                cur_page_start = page_num
                cur_page_end = page_num
                buf.append(line)
                buf_len += len(line)
                continue

            if max_chars > 0 and buf_len + len(line) > max_chars and buf:
                flush()
                cur_page_start = page_num
            if not buf:
                cur_page_start = page_num
            cur_page_end = page_num
            buf.append(line)
            buf_len += len(line) + 1
    flush()
    return sections


def extract_document_record(
    path: str | Path,
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
    firewall: TextCanonicalizerAndFirewall | None = None,
) -> DocumentRecord | None:
    """Extract normalized pages, sections, genre, OCR coverage, and redaction stats for a document."""
    active = grid if grid is not None else load_grid()
    doc_cfg = load_document_adapter_config()
    doc_cell = _resolve_doc_cell(doc_cfg, regime)
    fw = firewall if firewall is not None else TextCanonicalizerAndFirewall()

    file_path = Path(path).expanduser().resolve()
    kind = sniff_document_kind(file_path)
    if not kind:
        return None

    try:
        stat = file_path.stat()
    except OSError:
        return None

    if kind == "docx":
        raw_pages, method = _extract_docx_pages(file_path, doc_cfg)
    elif kind == "pptx":
        raw_pages, method = _extract_pptx_pages(file_path, doc_cfg)
    elif kind == "pdf":
        raw_pages, method = _extract_pdf_pages(file_path, doc_cfg, doc_cell)
    else:
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        raw_pages, method = ([content] if content.strip() else [], "stdlib_utf8_text")

    redact_pii = bool(doc_cell.get("redact_pii_in_documents", False))
    min_chars_page = int(doc_cell.get("min_chars_per_text_page", 0))
    scale_max = int(active.const("analog_scale_max"))
    title_max = int(doc_cfg.get("constants", {}).get("title_fallback_chars", 0))

    cleaned_pages: list[str] = []
    text_pages = 0
    total_pii_hits = 0
    for page_text in raw_pages:
        receipt = fw.scrub(page_text, redact_secrets=True, redact_pii=redact_pii)
        cleaned = receipt.clean_text
        cleaned_pages.append(cleaned)
        total_pii_hits += receipt.pii_hits
        if len(cleaned) >= min_chars_page:
            text_pages += 1

    total_pages = max(1, len(cleaned_pages)) if raw_pages else 0
    image_only_pages = max(0, total_pages - text_pages)
    text_coverage = int((text_pages * scale_max) / max(1, total_pages)) if total_pages > 0 else 0
    joined_text = "\n\n".join(p for p in cleaned_pages if p)
    char_count = len(joined_text)
    word_count = len(joined_text.split())
    genre = _classify_genre(file_path.name, joined_text[:title_max * max(1, min_chars_page)], doc_cfg)

    redaction_markers = (
        _count_redaction_markers(joined_text, doc_cfg)
        if bool(doc_cell.get("detect_redaction_markers", True))
        else 0
    )
    unredacted_email_or_phone = len(fw.scrub(joined_text, redact_secrets=False, redact_pii=True).rule_counts)
    redaction_integrity = scale_max
    if unredacted_email_or_phone > 0 and redaction_markers == 0:
        redaction_integrity = int(active.resolve_cell(regime=regime)["default_usable_confidence_0_100"])
    elif total_pii_hits > 0:
        redaction_integrity = scale_max

    doc_id = f"doc_{short_id(f'{file_path}|{stat.st_size}', grid=active)}"
    sections = _segment_pages_into_sections(
        doc_id=doc_id,
        pages=cleaned_pages,
        format_kind=kind,
        genre=genre,
        cfg=doc_cfg,
        cell=doc_cell,
        grid=active,
    )
    first_heading = sections[0].heading if sections else file_path.stem
    title = file_path.stem[:title_max] if file_path.stem else first_heading[:title_max]
    doc_sha = canonical_sha256(
        {
            "doc_id": doc_id,
            "filename": file_path.name,
            "genre": genre,
            "text_sha256": sha256_text(joined_text),
        }
    )

    return DocumentRecord(
        doc_id=doc_id,
        source_path=str(file_path),
        filename=file_path.name,
        format_kind=kind,
        genre=genre,
        title=title,
        modified_utc=normalize_timestamp(stat.st_mtime, grid=active),
        size_bytes=int(stat.st_size),
        total_pages=total_pages,
        text_pages=text_pages,
        image_only_pages=image_only_pages,
        text_coverage_0_100=text_coverage,
        char_count=char_count,
        word_count=word_count,
        redaction_marker_count=redaction_markers,
        redaction_integrity_0_100=redaction_integrity,
        extraction_method=method,
        sections=tuple(sections),
        doc_sha256=doc_sha,
    )


def document_record_to_session(
    record: DocumentRecord,
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> CanonicalSession | None:
    """Convert an extracted DocumentRecord into a CanonicalSession for Org Brain indexing."""
    active = grid if grid is not None else load_grid()
    cell = active.resolve_cell(regime=regime)
    max_turns = int(cell["max_turns_per_session"])
    max_chars = int(active.const("max_turn_text_chars"))

    if not record.sections:
        return None

    session_id = f"sess_{short_id(f'document_dossier|{record.source_path}', grid=active)}"
    turns: list[CanonicalTurn] = []
    for idx, sec in enumerate(record.sections[:max_turns]):
        header_prefix = f"[{sec.heading} | p.{sec.page_start}-{sec.page_end}]\n"
        text = (header_prefix + sec.text)[:max_chars]
        content_sha = sha256_text(text)
        turns.append(
            CanonicalTurn(
                turn_id=f"turn_{short_id(f'{session_id}|{idx}|{content_sha}', grid=active)}",
                session_id=session_id,
                harness_id="document_dossier",
                ordinal=idx,
                role=sec.role,
                text=text,
                timestamp_utc=record.modified_utc,
                model=record.genre,
                token_input=0,
                token_output=0,
                tool_events=(),
                content_sha256=content_sha,
                secret_redactions=0,
                pii_redactions=0,
            )
        )
    if not turns:
        return None
    sess_sha = canonical_sha256(
        {
            "session_id": session_id,
            "doc_sha256": record.doc_sha256,
            "turn_hashes": [t.content_sha256 for t in turns],
        }
    )
    return CanonicalSession(
        session_id=session_id,
        harness_id="document_dossier",
        adapter="document_dossier",
        source_path=record.source_path,
        title=record.title,
        workspace_hint=record.genre,
        started_utc=record.modified_utc,
        ended_utc=record.modified_utc,
        model_hint=f"{record.format_kind}:{record.genre}",
        turns=tuple(turns),
        session_sha256=sess_sha,
    )


def discover_and_extract_documents(
    paths: list[str | Path],
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> list[DocumentRecord]:
    """Walk files or directories and extract all supported PDF/DOCX/PPTX/TXT documents."""
    active = grid if grid is not None else load_grid()
    cell = active.resolve_cell(regime=regime)
    max_depth = int(cell["max_discovery_depth"])
    max_bytes = int(cell["max_file_bytes"])
    skip_dirs = set(active.const("skip_dir_names"))
    fw = TextCanonicalizerAndFirewall()

    candidate_files: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        root = Path(raw).expanduser().resolve()
        if not root.exists():
            continue
        if root.is_file():
            key = str(root)
            if key not in seen:
                seen.add(key)
                candidate_files.append(root)
            continue
        for item in sorted(root.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(root)
            if len(rel.parts) > max_depth + 1:
                continue
            if any(part in skip_dirs for part in rel.parts):
                continue
            try:
                if item.stat().st_size > max_bytes:
                    continue
            except OSError:
                continue
            key = str(item.resolve())
            if key in seen:
                continue
            if sniff_document_kind(item):
                seen.add(key)
                candidate_files.append(item)

    records: list[DocumentRecord] = []
    for file_path in sorted(candidate_files):
        rec = extract_document_record(file_path, grid=active, regime=regime, firewall=fw)
        if rec is not None:
            records.append(rec)
    return records
