"""Synthetic tests for pure-stdlib document adapters and narrative signal analysis."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from session_org_brain.adapters import ingest_sources
from session_org_brain.cli import main as cli_main
from session_org_brain.discovery import discover_export_paths
from session_org_brain.document_adapters import (
    discover_and_extract_documents,
    extract_document_record,
    load_document_adapter_config,
    sniff_document_kind,
)
from session_org_brain.narrative_signals import (
    analyze_document_corpus,
    export_narrative_pack,
)


def _make_docx(path: Path, paragraphs: list[str]) -> Path:
    w_ns = load_document_adapter_config()["constants"]["xml_namespaces"]["w"]
    body = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>"
        for p in paragraphs
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{w_ns}">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return path


def _make_pptx(path: Path, slides: list[list[str]]) -> Path:
    ns_map = load_document_adapter_config()["constants"]["xml_namespaces"]
    p_ns = ns_map["p"]
    a_ns = ns_map["a"]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, lines in enumerate(slides, start=1):
            paras = "".join(
                f"<a:p><a:r><a:t>{line}</a:t></a:r></a:p>"
                for line in lines
            )
            xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<p:sld xmlns:p="{p_ns}" xmlns:a="{a_ns}">'
                f"<p:cSld><p:spTree><p:sp><p:txBody>{paras}</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", xml.encode("utf-8"))
    return path


def test_extensionless_docx_and_pptx_magic_sniffing(tmp_path: Path) -> None:
    extless_docx = _make_docx(
        tmp_path / "Written Interrogatory Template Alpha",
        [
            "WRITTEN INTERROGATORIES",
            "Question 1: On 14 March 2020, did the intermediary promise zero fee processing?",
            "Answer 1: Yes, they assured me there was no placement fee, yet on 28 March 2020 I paid USD 1,450 under Exhibit A.",
            "Question 2: Please explain why the passport was withheld.",
            "Answer 2: I cannot recall the exact administrative procedure, though I was terrified and crying when told to sign immediately!",
        ],
    )
    pptx_file = _make_pptx(
        tmp_path / "Interrogatory_Guide.pptx",
        [
            ["How to Prepare Written Interrogatories", "Step 1: Verify dates, receipts, and section numbers."],
            ["Checklist", "Include primary exhibits and never guess missing facts."],
        ],
    )

    assert sniff_document_kind(extless_docx) == "docx"
    assert sniff_document_kind(pptx_file) == "pptx"

    doc_rec = extract_document_record(extless_docx)
    assert doc_rec is not None
    assert doc_rec.format_kind == "docx"
    assert doc_rec.genre == "written_interrogatory"
    assert doc_rec.word_count >= 40
    assert any(sec.role == "user" for sec in doc_rec.sections)
    assert any(sec.role == "assistant" for sec in doc_rec.sections)

    pptx_rec = extract_document_record(pptx_file)
    assert pptx_rec is not None
    assert pptx_rec.format_kind == "pptx"
    assert pptx_rec.total_pages == 2

    discovered = discover_export_paths([tmp_path])
    assert len(discovered) == 2
    assert all(src.adapter == "document_dossier" for src in discovered)
    sessions = ingest_sources(discovered)
    assert len(sessions) == 2


def test_narrative_timeline_signals_and_fidelity_vs_realism(tmp_path: Path) -> None:
    in_dir = tmp_path / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    # 1. Grounded, emotionally vivid dossier with dates, amounts, contradiction cues, and lived quotes
    rich_dossier = _make_docx(
        in_dir / "Alpha_Case_Binder_2020.docx",
        [
            "Section 1: Background and Onboarding",
            "On 10 January 2020, Participant A applied for placement after an exciting, guaranteed zero fee offer! I was thrilled and hopeful about the opportunity.",
            "Section 2: Turning Point and Escalation",
            "On 18 February 2020, everything changed suddenly. She told me I had to sign blank forms immediately or forfeit USD 2,200 in training fee deductions under Section 57.",
            "I was terrified, trembling, and could not sleep! My receipt showed PHP 45,000 deducted despite the earlier promise of no placement fee.",
            "Around early March 2020, roughly three weeks later, I asked why my contract differed from the first copy. They claimed it was standard procedure and said they could not recall any double contract.",
            "Section 3: Crisis and Formal Remedy",
            "On 04 April 2020, I fled to safety and filed a formal complaint citing Exhibit A and Ordinance Cap. 57. Exhibit A confirmed a falsified receipt and backdated addendum.",
            "Exhibit A: Receipt and Statutory Analysis",
            "On 02 February 2019, an earlier audit had already noted misleading representations and excessive interest charges under Section 24.",
        ],
    )

    # 2. Sterile AI-cliche template stub (low fidelity, low naturalness)
    sterile_stub = in_dir / "Sterile_Template_Summary.txt"
    sterile_stub.write_text(
        "In summary, it is important to note that this multifaceted framework underscores the importance of a holistic approach. "
        "Moreover, furthermore, this rich tapestry provides seamless integration across pivotal role definitions. "
        "Overall, this demonstrates a testament to delve into structured operations in conclusion.",
        encoding="utf-8",
    )

    records = discover_and_extract_documents([in_dir])
    assert len(records) == 2

    report = analyze_document_corpus(records)
    assert report.document_count == 2
    assert report.total_timeline_events >= 4
    assert len(report.master_timeline) >= 4
    assert len(report.intel_bits) >= 1

    by_name = {d.filename: d for d in report.documents}
    rich = by_name["Alpha_Case_Binder_2020.docx"]
    sterile = by_name["Sterile_Template_Summary.txt"]

    assert rich.timeline_event_count >= 4
    assert rich.chronology_anomaly_count >= 1
    assert rich.affective_profile.activation_level_0_100 > sterile.affective_profile.activation_level_0_100
    assert rich.affective_profile.excitement_and_anticipation_0_100 > 0
    assert rich.affective_profile.distress_and_fear_0_100 > 0
    assert rich.fidelity_realism.fidelity_0_100 > sterile.fidelity_realism.fidelity_0_100
    assert rich.fidelity_realism.realism_0_100 > sterile.fidelity_realism.realism_0_100
    assert sterile.fidelity_realism.synthetic_cliche_hits >= 5

    contradiction = next(
        i for i in rich.indicators if i.indicator_name == "internal_contradiction_indicator"
    )
    assert contradiction.score_0_100 > 0
    assert len(contradiction.benign_alternative_explanations) >= 1

    out_dir = tmp_path / "narrative_pack"
    exported = export_narrative_pack(report, out_dir)
    for key in (
        "narrative_report_md",
        "master_timeline_md",
        "fidelity_realism_csv",
        "narrative_json",
        "narrative_challenges_jsonl",
        "narrative_bits_jsonl",
        "narrative_explorer_html",
    ):
        assert Path(exported[key]).is_file()

    # Verify CLI analyze-documents runs cleanly end-to-end
    cli_out = tmp_path / "cli_nar_out"
    rc = cli_main(["analyze-documents", "--path", str(in_dir), "--out-dir", str(cli_out)])
    assert rc == 0
    assert (cli_out / "narrative_explorer.html").is_file()
    loaded = json.loads((cli_out / "narrative_intelligence.json").read_text(encoding="utf-8"))
    assert loaded["document_count"] == 2
