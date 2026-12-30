"""Unit tests for multi-format document loaders."""

import json

import pytest

from src.ingestion.loaders import load_document_bytes


def test_load_markdown_infers_title():
    data = b"# Quarterly Security Report\n\nAll systems passed SOC 2 checks."
    pages, ftype, title = load_document_bytes("report.md", data)
    assert ftype == "md"
    assert title == "Quarterly Security Report"
    assert len(pages) == 1
    assert "SOC 2" in pages[0].text


def test_load_txt():
    data = b"Simple operational handbook text.\nLine two."
    pages, ftype, title = load_document_bytes("ops_handbook.txt", data)
    assert ftype == "txt"
    assert title == "Ops Handbook"
    assert "Line two" in pages[0].text


def test_load_csv():
    data = b"name,department,role\nAlice,Engineering,Staff SWE\nBob,HR,Manager\n"
    pages, ftype, _ = load_document_bytes("directory.csv", data)
    assert ftype == "csv"
    assert len(pages) == 1
    assert "Alice" in pages[0].text
    assert "Engineering" in pages[0].text


def test_load_json():
    payload = {"service": "auth-api", "sla": "99.95%", "owners": ["platform", "sre"]}
    pages, ftype, _ = load_document_bytes("sla.json", json.dumps(payload).encode("utf-8"))
    assert ftype == "json"
    assert "99.95%" in pages[0].text
    assert "auth-api" in pages[0].text


def test_unsupported_extension_raises():
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document_bytes("archive.zip", b"PK\x03\x04")


def test_empty_file_raises():
    with pytest.raises(ValueError, match="No readable text"):
        load_document_bytes("blank.txt", b"   \n\t  ")
