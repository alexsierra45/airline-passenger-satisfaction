import nbformat
import pytest

from satisfaction.notebook_sync import (
    ParsedDecision,
    ParsedNote,
    parse_cell,
    sync_notebook,
)
from satisfaction.tracking import NOTE_KIND_LABELS, Registry


def note_markdown(note_id, kind, title, text):
    return f"<!-- note: {note_id} kind={kind} -->\n#### {note_id} · {NOTE_KIND_LABELS[kind]} — {title}\n\n{text}"


def decision_markdown(exp_id, conclusion, next_step):
    return f"<!-- decision: {exp_id} -->\n**Conclusión {exp_id}.** {conclusion}\n\n**Siguiente paso.** {next_step}"


def test_note_round_trip():
    md = note_markdown("N99", "property", "Un título", "Un texto largo.")
    assert parse_cell(md) == ParsedNote("N99", "property", "Un título", "Un texto largo.")


def test_decision_round_trip_with_wrapped_lines():
    md = "<!-- decision: E01 -->\n**Conclusión E01.** Primera línea\ncontinúa aquí.\n\n**Siguiente paso.** Hacer X."
    assert parse_cell(md) == ParsedDecision("E01", "Primera línea continúa aquí.", "Hacer X.")


def test_plain_markdown_is_ignored():
    assert parse_cell("## Sección normal\n\nTexto.") is None


def test_malformed_note_raises():
    with pytest.raises(ValueError):
        parse_cell("<!-- note: N1 kind=property -->\nsin encabezado")


def _notebook(tmp_path, cells):
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(c) for c in cells])
    path = tmp_path / "nb.ipynb"
    nbformat.write(nb, path)
    return path


def test_sync_is_idempotent_and_keeps_revisions(tmp_path):
    registry = Registry(tmp_path / "registry.jsonl")
    path = _notebook(tmp_path, [note_markdown("N1", "decision", "T", "v1")])
    assert sync_notebook(path, registry)["new"] == 1
    assert sync_notebook(path, registry)["unchanged"] == 1
    path = _notebook(tmp_path, [note_markdown("N1", "decision", "T", "v2")])
    assert sync_notebook(path, registry)["revised"] == 1
    assert [e["text"] for e in registry.events("note")] == ["v1", "v2"]


def test_decision_without_run_is_skipped(tmp_path):
    registry = Registry(tmp_path / "registry.jsonl")
    path = _notebook(tmp_path, [decision_markdown("E99", "c", "n")])
    with pytest.warns(UserWarning):
        sync_notebook(path, registry)
    assert registry.events("decision") == []
