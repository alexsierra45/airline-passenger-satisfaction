"""Register the narrative written as Markdown in the notebooks.

Notes and conclusions are ordinary Markdown cells whose first line is an HTML
comment (invisible once rendered) identifying them:

    <!-- note: N06 kind=property -->
    #### N06 · Propiedad del problema — La varianza restante se debe a la falta de datos

    Texto de la nota...

    <!-- decision: E07 -->
    **Conclusión E07.** Texto de la conclusión...

    **Siguiente paso.** Texto del siguiente paso...

``sync_notebook`` parses those cells and records them in the registry through
``Registry.log_idempotent``: unchanged text is a no-op, edited text becomes a
new revision and the previous one is kept.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from . import config
from .tracking import NOTE_KIND_LABELS, Registry, default_registry

NOTE_MARKER = re.compile(r"^\s*<!--\s*note:\s*(?P<id>[\w-]+)\s+kind=(?P<kind>\w+)\s*-->\s*$")
DECISION_MARKER = re.compile(r"^\s*<!--\s*decision:\s*(?P<id>[\w-]+)\s*-->\s*$")
NOTE_HEADING = re.compile(r"^#+\s*(?P<id>[\w-]+)\s*·\s*(?P<rest>.+?)\s*$")
DECISION_BODY = re.compile(
    r"\*\*Conclusi[oó]n[^*]*\*\*\s*(?P<conclusion>.+?)\s*\n\s*\n\s*\*\*Siguiente paso\.?\*\*\s*(?P<next>.+?)\s*$",
    re.DOTALL,
)

DEFAULT_NOTEBOOKS = (config.PROJECT_ROOT / "notebooks" / "02_model_development.ipynb",)


@dataclass(frozen=True)
class ParsedNote:
    note_id: str
    kind: str
    title: str
    text: str


@dataclass(frozen=True)
class ParsedDecision:
    exp_id: str
    conclusion: str
    next_step: str


def _squash(text: str) -> str:
    """Join wrapped lines of a paragraph block into single-spaced text."""
    paragraphs = [" ".join(line.strip() for line in p.splitlines()) for p in re.split(r"\n\s*\n", text.strip())]
    return "\n\n".join(p for p in paragraphs if p)


def parse_cell(source: str) -> ParsedNote | ParsedDecision | None:
    lines = source.strip("\n").splitlines()
    if not lines:
        return None
    if m := NOTE_MARKER.match(lines[0]):
        note_id, kind = m["id"], m["kind"]
        if kind not in NOTE_KIND_LABELS:
            raise ValueError(f"Nota {note_id}: tipo desconocido {kind!r} (válidos: {list(NOTE_KIND_LABELS)})")
        body = lines[1:]
        while body and not body[0].strip():
            body = body[1:]
        heading = NOTE_HEADING.match(body[0]) if body else None
        if heading is None or heading["id"] != note_id:
            raise ValueError(f"Nota {note_id}: falta el encabezado '#### {note_id} · Título'")
        title = heading["rest"]
        label = NOTE_KIND_LABELS[kind]
        if title.startswith(label) and " — " in title:
            title = title.split(" — ", 1)[1]
        return ParsedNote(note_id, kind, title.strip(), _squash("\n".join(body[1:])))
    if m := DECISION_MARKER.match(lines[0]):
        body = "\n".join(lines[1:])
        d = DECISION_BODY.search(body)
        if d is None:
            raise ValueError(f"Conclusión {m['id']}: se esperan los bloques '**Conclusión …**' y '**Siguiente paso.**'")
        return ParsedDecision(m["id"], _squash(d["conclusion"]), _squash(d["next"]))
    return None


def parse_notebook(path: Path) -> list[ParsedNote | ParsedDecision]:
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    items = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        item = parse_cell("".join(cell["source"]))
        if item is not None:
            items.append(item)
    return items


def sync_notebook(path: Path, registry: Registry | None = None) -> dict[str, int]:
    """Record every marked Markdown cell of ``path``; return counts per status."""
    registry = registry or default_registry()
    counts = {"new": 0, "revised": 0, "unchanged": 0}
    for item in parse_notebook(path):
        if isinstance(item, ParsedNote):
            _, status = registry.log_idempotent(
                "note", {"note_id": item.note_id}, {"kind": item.kind, "title": item.title, "text": item.text})
        else:
            if registry.latest("run", exp_id=item.exp_id) is None:
                warnings.warn(f"La conclusión {item.exp_id} no tiene run registrado; se ignora.")
                continue
            _, status = registry.log_idempotent(
                "decision", {"exp_id": item.exp_id}, {"conclusion": item.conclusion, "next_step": item.next_step})
        counts[status] += 1
    return counts


def note_markdown(note_id: str, kind: str, title: str, text: str) -> str:
    """Markdown cell for a note, in the format ``parse_cell`` understands."""
    return f"<!-- note: {note_id} kind={kind} -->\n#### {note_id} · {NOTE_KIND_LABELS[kind]} — {title}\n\n{text}"


def decision_markdown(exp_id: str, conclusion: str, next_step: str) -> str:
    """Markdown cell for a conclusion, in the format ``parse_cell`` understands."""
    return f"<!-- decision: {exp_id} -->\n**Conclusión {exp_id}.** {conclusion}\n\n**Siguiente paso.** {next_step}"


def sync_all(registry: Registry | None = None) -> dict[str, int]:
    total = {"new": 0, "revised": 0, "unchanged": 0}
    for path in DEFAULT_NOTEBOOKS:
        if Path(path).exists():
            for k, v in sync_notebook(path, registry).items():
                total[k] += v
    return total
