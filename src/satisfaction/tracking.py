"""Append-only experiment registry.

``experiments/registry.jsonl`` is the single source of truth of the design
process. Each line is one event:

* ``run``           - an experiment was trained (spec, config hash, results).
* ``spec_revision`` - the narrative of an existing experiment was edited.
* ``decision``      - conclusion drawn from an experiment and next step.
* ``note``          - project-level fact: a property of the problem, a design
                      decision, a discarded idea or a deviation.
* ``test_access``   - the final test set was loaded.

Events are never edited or deleted. Logging the same content twice is a no-op;
logging different content under the same key appends a new revision, so the
history of every idea is preserved.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

from . import config

EventType = Literal["run", "spec_revision", "decision", "note", "test_access"]
NoteKind = Literal["property", "decision", "discarded_idea", "deviation"]

NOTE_KIND_LABELS = {
    "property": "Propiedad del problema",
    "decision": "Decisión de diseño",
    "discarded_idea": "Idea descartada",
    "deviation": "Desviación / limitación",
}


def git_state(root: Path = config.PROJECT_ROOT) -> dict[str, Any]:
    """Current commit and whether tracked code/data differ from it."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", *config.CODE_PATHS_FOR_DIRTY_CHECK],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return {"commit": commit, "dirty": bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class Registry:
    def __init__(self, path: Path = config.REGISTRY_FILE):
        self.path = Path(path)

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def events(self, event: EventType | None = None, **match: Any) -> list[dict[str, Any]]:
        out = []
        for e in self.read():
            if event is not None and e["event"] != event:
                continue
            if all(e.get(k) == v for k, v in match.items()):
                out.append(e)
        return out

    def latest(self, event: EventType, **match: Any) -> dict[str, Any] | None:
        found = self.events(event, **match)
        return found[-1] if found else None

    def append(self, event: EventType, payload: dict[str, Any]) -> dict[str, Any]:
        record = {"event": event, "timestamp": _now(), "git": git_state(), **payload}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
        return record

    def log_idempotent(
        self, event: EventType, key: dict[str, Any], content: dict[str, Any]
    ) -> tuple[dict[str, Any], str]:
        """Append ``content`` under ``key`` unless the latest revision is identical.

        Returns the effective event and a status: ``new``, ``unchanged`` or ``revised``.
        """
        previous = self.latest(event, **key)
        if previous is not None and all(previous.get(k) == v for k, v in content.items()):
            return previous, "unchanged"
        revision = 1 if previous is None else previous.get("revision", 1) + 1
        record = self.append(event, {**key, "revision": revision, **content})
        return record, "new" if previous is None else "revised"


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):  # numpy scalars
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


def default_registry() -> Registry:
    return Registry(config.REGISTRY_FILE)


# -- notebook-facing helpers -------------------------------------------------

def show_markdown(text: str) -> None:
    """Render Markdown inside Jupyter, plain text elsewhere."""
    try:
        from IPython import get_ipython
        from IPython.display import Markdown, display

        if get_ipython() is not None:
            display(Markdown(text))
            return
    except ImportError:
        pass
    print(text)


def _status_suffix(status: str, revision: int) -> str:
    return {"new": "registrado", "unchanged": "ya registrado, sin cambios", "revised": f"revisión {revision}"}[status]


def log_note(
    note_id: str,
    title: str,
    text: str,
    kind: NoteKind = "property",
    registry: Registry | None = None,
    show: bool = True,
) -> None:
    """Record a project-level fact, decision, discarded idea or deviation."""
    if kind not in NOTE_KIND_LABELS:
        raise ValueError(f"kind must be one of {list(NOTE_KIND_LABELS)}")
    registry = registry or default_registry()
    record, status = registry.log_idempotent(
        "note", {"note_id": note_id}, {"kind": kind, "title": title, "text": text}
    )
    if show:
        show_markdown(
            f"> **{note_id} · {NOTE_KIND_LABELS[kind]} — {title}** "
            f"*({_status_suffix(status, record['revision'])})*\n>\n> {text}"
        )


def log_decision(
    exp_id: str,
    conclusion: str,
    next_step: str,
    registry: Registry | None = None,
    show: bool = True,
) -> None:
    """Record what was learnt from ``exp_id`` and what will be tried next."""
    registry = registry or default_registry()
    if registry.latest("run", exp_id=exp_id) is None:
        raise KeyError(f"{exp_id} has no registered run; train it before concluding on it")
    record, status = registry.log_idempotent(
        "decision", {"exp_id": exp_id}, {"conclusion": conclusion, "next_step": next_step}
    )
    if show:
        show_markdown(
            f"**Conclusión {exp_id}** *({_status_suffix(status, record['revision'])})*: {conclusion}\n\n"
            f"**Siguiente paso:** {next_step}"
        )


def iter_runs(registry: Registry | None = None) -> Iterable[dict[str, Any]]:
    """Latest ``run`` event per experiment, in first-registration order.

    The narrative (diagnosis, hypothesis, change) reflects the latest
    ``spec_revision`` of each experiment; the original stays in the registry.
    """
    registry = registry or default_registry()
    latest: dict[str, dict[str, Any]] = {}
    for e in registry.events("run"):
        latest[e["exp_id"]] = dict(e)
    for rev in registry.events("spec_revision"):
        if rev["exp_id"] in latest:
            latest[rev["exp_id"]].update(rev["current"])
    return latest.values()
