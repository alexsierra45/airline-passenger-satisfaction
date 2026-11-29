import dataclasses

import numpy as np
import pytest

from satisfaction.data import DataSplit, DevData
from satisfaction.specs import ExperimentSpec, ModelConfig, TrainConfig, config_diff
from satisfaction.tracking import Registry, log_decision, log_note
from satisfaction.training import ExperimentConflictError, run_experiment


@pytest.fixture
def tiny_data():
    rng = np.random.default_rng(0)
    x = rng.random((200, 5), dtype=np.float32)
    t = (x[:, 0] > 0.5).astype("float32")
    split = lambda name, s: DataSplit(name, x[s], t[s], np.arange(200)[s])  # noqa: E731
    return DevData(split("train", slice(0, 160)), split("dev", slice(160, 200)),
                   [f"f{i}" for i in range(5)], "datafp", "splitfp")


@pytest.fixture
def spec():
    return ExperimentSpec(
        exp_id="T01", name="tiny", cycle=0, phase="baseline", parent=None,
        diagnosis="-", hypothesis="-", change="-",
        model=ModelConfig(hidden_units=(4,)), train=TrainConfig(epochs=2, batch_size=32), seeds=(0,),
    )


def _run(spec, data, tmp_path, registry):
    return run_experiment(spec, data, registry=registry, runs_dir=tmp_path / "runs",
                          show=False, plot=False, export_figure=False)


def test_run_is_cached_and_registered_once(tiny_data, spec, tmp_path):
    registry = Registry(tmp_path / "registry.jsonl")
    first = _run(spec, tiny_data, tmp_path, registry)
    second = _run(spec, tiny_data, tmp_path, registry)
    assert not first.cached and second.cached
    assert len(registry.events("run")) == 1
    assert registry.events("spec_revision") == []  # unchanged narrative is not a revision
    assert second.summary == first.summary


def test_same_id_with_different_config_is_rejected(tiny_data, spec, tmp_path):
    registry = Registry(tmp_path / "registry.jsonl")
    _run(spec, tiny_data, tmp_path, registry)
    changed = dataclasses.replace(spec, model=ModelConfig(hidden_units=(8,)))
    with pytest.raises(ExperimentConflictError):
        _run(changed, tiny_data, tmp_path, registry)


def test_narrative_revision_is_kept(tiny_data, spec, tmp_path):
    registry = Registry(tmp_path / "registry.jsonl")
    _run(spec, tiny_data, tmp_path, registry)
    _run(dataclasses.replace(spec, hypothesis="nueva hipótesis"), tiny_data, tmp_path, registry)
    revisions = registry.events("spec_revision")
    assert len(revisions) == 1 and revisions[0]["previous"]["hypothesis"] == "-"
    from satisfaction.tracking import iter_runs
    assert [r["hypothesis"] for r in iter_runs(registry)] == ["nueva hipótesis"]


def test_child_records_changed_fields(tiny_data, spec, tmp_path):
    registry = Registry(tmp_path / "registry.jsonl")
    _run(spec, tiny_data, tmp_path, registry)
    child = dataclasses.replace(spec, exp_id="T02", name="wider", parent="T01",
                                model=ModelConfig(hidden_units=(8,)))
    _run(child, tiny_data, tmp_path, registry)
    run = registry.latest("run", exp_id="T02")
    assert run["changed_fields"] == [{"field": "model.hidden_units", "from": [4], "to": [8]}] or \
        run["changed_fields"] == [{"field": "model.hidden_units", "from": (4,), "to": (8,)}]
    assert config_diff(spec, child)[0]["field"] == "model.hidden_units"


def test_notes_and_decisions_are_idempotent_with_revisions(tiny_data, spec, tmp_path):
    registry = Registry(tmp_path / "registry.jsonl")
    log_note("N1", "t", "a", registry=registry, show=False)
    log_note("N1", "t", "a", registry=registry, show=False)
    log_note("N1", "t", "b", registry=registry, show=False)
    notes = registry.events("note")
    assert [n["revision"] for n in notes] == [1, 2]
    with pytest.raises(KeyError):
        log_decision("T01", "c", "n", registry=registry, show=False)
    _run(spec, tiny_data, tmp_path, registry)
    log_decision("T01", "c", "n", registry=registry, show=False)
    log_decision("T01", "c", "n", registry=registry, show=False)
    assert len(registry.events("decision")) == 1
