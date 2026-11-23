import numpy as np
import pytest

from satisfaction import config
from satisfaction.data import (
    HoldoutAlreadyUsedError,
    load_dev_splits,
    load_test_split,
    make_or_load_splits,
    verify_checksums,
)
from satisfaction.tracking import Registry


def test_checksums_match_frozen_data():
    assert verify_checksums()


def test_splits_are_disjoint_and_cover_dataset():
    idx = make_or_load_splits()["indices"]
    train, dev, test = (set(idx[k]) for k in ("train", "dev", "test"))
    assert not (train & dev or train & test or dev & test)
    assert len(train | dev | test) == 25893


def test_split_sizes_are_80_10_10():
    sizes = make_or_load_splits()["sizes"]
    total = sum(sizes.values())
    assert abs(sizes["train"] - 0.8 * total) <= 1
    assert abs(sizes["dev"] - 0.1 * total) <= 1
    assert abs(sizes["test"] - 0.1 * total) <= 1


def test_splits_are_stratified():
    data = load_dev_splits()
    assert abs(data.train.positive_rate - data.dev.positive_rate) < 0.005


def test_dev_data_never_contains_test_rows():
    data = load_dev_splits()
    test_rows = set(make_or_load_splits()["indices"]["test"])
    assert not test_rows & set(data.train.index.tolist())
    assert not test_rows & set(data.dev.index.tolist())


def test_test_access_is_logged_and_guarded(tmp_path):
    registry = Registry(tmp_path / "registry.jsonl")
    test = load_test_split("unit test", registry=registry)
    assert test.n == make_or_load_splits()["sizes"]["test"]
    assert len(registry.events("test_access")) == 1
    with pytest.raises(HoldoutAlreadyUsedError):
        load_test_split("second look", registry=registry)
    load_test_split("forced", allow_repeat=True, registry=registry)
    assert [e["repeat"] for e in registry.events("test_access")] == [False, True]


def test_features_scaled_to_unit_interval():
    data = load_dev_splits()
    assert np.all(data.train.x >= 0) and np.all(data.train.x <= 1)
    assert data.input_dim == 27
    assert config.BAYES_ERROR == 0.03
