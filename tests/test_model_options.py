import json
from dataclasses import replace

import numpy as np
import pytest

from satisfaction import config
from satisfaction.data import load_dev_splits
from satisfaction.models import build_mlp, make_optimizer
from satisfaction.specs import ModelConfig, TrainConfig
from satisfaction.training import load_spec


def test_config_hashes_of_registered_runs_are_stable():
    """Adding config fields must not change the hash of earlier experiments."""
    data = load_dev_splits()
    stored = sorted(config.RUNS_DIR.glob("*/spec.json"))
    assert stored, "no registered runs to check"
    for path in stored:
        saved = json.loads(path.read_text())
        spec = load_spec(saved["spec"]["exp_id"])
        assert spec.config_hash(data.data_fingerprint, data.splits_fingerprint) == saved["config_hash"], path


@pytest.mark.parametrize("train_cfg", [
    TrainConfig(optimizer="adamw", weight_decay=1e-2),
    TrainConfig(optimizer="sgd", learning_rate=1e-2),
    TrainConfig(optimizer="rmsprop"),
    TrainConfig(lr_decay_rate=0.97),
])
def test_optimizer_options_build(train_cfg):
    model = build_mlp(ModelConfig(hidden_units=(4,)), train_cfg, input_dim=3, steps_per_epoch=10)
    assert model.count_params() > 0


def test_lr_decay_is_per_epoch_staircase():
    opt = make_optimizer(TrainConfig(lr_decay_rate=0.5), steps_per_epoch=10)
    schedule = opt.learning_rate if callable(opt.learning_rate) else opt._learning_rate
    assert float(schedule(9)) == pytest.approx(1e-3)
    assert float(schedule(10)) == pytest.approx(5e-4)


def test_weight_decay_requires_adamw():
    with pytest.raises(ValueError):
        make_optimizer(TrainConfig(weight_decay=1e-2))


def test_batch_norm_dense_has_no_bias():
    model = build_mlp(ModelConfig(hidden_units=(4,), batch_norm=True), TrainConfig(), input_dim=3)
    assert model.get_layer("hidden_1").use_bias is False


def test_standardization_uses_train_statistics_only():
    rng = np.random.default_rng(0)
    train = rng.normal(5.0, 2.0, size=(500, 3)).astype("float32")
    model = build_mlp(ModelConfig(hidden_units=(4,), input_normalization="standardize"), TrainConfig(),
                      input_dim=3, adapt_data=train)
    norm = model.get_layer("standardize")
    np.testing.assert_allclose(np.ravel(norm.mean), train.mean(axis=0), rtol=1e-4)
