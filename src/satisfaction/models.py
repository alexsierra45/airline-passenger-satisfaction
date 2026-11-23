"""Keras model factory for the binary satisfaction classifier."""

from __future__ import annotations

import keras
from keras import layers, regularizers

from .specs import ModelConfig, TrainConfig


def make_optimizer(train_cfg: TrainConfig, steps_per_epoch: int = 1) -> keras.optimizers.Optimizer:
    """Optimizer with optional exponential learning-rate decay.

    The decay is applied once per epoch (``staircase``):
    ``lr_k = lr_0 * rate ** floor(k / steps_per_epoch)`` (clase 2.2).
    """
    name = train_cfg.optimizer.lower()
    lr = train_cfg.learning_rate
    if train_cfg.lr_decay_rate is not None:
        lr = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=train_cfg.learning_rate,
            decay_steps=steps_per_epoch,
            decay_rate=train_cfg.lr_decay_rate,
            staircase=True,
        )
    if train_cfg.weight_decay and name != "adamw":
        raise ValueError("weight_decay solo se usa con optimizer='adamw'")
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=lr)
    if name == "adamw":
        return keras.optimizers.AdamW(learning_rate=lr, weight_decay=train_cfg.weight_decay)
    if name == "nadam":
        return keras.optimizers.Nadam(learning_rate=lr)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=lr)
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {train_cfg.optimizer}")


def build_mlp(model_cfg: ModelConfig, train_cfg: TrainConfig, input_dim: int, name: str = "mlp",
              adapt_data=None, steps_per_epoch: int = 1) -> keras.Model:
    """Fully connected network with a single sigmoid output unit.

    ``hidden_units=()`` yields logistic regression. With ``batch_norm`` each
    hidden block is Dense (no bias, BN supplies the offset beta) ->
    BatchNormalization -> activation. L2 weight decay, when enabled, applies to
    every kernel (hidden and output). With ``input_normalization="standardize"``
    a Normalization layer adapted on ``adapt_data`` (the TRAIN split only)
    applies the same mu and sigma to every set.
    """
    reg = regularizers.L2(model_cfg.l2) if model_cfg.l2 > 0 else None
    inputs = keras.Input(shape=(input_dim,), name="attributes")
    x = inputs
    if model_cfg.input_normalization == "standardize":
        if adapt_data is None:
            raise ValueError("input_normalization='standardize' requiere adapt_data (partición de train)")
        norm = layers.Normalization(name="standardize")
        norm.adapt(adapt_data)
        x = norm(x)
    elif model_cfg.input_normalization != "none":
        raise ValueError(f"input_normalization desconocida: {model_cfg.input_normalization}")
    for i, units in enumerate(model_cfg.hidden_units, start=1):
        x = layers.Dense(
            units,
            activation=None if model_cfg.batch_norm else model_cfg.activation,
            use_bias=not model_cfg.batch_norm,
            kernel_initializer=model_cfg.initializer,
            kernel_regularizer=reg,
            name=f"hidden_{i}",
        )(x)
        if model_cfg.batch_norm:
            x = layers.BatchNormalization(name=f"bn_{i}")(x)
            x = layers.Activation(model_cfg.activation, name=f"act_{i}")(x)
        if model_cfg.dropout > 0:
            x = layers.Dropout(model_cfg.dropout, name=f"dropout_{i}")(x)
    outputs = layers.Dense(1, activation="sigmoid", kernel_regularizer=reg, name="satisfaction")(x)

    model = keras.Model(inputs, outputs, name=name)
    model.compile(
        optimizer=make_optimizer(train_cfg, steps_per_epoch),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="binary_accuracy")],
    )
    return model
