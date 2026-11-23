"""Keras model factory for the binary satisfaction classifier."""

from __future__ import annotations

import keras
from keras import layers, regularizers

from .specs import ModelConfig, TrainConfig


def make_optimizer(train_cfg: TrainConfig) -> keras.optimizers.Optimizer:
    name = train_cfg.optimizer.lower()
    lr = train_cfg.learning_rate
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=lr)
    if name == "nadam":
        return keras.optimizers.Nadam(learning_rate=lr)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=lr)
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {train_cfg.optimizer}")


def build_mlp(model_cfg: ModelConfig, train_cfg: TrainConfig, input_dim: int, name: str = "mlp") -> keras.Model:
    """Fully connected network with a single sigmoid output unit.

    ``hidden_units=()`` yields logistic regression. With ``batch_norm`` each
    hidden block is Dense -> BatchNormalization -> activation. L2 weight decay,
    when enabled, applies to every kernel (hidden and output).
    """
    reg = regularizers.L2(model_cfg.l2) if model_cfg.l2 > 0 else None
    inputs = keras.Input(shape=(input_dim,), name="attributes")
    x = inputs
    for i, units in enumerate(model_cfg.hidden_units, start=1):
        x = layers.Dense(
            units,
            activation=None if model_cfg.batch_norm else model_cfg.activation,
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
        optimizer=make_optimizer(train_cfg),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="binary_accuracy")],
    )
    return model
