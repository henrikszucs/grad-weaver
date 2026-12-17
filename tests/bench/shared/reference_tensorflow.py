"""The benchmarks of tests/bench/ in TensorFlow, with Keras (see reference.py): the models of
workloads.mjs, with GradWeaver's initializers (He-normal untruncated, as GradWeaver's; Glorot for
each attention projection as a matrix of its own), epsilons and optimizer settings, trained in
float32 (no TF32 on an NVIDIA GPU) with model.fit() on arrays in host memory, as Keras is used, and
without XLA (jit_compile=False), as PyTorch runs eagerly. Classes are one-hot targets, as
GradWeaver's. On native Windows, TensorFlow 2.11 and later have no GPU.
"""

import os
import sys
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402


def version():
    return tf.__version__


def missing():
    if sys.platform == "win32":
        return "no GPU: TensorFlow has none on native Windows since 2.11"
    return "no GPU that TensorFlow can use here"


def configure(threads):
    """Limits TensorFlow to `threads` CPU threads, which it only takes before it starts."""
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(threads)


def devices(wanted, threads=None):
    found = []
    if "gpu" in wanted and threads is None and tf.config.list_physical_devices("GPU"):
        found.append({"device": "/GPU:0", "describe": {"device": "gpu", "name": tf.config.experimental.get_device_details(tf.config.list_physical_devices("GPU")[0]).get("device_name")}})
    if "cpu" in wanted:
        found.append({"device": "/CPU:0", "describe": {"device": "cpu", "threads": threads or os.cpu_count()}})
    return found


def he_normal():
    return keras.initializers.VarianceScaling(2.0, "fan_in", "untruncated_normal")


class PositionEmbedding(keras.layers.Layer):
    """Adds a vector learned for each position of a sequence."""

    def build(self, shape):
        self.table = self.add_weight(shape=tuple(shape[1:]), initializer=keras.initializers.RandomUniform(-0.05, 0.05))

    def call(self, x):
        return x + self.table


def gelu(x):
    return keras.activations.gelu(x, approximate=True)


def transformer(spec):
    settings = spec["benchmark"]["transformer"]
    width, heads = settings["width"], settings["heads"]
    norm = lambda: keras.layers.LayerNormalization(epsilon=1e-3)  # noqa: E731
    inputs = keras.Input(shape=(settings["context"],), dtype="int32")
    x = PositionEmbedding()(keras.layers.Embedding(spec["outputs"], width, embeddings_initializer=keras.initializers.RandomUniform(-0.05, 0.05))(inputs))
    # Each projection is width x width here: Glorot's limit for such a matrix (Keras would count
    # the fans of its kernels of three axes as a convolution's).
    glorot = keras.initializers.RandomUniform(-(6 / (2 * width)) ** 0.5, (6 / (2 * width)) ** 0.5)
    for _ in range(settings["blocks"]):
        normed = norm()(x)
        x = keras.layers.Add()([x, keras.layers.MultiHeadAttention(heads, width // heads, kernel_initializer=glorot)(normed, normed, use_causal_mask=True)])
        hidden = keras.layers.Dense(4 * width, activation=gelu, kernel_initializer=he_normal())(norm()(x))
        x = keras.layers.Add()([x, keras.layers.Dense(width, kernel_initializer=he_normal())(hidden)])
    outputs = keras.layers.Dense(spec["outputs"], kernel_initializer=he_normal())(norm()(x))
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.AdamW(0.003, weight_decay=0.004, epsilon=1e-7), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), jit_compile=False)
    return model


def network(spec):
    benchmark = spec["benchmark"]
    inputs = keras.Input(shape=tuple(spec["shape"]))
    x = inputs
    for filters in benchmark.get("filters", []):
        x = keras.layers.Conv2D(filters, 3, padding="same", activation="relu", kernel_initializer=he_normal())(x)
        x = keras.layers.MaxPooling2D()(x)
    if benchmark.get("filters"):
        x = keras.layers.Flatten()(x)
    for units in benchmark["hidden"]:
        x = keras.layers.Dense(units, activation="relu", kernel_initializer=he_normal())(x)
    outputs = keras.layers.Dense(spec["outputs"], kernel_initializer=he_normal())(x)
    model = keras.Model(inputs, outputs)
    loss = "mean_squared_error" if spec["kind"] == "regression" else keras.losses.CategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=keras.optimizers.Adam(0.001, epsilon=1e-7), loss=loss, jit_compile=False)
    return model


def measure(spec, arrays, device):
    """Trains on a device and times it: { msPerStep, samplesPerSecond, answers }."""
    tf.config.experimental.enable_tensor_float_32_execution(False)
    keras.utils.set_random_seed(0)
    batch, warmup, steps = spec["benchmark"]["batch"], spec["warmup"], spec["steps"]
    x, y = arrays["trainX"], arrays["trainY"]
    with tf.device(device["device"]):
        model = (transformer if spec["kind"] == "tokens" else network)(spec)
        model.fit(x[:warmup * batch], y[:warmup * batch], batch_size=batch, epochs=1, shuffle=True, verbose=0)
        times = []
        for _ in range(spec["runs"]):
            start = time.perf_counter()
            model.fit(x[warmup * batch:steps * batch], y[warmup * batch:steps * batch], batch_size=batch, epochs=1, shuffle=True, verbose=0)
            times.append((time.perf_counter() - start) * 1000 / (steps - warmup))
        answers = model.predict(arrays["testX"], batch_size=batch, verbose=0)
    ms = float(np.median(times))
    return {"msPerStep": ms, "samplesPerSecond": batch / ms * 1000, "answers": answers}
