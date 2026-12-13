# Writes model.keras and keras.json for main.mjs: a small Keras classifier, trained a little and
# saved whole (its layers, weights and compile settings), and the probabilities it gives a few
# inputs. Run it from this folder with a Python that has Keras 3 (npm run dependency -- tensorflow
# makes one in .venvs/tensorflow/).
import json, os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import keras
from keras import layers

keras.utils.set_random_seed(0)
inputs = keras.Input((4,), name="measurements")
x = layers.Dense(8, activation="relu", name="hidden")(inputs)
model = keras.Model(inputs, layers.Dense(3, activation="softmax", name="kind")(x))
model.compile(optimizer=keras.optimizers.Adam(0.01), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
data = np.random.default_rng(0).standard_normal((60, 4)).astype(np.float32)
labels = np.argmax(data[:, :3], axis=1)
model.fit(data, labels, epochs=20, verbose=0)
model.save("model.keras")
check = np.linspace(-1, 1, 8, dtype=np.float32).reshape(2, 4)
json.dump({"inputs": check.tolist(), "probabilities": model.predict(check, verbose=0).tolist()}, open("keras.json", "w"))
