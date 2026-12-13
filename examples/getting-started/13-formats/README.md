# Formats

Other tools' files, both ways. A model trained in GradWeaver goes out to ONNX and comes back, predicting the same values bit for bit, and out to Keras (`.keras`) and TensorFlow.js (`model.json`). A Keras model comes in whole from its `.keras`: its layers become GradWeaver's, it predicts what Keras predicted, and it trains on with the file's own optimizer. A PyTorch state dict (`.pt`, what `torch.save()` writes) is looked into with `gw.data.readTensors()` and loaded into the same network built here.

Run it: `node examples/getting-started/13-formats/main.mjs`. It takes a few seconds, and needs no Python: the files it reads are committed.

- [main.mjs](main.mjs): the tutorial: `export()` with `"format": "onnx"`, `"keras"` and `"tfjs"`, `gw.model.import()` of the ONNX file and of the `.keras`, `fit()` of the imported Keras model, `readTensors()` and `importWeights()` with `"layout": "pytorch"` of the `.pt`
- [make_keras.py](make_keras.py): the Keras side, which made `model.keras` (a small classifier, trained a little, saved whole) and `keras.json` (a few inputs and the probabilities Keras gave them); it needs Keras 3
- [make_pytorch.py](make_pytorch.py): the PyTorch side, which made `model.pt` (a small network's state dict) and `pytorch.json` (a few inputs and its scores); it needs PyTorch

The website's [Model import](../../../docs/website/pages/docs/import.html) and [Model export](../../../docs/website/pages/docs/export.html) pages say what each format holds and what GradWeaver reads of it.
