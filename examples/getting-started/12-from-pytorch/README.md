# From PyTorch

A network trained in PyTorch, carried on in GradWeaver. PyTorch trains a small convolutional network to tell three kinds of signal apart (sine, square, sawtooth) and saves its weights as a safetensors file. GradWeaver builds the same network, loads the weights in PyTorch's layout, checks that it gives the scores PyTorch gave, and fine-tunes it on the signals of a new sensor, which it tells apart badly at first.

Run it: `node examples/getting-started/12-from-pytorch/main.mjs`. It takes about 10 seconds, and needs no Python: the files it reads are committed.

- [main.mjs](main.mjs): the tutorial: the network built again with PyTorch's settings (padding, the normalizations' epsilon, channels last), `importWeights()` with `"layout": "pytorch"` and `names`, the predictions compared, then fine-tuning on 300 signals, beside training on them from the start
- [train.py](train.py): the PyTorch side, which made the two files: `python examples/getting-started/12-from-pytorch/train.py` makes them again (it needs `torch` and `safetensors`)
- [model.safetensors](model.safetensors): the weights, as PyTorch's `state_dict()` holds them (keys `0.weight`, `1.running_mean`, ...)
- [check.json](check.json): eight signals and the scores PyTorch gave them

The signals are made up, from a seed. The website's [Import from PyTorch](../../../docs/website/pages/docs/import/pytorch.html) page lists the modules whose weights convert, and the settings to match.
