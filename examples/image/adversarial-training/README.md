# Adversarial training

A network that is harder to fool. The [adversarial](../adversarial/) example shows how little it takes to fool a network: every pixel moved a little along the sign of the loss's gradient (the fast gradient sign method, FGSM). Here two copies of one network learn the MNIST digits for one epoch, from the same weights:

- **By `fit()`:** on the images as they are.
- **By a training loop of one's own:** a Computation (`gw.ops.Computation`) whose step trains the model on each batch's images and on copies of them moved to fool it, made against the weights of that very step (Goodfellow et al., 2015). In its `call()`, `ops.predict(model, images, { "training": true })` runs the model's training pass, `ops.loss()` gives the loss that `fit()` minimizes for its outputs, `ops.weights()` gives the weights that the optimizer trains, and `ops.update()` applies the model's own optimizer (Adam) to them. The weights and the optimizer's state stay in the model, so `predict()`, `evaluate()`, `fit()` and `export()` go on from them.

Then both see 1,000 test images moved against each of them, by more and more. The copy trained on moved images is about as right on the images as they are (97.8% against 98.4% on "cuda"), and stays right on far more of the moved ones: 90.6% against 75.7% at an epsilon of 0.1, 74.6% against 30.2% at 0.2. Each of its steps does about three times the work of a step of `fit()`: a gradient with respect to the images, then two training passes.

Run it: `node examples/image/adversarial-training/main.mjs`. On a GPU both copies train on all 60,000 images in a few seconds. On the CPU they train on 6,000 of them: on one thread of `"wasm"`, 11 s by `fit()` and 38 s by the loop, and the whole example takes about 80 s.

- [main.mjs](main.mjs): the tutorial: the network's file imported twice, one copy trained by `fit()`, the other by the loop, and the accuracy of both at six values of epsilon

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadMnist()` downloads it (11 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
