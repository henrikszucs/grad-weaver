# Adversarial images

What a trained network looks at, and how little it takes to fool it. A small convolutional network learns the MNIST digits for one epoch. Then a Computation (`gw.ops.Computation`) runs it with `ops.predict()` and takes gradients through it, with respect to the image rather than the weights:

- **A saliency map:** the size of the gradient of the image's own digit's score at each pixel, which shows the pixels that move the answer most.
- **Adversarial images (FGSM, the fast gradient sign method):** every pixel moved by a small step, epsilon, along the sign of the loss's gradient. At an epsilon of 0.1 (a tenth of the way from black to white) the images look the same to us, and the network gets about a quarter of them wrong; at 0.2, most of them.

Run it: `node examples/image/adversarial/main.mjs`. On a GPU it trains on all 60,000 images in a few seconds. On the CPU it trains on 6,000 of them, which takes about 25 seconds on one thread and gets about 95% right before the attack.

- [main.mjs](main.mjs): the tutorial: the network trained, a Computation that names it in its option `models`, the accuracy at five values of epsilon, and one image drawn as text beside its moved copy and its saliency map

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadMnist()` downloads it (11 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
