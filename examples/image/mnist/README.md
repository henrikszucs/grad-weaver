# MNIST

Recognise handwritten digits: 70,000 grey images of 28 × 28 pixels, each one of the digits 0 to 9, written by about 500 people. A small convolutional network recognises about 98.8% of the 10,000 test images after three epochs; a network of Dense layers alone gets about 97.4%.

Run it: `npm run build`, then `node examples/image/mnist/main.mjs`. On a GPU it trains in about 3 seconds (in Node, the `webgpu` package must be installed: `npm install webgpu`). The CPU is much slower, so there the tutorial trains on 6,000 of the images for one epoch and measures on 2,000 test images, which takes under two minutes and gets about 94% right.

- [main.mjs](main.mjs): the tutorial: a convolutional network, training on the GPU where there is one, the accuracy per digit, the most common mistakes, and the digits it got wrong drawn as text

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadMnist()` downloads it (11 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
