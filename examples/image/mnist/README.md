# MNIST

Recognise handwritten digits: 70,000 grey images of 28 × 28 pixels, each one of the digits 0 to 9, written by about 500 people. A network of two Dense layers recognises about 97% of the 10,000 test images after five epochs.

Run it: `npm run build`, then `node examples/image/mnist/main.mjs`. On a GPU it trains in a few seconds (in Node, the `webgpu` package must be installed: `npm install webgpu`); on the CPU it takes about two minutes.

- [main.mjs](main.mjs): the tutorial: training on the GPU where there is one, the accuracy per digit, the most common mistakes, and the digits it got wrong drawn as text

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm install` fills; `loadMnist()` downloads it (11 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
