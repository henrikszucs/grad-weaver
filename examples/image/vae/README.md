# A variational autoencoder

A network that learns to describe each MNIST digit with two numbers, and to draw a digit from two numbers. After training, the half that draws is used on its own: every pair of numbers around 0 gives a digit, most of which no one wrote.

Run it: `node examples/image/vae/main.mjs`. On a GPU it trains on the 60,000 images for 15 epochs in about 40 seconds (in Node, the `webgpu` package must be installed: `npm install webgpu`); on the CPU, on 20,000 of them for 6 epochs in about 30 seconds.

- [main.mjs](main.mjs): the tutorial: an encoder that gives a mean and a spread, a custom layer that draws the code from them with `context.randomNormal()` and adds the Kullback-Leibler term with `context.addLoss()`, test images drawn again, and the decoder as a model of its own (`getWeights()`, `setWeights()`) that draws a map of the codes as text

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadMnist()` downloads it (11 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
