# A generative adversarial network

Two networks trained against each other on the MNIST digits: a generator that draws digits from 64 random numbers, and a discriminator that tells its drawings from real digits. One model with two `phases`, each with its own objective and optimizer.

Run it: `node examples/image/gan/main.mjs`. It is meant for a GPU, where 8 epochs of the 60,000 images take about 45 seconds (in Node, the `webgpu` package must be installed: `npm install webgpu`) and many of the eight pictures it draws are digits. On the CPU it trains on 1,024 images for 2 epochs, in about 20 seconds, to show that it runs: what it draws there is not yet digits.

- [main.mjs](main.mjs): the tutorial: a sample of two inputs and no answer; a generator of transposed convolutions; a discriminator whose layers are shared by a real image and a drawn one (`share()`); the two objectives as custom layers; `phases` with `trains` by layer name; reading the two losses; averaged weights (`ema`) for drawing

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadMnist()` downloads it (11 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
