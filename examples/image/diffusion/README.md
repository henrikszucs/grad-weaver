# A diffusion model

A network that learns to take noise out of MNIST digits, and then draws digits that no one wrote: it starts from pure noise and takes the noise out in 40 steps. A small U-Net (377,761 weights) that is told how noisy its input is.

Run it: `node examples/image/diffusion/main.mjs`. It is meant for a GPU, where 12 epochs of the 60,000 images take about two minutes (in Node, the `webgpu` package must be installed: `npm install webgpu`) and most of what it draws are digits. On the CPU it trains on 1,024 images for 2 epochs, in about two minutes, to show that it runs: what it draws there is not yet digits.

- [main.mjs](main.mjs): the tutorial: images mixed with noise by the dataset's loader, new noise every epoch; the time as sines and cosines, given to every block; a U-Net of residual blocks with group normalization, built by functions; custom layers; an optimizer that keeps averaged weights (`ema`); the sampling loop (DDIM), its step a Computation (`gw.ops.Computation`) that runs where the network's outputs are, so that nothing is read back until the picture is done: 3.7 ms a step on `"cuda"` (the RTX 3090, 2026-12-28; the mean of the 40 steps, the first prediction of 8 pictures included), where reading the outputs back and the step in JavaScript took 18.9, with the same pictures drawn; and the same noise drawn with the averaged weights and with the last ones

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadMnist()` downloads it (11 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
