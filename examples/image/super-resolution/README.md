# Super-resolution

A network that makes a small photo twice as large, after ESRGAN (Wang et al., 2018): a generator of residual-in-residual dense blocks without normalization, trained for the right pixels, against a relativistic discriminator, and, with `--vgg`, for the textures that a pretrained VGG19 sees. The photos are CIFAR-10's, 32 × 32, and their halves of 16 × 16.

Run it: `node examples/image/super-resolution/main.mjs`. It is meant for a GPU, where 4 epochs of 20,000 photos take about a minute (in Node, the `webgpu` package must be installed: `npm install webgpu`): 25.8 dB PSNR on test photos against 23.7 dB for each pixel repeated as 2 × 2, with edges nearly as strong as the real photos' (0.052 against 0.058, where plain enlarging has 0.040). It trains in two stages, as ESRGAN does: two epochs on the pixels alone, then two on every objective, the weights changed in between with `setObjectiveWeights()`. On the CPU it trains on 1,024 photos for one epoch, in about a minute, to show that it runs: that is too little to enlarge anything well (about 12 dB).

With the perceptual loss: `node examples/image/super-resolution/main.mjs --vgg path/to/vgg19-dcbb9e9d.pth`. The file is torchvision's VGG19, trained on ImageNet (575 MB, from `https://download.pytorch.org/models/vgg19-dcbb9e9d.pth`; the repository does not download it). Its first ten convolutions become a frozen part of the model, filled by `importWeights()` with `layout: "pytorch"`, `strict: false` and the modules' names. About 100 seconds on a GPU: 25.5 dB, the edges nearly as strong as the real photos' (0.054 against 0.058).

- [main.mjs](main.mjs): the tutorial: a sample of two inputs and no answer; dense blocks and residual scaling built by functions; `DepthToSpace`; a discriminator shared by the real and the made photo; relativistic objectives as layers (a mean over the batch inside an objective); a phase with several weighted objectives, whose weights change between two stages of training (`setObjectiveWeights()`); a metric (PSNR) of a model with phases, in `fit()`'s logs; a pretrained network as a frozen part of a model; PSNR and sharpness against plain enlarging

What differs from ESRGAN: 3 blocks in place of 23, twice the size in place of four times, VGG's features from its third group (these photos are too small for the fifth), a discriminator that learns during the first stage too, and a discriminator without batch normalization: with it (a shared layer can hold one, each path normalized with its own batch) a training in one stage gave 25.4 dB in place of 25.7, and less sharp photos.

The weights of the second stage are not ESRGAN's either (pixels 0.01, discriminator 0.005, perceptual 1), which assume a generator trained on the pixels for far longer than two epochs. Measured here, on the same 500 test photos (PSNR, and the strength of the edges, 0.058 in the real photos):

| Training, 4 epochs | Without `--vgg` | With `--vgg` |
|---|---|---|
| One stage: pixels 1, discriminator 0.005, perceptual 0.05 | 25.70 dB, 0.051 | 25.27 dB, 0.055 |
| Two stages (2 + 2 epochs), then those weights: the example | 25.77 dB, 0.052 | 25.52 dB, 0.054 |
| Two stages (2 + 2), then ESRGAN's weights, the discriminator resting in the first | 20.95 dB, 0.068 | 23.24 dB, 0.069 |
| Two stages (3 + 1), then ESRGAN's weights, the discriminator resting in the first | 16.16 dB, 0.146 | 24.46 dB, 0.061 |

With ESRGAN's weights the photos come out sharper than the real ones and further from them: the discriminator leads before the generator is good enough to follow it.

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadCifar10()` downloads it (163 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
