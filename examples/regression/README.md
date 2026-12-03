# Regression

The answer is a number, or many numbers, such as the pixels of an image. The last layer has no activation, so it can give any number, and the loss is usually the mean squared error.

| Task | Data | What it shows |
|---|---|---|
| [house-prices/](house-prices/) | houses and their prices | scaling inputs and answers, the error in euros, a learning rate that falls, a simple guess to beat |
| [image/denoising/](../image/denoising/) | noisy images | the clean pixels from a small network slid over the image, PSNR, a blur to beat |
| [video/slow-motion/](../video/slow-motion/) | frames of a moving ball | the frame between two frames, two simple methods to beat |
| [video/live-filter/](../video/live-filter/) | colours, then video frames | a colour filter learned from single pixels, run on whole frames, on the GPU in a browser |

Run one with `node examples/<category>/<task>/main.mjs`, for example `node examples/regression/house-prices/main.mjs`. These tasks make up their data, so they need no download.
