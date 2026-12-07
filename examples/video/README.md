# Video

Tasks with clips of several frames as input, one folder each. A clip is a tensor of shape `[frames, height, width]`: an image with one more dimension, time.

| Task | Also under | What it shows |
|---|---|---|
| [motion/](motion/) | Classification | which way a square moves; the same network trained on 1, 2 and 4 frames, to show why one frame is not enough, then a network of 3-D convolutions (Conv3D), which slide over the frames as well as across them, and global max pooling (GlobalMaxPooling3D), which finds a movement wherever it is: as accurate with fourteen times fewer weights |
| [slow-motion/](slow-motion/) | Regression | making up the frame between two frames (frame interpolation) with a small network slid over the frames; two simple methods to beat |
| [live-filter/](live-filter/) | Regression | a colour filter learned from single pixels, run on every frame of a video: images in and out of tensors, and in a browser, frames that never leave the GPU |

Run one with `node examples/video/<task>/main.mjs`. They draw their clips themselves, so they need no download; `live-filter/` also has a browser page, for a camera's video.
