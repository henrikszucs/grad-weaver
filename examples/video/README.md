# Video

Tasks with clips of several frames as input, one folder each. A clip is a tensor of shape `[frames, height, width]`: an image with one more dimension, time.

| Task | Also under | What it shows |
|---|---|---|
| [motion/](motion/) | Classification | which way a square moves; the same network trained on 1, 2 and 4 frames, to show why one frame is not enough |
| [slow-motion/](slow-motion/) | Regression | making up the frame between two frames (frame interpolation) with a small network slid over the frames; two simple methods to beat |

Run one with `npm run build`, then `node examples/video/<task>/main.mjs`. Both draw their clips themselves, so they need no download.
