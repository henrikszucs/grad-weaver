# Live filter

A small network learns a colour filter, a film look (warm tones, a gentle S-curve of contrast, lifted blacks), from 2000 colours and what the filter makes of them, and then filters every frame of a video. It shows:

- **Images in and out of tensors.** `gw.data.Tensor.fromPixels([frame])` makes a tensor of a frame's colours, `[1, height, width, 3]`, three numbers from 0 to 255 a pixel, as a canvas stores them; `tensor.toPixels(target)` writes a result back into pixels. The network divides by 255 first and multiplies by 255 last.
- **Training on pixels, running on frames.** A Dense layer works on the last axis, a pixel's three colours, whatever comes before it. The network is trained on single pixels (`[3]`), and a second network of the same named layers, for whole frames (`[height, width, 3]`), takes its weights with `importWeights()`.
- **Resizing as it goes in.** `fromPixels(frame, { "size": [240, 320], "fit": "cover" })` makes any frame the size a network takes, bilinear, its middle kept where the shapes differ; the page makes the camera's frames 320 by 240 this way, so one network serves every source.
- **A frame that never leaves the GPU.** On a GPU resource, `fromPixels()` puts the frame into the GPU's memory, `predict()` leaves its result there since its input is there, and `toPixels()` draws it into the canvas there. In the browser page, the resource computes on the canvas's own GPU device (WebGPU) or context (WebGL), so nothing comes back to JavaScript.

## Run it

In Node, on a frame drawn from a seed (no download, no camera):

```sh
node examples/video/live-filter/main.mjs
```

It trains on the CPU in a second or two, filters the frame on the host and compares it with the filter itself, then, where `"auto"` finds a GPU, filters it there too.

In a browser, on an animation or your camera:

```sh
node examples/getting-started/06-platforms/serve.mjs
```

then open <http://localhost:8080/examples/video/live-filter/>. The page trains on the CPU, then filters each frame on WebGPU where the browser has it, else WebGL 2 or 1, else the CPU, and shows the frames a second. "Use the camera" switches to your camera (the browser asks first).

## Files

- `model.mjs`: the filter, the network, its training, and the network for frames; shared by both.
- `main.mjs`: the tutorial, in Node.
- `index.html` and `page.mjs`: the browser page.
