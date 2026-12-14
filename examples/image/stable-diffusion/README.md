# Stable Diffusion

Stable Diffusion 1.5 (Rombach et al., 2022), pretrained: a sentence in, a picture of 512 × 512 pixels out. Nothing is trained here. Three networks come from their ONNX files as models that predict: CLIP's text encoder (123 million weights), a U-Net (860 million) and the decoder of an autoencoder (50 million); the sampling loop between them is JavaScript.

Run it: `node examples/image/stable-diffusion/main.mjs <folder> "a watercolor painting of a lighthouse at sunset"`, with `--steps 25`, `--seed 7` and `--out picture.png` if wanted. The picture is written as a PNG and its path printed. A seed and a sentence always give the same picture.

- [main.mjs](main.mjs): the tutorial: `gw.model.import()` of ONNX files, one with 3.4 GB of weights in a file beside it, read from a `Blob`; `shapes` for the sizes a file leaves open and `outputs` for the one output wanted; CLIP's tokenizer; a model disposed before the next is imported; the noise schedule; classifier-free guidance as two predictions that overlap; a DDIM step on values read back; a PNG written by hand

## The model's files

`<folder>` holds the files as [onnx-community/stable-diffusion-v1-5-ONNX](https://huggingface.co/onnx-community/stable-diffusion-v1-5-ONNX) has them (the float32 ones), 4.2 GB together. The example does not download them, and the repository does not hold them:

```
tokenizer/vocab.json, tokenizer/merges.txt
text_encoder/model.onnx          492 MB
unet/model.onnx, unet/weights.pb   1 MB and 3.4 GB
vae_decoder/model.onnx           198 MB
```

Each is at `https://huggingface.co/onnx-community/stable-diffusion-v1-5-ONNX/resolve/main/<path>`. The model is under the CreativeML OpenRAIL-M license, which says what its pictures may not be used for: read it on the model's page before using them.

## What it needs

A GPU, in practice. In Node, the `webgpu` package must be installed (`npm install webgpu`).

| Backend | What happens |
|---|---|
| `"webgpu"` | A picture in 24 s on an RTX 3090 (25 steps): the U-Net imported in 10 s, the first step 2.7 s (it compiles the shaders), then 0.37 s a step, the decoder 0.9 s. The device holds 5.5 GB during the loop (3.4 GB of weights), the process 1 GB (4 GB for a moment, while the weights are imported). Tried on this one GPU, with 24 GB |
| `"wasm"` | The text encoder (0.5 s) and the decoder (43 s, 8 threads) run. The U-Net did not when this was measured: one WebAssembly memory ends at 4 GB, the weights take 3.4 of them, and the first step failed with `OutOfMemoryError: Resource "wasm_1" could not allocate 536870912 bytes`. A `"wasm"` resource has several memories since then (a made-up network of 5 GiB of weights predicts there, `tests/bench/wasm-memory.mjs`); the U-Net has not been tried on it again |
| `"js"` | Everything runs, on one thread: a prediction of the U-Net takes four to six minutes, so a picture of 25 steps takes about four hours |

The backend is `"auto"`: the GPU where there is one. Without one it picks `"wasm"`, and the example stops at the U-Net with the error above.

The pictures are ONNX Runtime's: the same sentence, seed and steps through the same files in ONNX Runtime, with this loop's arithmetic in NumPy, give a picture that differs in 0.5% of the pixels by 1 of 255 (76 dB PSNR). ONNX Runtime is faster: 0.17 s a step on the same GPU (DirectML), and 3.1 s on the CPU (a 12700KF).

## What is not as usual

- The two predictions of a step (beside no sentence, and beside the prompt) are two calls with a batch of one, not one call with a batch of two: the U-Net's attention over the 4,096 positions of the latents makes a table of 8 × 4,096 × 4,096 scores for each sample, whose softmax takes most of a step here, and far more than twice as long for two samples (0.71 s for a batch of two against 0.19 s for one).
- The text encoder's second output (one vector for the sentence) is not imported: Stable Diffusion does not use it, and the file computes it by picking rows across the batch, which the import does not read. `"outputs": ["last_hidden_state"]` leaves it out.
- The sampler is DDIM (Song et al., 2020) with the model's own settings (1,000 training levels, betas from 0.00085 to 0.012 evenly in their square root, every 40th level for 25 steps), guidance 7.5. The random numbers are the example's own, so a seed gives another picture here than in other programs.
- No safety checker runs, and no negative prompt is taken (the empty sentence is its place).
