# Plan: The dataset cache, on the GPU and the host

**Status:** implemented (2026-12-03).
**Date:** 2026-12-03

## Goal

A `Dataset` keeps loaded samples up to `cacheMemory` bytes, where the loader put them, counted by their elements and their dtype's bits ([the plan of tensors on a resource](done/2026-12-03-tensors-on-resources.md), step 2). Two things are missing: the count is not what a place really allocates (a GPU holds an int8 in 32 bits, WebGL 1 a float32 in a 16-byte texel), and a loader that makes host tensors, as most do, never has its samples kept on the GPU, so every epoch uploads every batch again.

```js
const dataset = new gw.data.Dataset(loader, { "batch": 64, "cacheMemory": { "host": "512MB", "gpu": "2GB" } });
await model.fit(dataset, { "epochs": 20 });   // after the first epoch, no loader calls and no uploads, while 2 GB hold them
```

## Design

- **`cacheMemory: size | { host, gpu }`** (decision 1): a budget of host memory and one of GPU memory, each a size in bytes; a single size is the same budget for each place. The `gpu` budget is per GPU resource. Default: 0, nothing kept.
- **Sizes as numbers or strings** (the user's addition): a number of bytes, or a string of a number and a unit, `"32MB"`, `"1.5 GiB"`, `"512k"`; units count in 1024s, as memory sizes usually do (Docker, Java, Node): `"MB"` and `"MiB"` are both 2^20 bytes. Case does not matter. `core`-wide in `src/data/memory-size.js`, for later options of memory.
- **Counted as the place allocates** (the request): a host tensor's storage (packed bytes for a packed dtype), a GPU tensor's buffer as the device allocated it (a texture's whole rows, a buffer's padding to 4 bytes, the wider type a narrow dtype is held in): `tensor[BYTES]`, from the device's `allocatedBytes(buffer)`.
- **GPU first, then the host** (decision 2): when a model on one GPU resource trains or evaluates on the dataset (the runner gives the pass that resource), a new sample is moved to that GPU while the `gpu` budget lasts, kept on the host while the `host` budget lasts, and else loaded again when next needed. A sample the loader put on a GPU stays there while that GPU's budget lasts, and else is read back to the host's budget. Batches of samples on the GPU are stacked there, so cached epochs upload nothing; a batch with samples on both stacks on the host.
- **Before a move, a reservation**: loads run side by side (`concurrency`), so a move reserves the bytes it will take (the device's `byteLength()` of each tensor) before it awaits, and settles to the real ones after; where the real ones do not fit after all (a texture's rows), the moved copies go and the sample falls to the host.
- **A removed resource**: its samples are lost; the dataset drops them from the cache and loads them again.
- `split()` divides the cache with the definitions; `dispose()` frees both places.

## Steps

1. All of it: `memory-size.js`, the cache (`src/data/cache.js`, out of `dataset.js`), `BYTES` and `allocatedBytes()`, the runner's target; the declarations and docs. Tests: sizes as numbers and strings, and the ones refused; the host's real bytes (a packed dtype); on the GPUs (`tests/webgpu-cases/tensor-datasets.js`, on WebGPU and WebGL): a model trained with a `gpu` budget for every sample loads each once and uploads no batch after the first epoch, as it trains without; a budget for some keeps those on the GPU and the rest on the host, or loads them again; a budget of a sample's real bytes (WebGL 1's texels) keeps exactly as many; a removed resource's samples are loaded again. Done: `SampleCache` (`src/data/cache.js`) with `cacheLimits()`; `bytesOf()` (`src/data/memory-size.js`); `tensor[BYTES]` and the GPU devices' `allocatedBytes()` (WebGL's texture sizing moved to `allocateTexture()` in `textures.js` to make room); `cacheTarget()` (`src/model/places.js`). The tests (`tests/dataset-cache.test.js`, and two cases in `tests/webgpu-cases/tensor-datasets.js`) pass in Node, on WebGPU and in Edge on the three WebGL configurations (WebGL 1's float texels take 16 bytes a value: a sample of 7 float32 values takes 160, and a budget of 10 such samples keeps exactly 10); with the move to the GPU turned off, the GPU case fails (every batch uploaded, 63 loads rather than 21).

## Decisions

Made on 2026-12-03, before the work:

1. **`cacheMemory: { host, gpu }`**, a single size for both, rather than two options or budgets per resource id.
2. **The dataset moves samples to the GPU, then the host**, rather than keeping only what the loader put on a GPU.
3. **Sizes take strings** (`"32MB"`), in 1024s.
