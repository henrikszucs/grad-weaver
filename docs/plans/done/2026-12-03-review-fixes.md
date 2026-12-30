# Plan: The fixes of the code review

**Status:** implemented (2026-12-06), all eight steps, in one commit (`9483049`) rather than one per step. Open: the two items below, both answered since (2026-12-14).
**Date:** 2026-12-03

## Goal

A review of the whole of `src/`, the tools, CI, the docs and a sample of the tests (2026-12-03, eight reviewers, each reproducing what it suspected) found 3 bugs of high severity, 14 of medium and about 35 of low, and nothing critical. This plan fixes them, each bug with its test.

## Decisions

1. **A frozen `BatchNormalization` runs in inference mode**: with `trainable: false` it always normalizes with its moving averages and never updates them, as Keras does. That is what fine-tuning a pretrained model needs.
2. **A shared `BatchNormalization` is refused with a clear error**, which names the layer and `share()`; the declarations say so. Making it work (the model build merging a layer's state updates) is left open.
3. **Threads in a bundled application**: a pool is never started inside a pool worker (which ends the recursion), and a `workerUrl` thread option points the workers at the library's own file, for an application whose bundler put the library into the application's file.
4. **Unknown options are refused**: a misspelt option of a layer, optimizer, loss, metric or of `model.create()` throws a `TypeError`, where it silently took the default. An unknown compile option is a `TypeError` too, not "is not implemented yet".
5. **Strict CI**: on CI a missing browser, GPU adapter or PyTorch fails its tests, where a developer's machine skips them; a bundle in `dist/` that differs from a rebuild fails the run.
6. **The rule about folder modules is amended** (AGENTS.md): code outside a folder module may import its shared helper files; the 98 such imports stay.
7. **`ignoreClass` stays a mean over all positions**; the declarations no longer say "as in Keras".

## Steps

Each step is committed on its own, after lint, `npm test` and `npm run test:wasm`.

1. **Core**: an unset optional `"values"` attribute loads again; a named `Codebook` may be described twice with the same levels; the layout names of float16 and float32 are the native dtypes; a `Codebook`'s levels are checked as numbers before anything else; the reshape errors and the nested-array error say what is wrong; a loaded graph's scopes hold no control characters, and `attrs: null` is a damaged file.
2. **Compiler and runtime**: a composite op differentiated through its decomposition counts a repeated input once (high); on a GPU a fetched view of a variable is read before the step's assignment; fusion is no longer quadratic; a queued step waits for the assignments it reads; the interpreter's assignments are simultaneous.
3. **Ops, layers, losses, metrics, optimizers**: `sigmoid`, `softmax`, `logSoftmax`, `BinaryCrossEntropy`, `MeanSquaredError`, `MeanAbsoluteError` and `PSNR` calculate in floats for integer inputs; decisions 1, 2, 4 and 7; the accuracy metrics count NaN scores as wrong; the optimizers' options are finite numbers; `reduceMaxGrad` takes an integer or packed gradient; `attentionGrad` of an empty batch; the op builder's undeclared methods are declared.
4. **CPU backends**: decision 3 (high); a worker that dies fails the pool, where it left it waiting; `matmulTransposed` makes each transpose once; the device contract's comment.
5. **WebGPU**: work a failed turn recorded is abandoned, so that a failed `fromPixels()` batch no longer breaks the next work; a buffer freed while recorded work uses it is destroyed after the flush; the kept staging buffers are bounded and counted; queued reads' staging buffers are destroyed with the device; the second path of the read fix gets its case.
6. **WebGL and pixels**: `fit: "contain"` decides "outside" in whole numbers for bilinear and area, on the host and both GPUs; nearest on WebGL 1 stays exact beyond 2^24; no shift of a negative int; a lost context is a `ResourceLostError` everywhere; the context listener is removed; the read fix gets its WebGL case.
7. **Model, remote, data**: the PyTorch export writes no raw layer name, and layer names hold no control characters (high); a malformed reply of a remote peer rejects its request; a channel listens for `"error"`; tensors made before a failed constructor or pass are freed; an input in a dtype PyTorch lacks is refused by name; decision 4 for `model.create()` and the compile options; what a remote peer may ask for, and that requests have no time limit, is documented.
8. **Tools, CI, docs**: the source maps embed sources with LF line endings, so that the build is reproducible on every platform; the build replaces `dist/` only when it succeeded; decision 5; `npm run uninstall` keeps a repository nested in an untracked folder; decision 6; the documents that drifted.

## Open

- A shared `BatchNormalization` that works (decision 2). **Answered** by [the first release](../2026-12-14-first-release.md#the-limits-lifted-after-the-steps) (2026-12-14): a shared BatchNormalization trains, each path normalizing by its own batch and updating the moving averages in turn, as PyTorch does for a module called twice.
- A time limit for remote requests. **Answered** by step 3 of [distributed training](../2026-12-10-distributed-training.md#steps) (2026-12-14): a remote resource's `timeout`, in seconds, loses the resource when a request outlasts it.
