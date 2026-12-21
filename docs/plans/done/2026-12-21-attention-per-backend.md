# Plan: attention kept whole per backend

**Status:** done (2026-12-21): every step, its findings below. The owner asked on 2026-12-21 to go with it ([open question 5 of float32 products and attention](2026-12-21-float32-products-and-attention.md#open-questions)), each step committed and pushed; the [decisions](#decisions-proposed) stood as proposed. Step 1 done (2026-12-21, [what was found](#step-1-measured-what-was-found-2026-12-21)): the CPUs' attention kernels beat its decomposition at heads of 64 and 128 to 512 tokens (steps 22 to 36% shorter), so the CPUs keep them at every length; `"webgpu"`'s row kernels lose from 256 tokens (29 and 55% longer steps), and `attentionGrad` lowered costs what the decomposition's derivatives did: the row kernels cost Infinity outside `fusesWell()`. Step 2 done (2026-12-21, [what was found](#step-2-the-change-what-was-found-2026-12-21)): `oneOp()` where attention can be one op, a cost of Infinity of the row kernels outside `fusesWell()`, which the compiler heeds as it keeps composite ops, and a slice of a concat that is one of its parts made that part; every category passes on every backend. Step 3 done (2026-12-21, [what was found](#step-3-measured-again-what-was-found-2026-12-21)): the zoo's float32 transformers with heads of 64 train 3 to 9% faster on `"cuda"` and `"vulkan"` and predict 7 to 34% faster, SmolLM-135M at PyTorch's pace and GPT-2 small (256 tokens) at 1.04 times; `"webgpu"`'s steps 1 to 3% shorter; on the CPUs a small GPT-2's steps 24 to 40% shorter.
**Date:** 2026-12-21
**Related:** [float32 products and attention](2026-12-21-float32-products-and-attention.md) (the tiled kernels of attention and its gradient on `"vulkan"` and `"cuda"`, and [its step 6](2026-12-21-float32-products-and-attention.md#step-6-measured-again-what-was-found-2026-12-21), which measured this as an experiment), [faster than PyTorch](../2026-12-16-faster-than-pytorch.md) (the transformers' float32 rows).

## Goal

On `"vulkan"` and `"cuda"`, float32 attention with heads of up to 64 numbers runs as one op at every length, its gradient too, through the tiled kernels, which take 0.42 to 0.6 of its decomposition's time at 128 to 512 tokens; on a backend whose kernels do not pay for it there (`"webgpu"`, WebGL), it stays its decomposition, as today. The choice of the gradient's form (`attentionGrad`, or the derivatives of the decomposition) moves from the model's build, where the backend is not known, to the compiler, which makes it for each device.

**Done when** the zoo's float32 transformers with heads of 64 (BERT-base, DeiT-tiny, GPT-2 small, SmolLM-135M) train on `"cuda"` and `"vulkan"` in about what the experiment measured (2 to 9% less than today), `"webgpu"`'s and the CPUs' steps take no longer than today's, and every category of tests passes on every backend, the zoo's included.

## Where it stands

- **The choice today** is `fusesWell()` (`src/ops/definitions/composite/attention.js`), asked twice: by attention's gradient rule as the model is built (where it holds, the backward pass is `attentionGrad`, one op; elsewhere autodiff differentiates the decomposition), and by the compiler through attention's `kernelInputs` (`keepsComposite()`, `src/core/runtime/executable/sides.js`: a composite op stays whole where the op's kernels take its inputs and the device has a general kernel). It holds for float32 and float64 heads of up to 32 numbers, or up to 64 where steps × positions reach 2^20: the rule of the row kernels (`"webgpu"`'s `attention.js` and `attention-grad.js`, an invocation per step), which the tiled kernels do not need.
- **16-bit attention already works as this plan proposes**: `fusesWell()` holds for heads of a multiple of 16 up to 64 at any length, so the graph holds `attentionGrad`; `"vulkan"` and `"cuda"` run both ops on the matrix units, and `"webgpu"`, which has no kernel of them, lowers both.
- **The experiment** (step 6 of float32 products and attention, `fusesWell()` let heads of 64 be one op at any length): the zoo's transformers' float32 steps 2 to 9% faster on `"cuda"` and `"vulkan"` and their predictions 9 to 25%; on `"webgpu"`, whose row kernels then took them, 2 to 7% slower.

## Design

1. **Where attention can be one op** (`oneOp()` beside `fusesWell()`): float32 and float64 heads of up to 64 numbers at any length, 16-bit heads as today. Attention's gradient rule emits `attentionGrad` there, attention's and `attentionGrad`'s `kernelInputs` take it, and the ONNX import reads attention there. `fusesWell()` stays the row kernels' rule; `attentionDropout` keeps it for both choices, unchanged (no tiled kernel takes dropout).
2. **A kernel's cost of Infinity says that its op is not worth keeping whole for it**: the compiler keeps a composite op whole only where, beside the general kernel it already asks for, some kernel of the device that takes the node gives a finite cost. The row kernels of `attention` and `attentionGrad` (`"webgpu"`, `"webgl2"`, `"vulkan"`, `"cuda"`) cost Infinity outside `fusesWell()`; the tiled kernels, those on the matrix units and the CPUs' kernels keep their costs (the CPUs' beat the decomposition at every length: step 1). Selection is unchanged: a kernel forced by name still runs, and an Infinity is the worst cost.
3. **Lowered, `attentionGrad` costs what autodiff's way cost**: its decomposition finds the weights from the same inputs as the forward pass's decomposition, which the program builder merges (equal work is one instruction: nothing done again), and the scores' gradient from g · o, a sum over the values rather than over the positions. Its three gradients are joined into one result and cut apart again: a slice of a concat that is one of its parts becomes that part, a new exact simplification (`src/core/compiler/program/simplify.js`), so that the joining costs no copies.

## Steps

1. **Measured**: at heads of 64 and 128 to 512 tokens, the CPUs' attention kernels against their decomposition (`"js"` and `"wasm"`, 1 and 8 threads), and on `"webgpu"` the decomposition's derivatives against `attentionGrad` lowered. **Done when** each backend's choice is known.
2. **The change**: `oneOp()`, the costs, `keepsComposite()`, the simplification; the declarations (`cost` in `src/types/backend.d.ts`), the architecture documents and the backend features' note; tests: the compiler's choice per backend, the simplification, autodiff through the decomposition at heads wider than 64. **Done when** every category passes on every backend, the zoo's and the strict WSL run included.
3. **Measured again**: the zoo's transformers on `"cuda"`, `"vulkan"` and `"webgpu"` beside PyTorch, the CPUs on a small transformer; the goal table of faster than PyTorch and `tests/bench/README.md` brought up to date. **Done when** they are.

### Step 1: measured, what was found (2026-12-21)

A small GPT-2 (the zoo's port: width 128, two heads of 64, two layers, a vocabulary of 1,000; batch 4, timed by the zoo's `stepTime()`), milliseconds a training step at 128, 256 and 512 tokens: under today's rule (A); with `attentionGrad` emitted and lowered on every backend (B: what a backend without a kernel that pays will run); with both ops kept whole wherever a kernel takes them (C: the experiment's rule):

| | A | B | C |
| --- | ---: | ---: | ---: |
| `"js"`, 8 threads | 113.4, 218.2, 488.5 | 103.6, 207.5, 501.2 | 82.1, 170.7, 314.8 |
| `"wasm"`, 8 threads | 39.0, 85.2, 226.4 | 37.6, 81.7, 225.1 | 29.4, 59.8, 155.2 |
| `"webgpu"` | 2.15, 2.29, 2.89 | 2.13, 2.25, 2.85 | 2.12, 2.95, 4.47 |

- **The CPUs**: their kernels (`js.attention.heads`, `wasm.attention.heads` and the gradients') take a head at a time whatever its width, and beat the decomposition at every length, the steps 22 to 36% shorter: they keep their costs, so the CPUs take attention whole at every length with heads of up to 64.
- **`"webgpu"`**: its row kernels lose from 256 tokens (steps 29 and 55% longer), as `fusesWell()` was measured for; `attentionGrad` lowered costs what the decomposition's derivatives did (1 to 2% less; on the CPUs 1 to 9% less, but 3% more on `"js"` at 512 tokens). So the row kernels cost Infinity outside `fusesWell()`, and a backend with no other kernel lowers both ops. The model is too small to show `"webgpu"`'s whole steps (2 to 3 ms, much of it dispatches): step 3 measures the zoo's transformers there.

### Step 2: the change, what was found (2026-12-21)

- **Where attention can be one op** is `oneOp()` beside `fusesWell()` (`src/ops/definitions/composite/attention.js`): attention's gradient rule emits `attentionGrad` for heads of up to 64 numbers at any length, and its and `attentionGrad`'s `kernelInputs` take them; `attentionDropout` and its gradient keep `fusesWell()` for both choices (`takesSequences()` takes the rule). The ONNX import reads attention where `oneOp()` holds.
- **A cost of Infinity**: `keepsComposite()` (`src/core/runtime/executable/sides.js`) keeps a composite op whole only where, beside the general kernel it asked for, some kernel of the device that takes the node costs anything but Infinity (`pays()`). The kernels see the node at a batch of one sample: a step's program is built for any batch, and a product's kernel with limits (`fewRows()`) could not read the batch's symbol, which the rewrite rules' check of their replacements first gave it. No kernel cost Infinity before, so no other op's choice changes. The row kernels of `attention` and `attentionGrad` (`"webgpu"`'s list, which `"vulkan"` and `"cuda"` share, and `"webgl2"`'s) cost Infinity outside `fusesWell()` (`rowsCost()`). The declarations (`cost` of `KernelDefinition`), `docs/architecture/api.md` and the website's page of one's own ops and kernels say what such a cost means.
- **A slice of a concat that is one of its parts is that part** (`partOfConcat()` of `src/core/compiler/program/simplify.js`), exact in every dtype: `attentionGrad` lowered joins its three gradients, which attention's gradient rule cuts apart.
- **Tests**: through the public API, a plugin's composite op whose general kernel costs Infinity is its decomposition, and stays whole where a kernel with limits takes it at a finite cost (`tests/unit/api/extensions.test.js`); the simplification (`tests/unit/compiler/slices.test.js`); `oneOp()` and the graph's form at heads of 16, 64 and 80 (`tests/unit/ops/graph.test.js`); autodiff through the decomposition at heads of 65, and the ONNX import's wide head at 80 numbers, where they were 33 and 48. A GPU case (`tests/cases/webgpu/kernels.js`, on `"webgpu"`, `"vulkan"` and `"cuda"`): heads of 64 over 40 and 50 positions, causal and with a mask per position, kept whole by the tiled kernels where the device takes them and lowered elsewhere, as the interpreter's; with the row kernels' cost always 1 it fails on `"webgpu"`.
- **Every category passes**: `GRADWEAVER_STRICT=1 npm run test:all` on Node 26, the zoo's 95 among them (but a timing test of distribution, `tests/unit/model/balanced.test.js`, which gave the slow machine too small a share under the run's load, as its comment records of 2026-12-20, and passed alone three times out of three); `npm run test:wasm`; in WSL the `vulkan` category on lavapipe, which lowers heads of 64 (its 32 KB hold no tiles of them), and the `cuda` one.

### Step 3: measured again, what was found (2026-12-21)

At commit `c18e1dad`, beside PyTorch the same hour (TF32 off; `tests/bench/baselines/2026-12-21-zoo-attention.json`, [tests/bench/README.md](../../../tests/bench/README.md#attention-kept-whole-per-backend-2026-12-21)), milliseconds a training step:

| | `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch | times PyTorch's, the fastest backend |
| --- | ---: | ---: | ---: | ---: | ---: |
| BERT-base | 160.6 → 156.5 | 164.6 → 159.3 | 170.5 → 168.7 | 137.1 | 1.17 → 1.14 |
| DeiT-tiny | 147.6 → 139.9 | 150.8 → 136.8 | 132.5 → 128.3 | 114.1 | 1.16 → 1.12 (`"webgpu"`) |
| GPT-2 small (256 tokens) | 128.9 → 120.9 | 132.1 → 124.1 | 133.4 → 132.0 | 116.0 | 1.11 → 1.04 |
| SmolLM-135M | 177.1 → 161.4 | 171.5 → 155.5 | 173.6 → 168.9 | 157.6 | 1.09 → 0.99 |
| the translator | 14.3 → 14.3 | 14.4 → 14.7 | 17.6 → 17.7 | 15.9 | 0.87 → 0.90 |

(`"cuda"` and `"vulkan"` from float32 products and attention's step 6, `"webgpu"` from that morning's `2026-12-21-zoo-gaps.json`.)

- **On `"cuda"` and `"vulkan"`** the four with heads of 64 at 128 to 256 tokens take attention and its gradient by tiles: their steps 3 to 9% shorter, their predictions 7 to 34% (DeiT-tiny's now faster than PyTorch's on both), as the experiment had them. SmolLM-135M trains at PyTorch's pace on `"vulkan"`, GPT-2 small at 1.04 times its time on `"cuda"`; BERT-base and DeiT-tiny take 1.14 and 1.20 times on these backends. The translator's heads of 32 took the tiles already.
- **On `"webgpu"`** the forward pass is lowered as before (its predictions as they were), and the gradient is `attentionGrad`'s decomposition: steps 1 to 3% shorter than that morning's.
- **The CPUs**: step 1's small GPT-2, its steps 30 to 33% shorter on `"js"` and 24 to 40% on `"wasm"` (8 threads) at 128 to 512 tokens. GPT-2 small at 1,024 tokens, whose attention was one op already, as it was: 247.0 ms a step on `"cuda"` and 75.0 a prediction.
- **By the goal**: the steps on `"cuda"` and `"vulkan"` took what the experiment measured, `"webgpu"`'s and the CPUs' less than before, and every category passes on every backend: done.

## Decisions (proposed)

1. **The choice is the compiler's, per device**: the graph holds `attentionGrad` wherever some backend can run attention as one op, as it does for 16-bit attention, and a backend without a kernel that pays for it lowers both ops.
2. **A cost of Infinity, not a new field** of a kernel's definition, says where a kernel is not worth keeping a composite op whole for: one more meaning of `cost`, documented in the declarations; every kernel that gives no such cost, a plugin's included, is chosen as before.
3. **`attentionDropout` stays as it is**: its gradient rule and its kernels keep `fusesWell()`.
4. **Results**: the CPUs stay bit for bit with the interpreter, whose reference is the graph's ops, `attentionGrad`'s decomposition included. Where `attentionGrad` is lowered at short lengths, the gradient's arithmetic is its decomposition's (g · o), not the softmax's derivative: results change within rounding, as 16-bit attention's already do on `"webgpu"`.

## Risks

- **Results that change within rounding** at short lengths with heads of 64 on every backend: tests with values written out (the website's programs, reference comparisons) may need their numbers again.
- **A composite op kept whole by a kernel with limits** on a device where placement puts work on the host: the host then runs it with its general kernel, as it runs every kept op today.
