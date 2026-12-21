# Plan: attention kept whole per backend

**Status:** in progress: the owner asked on 2026-12-21 to go with it ([open question 5 of float32 products and attention](done/2026-12-21-float32-products-and-attention.md#open-questions)), each step committed and pushed; the [decisions](#decisions-proposed) stand as proposed until changed.
**Date:** 2026-12-21
**Related:** [float32 products and attention](done/2026-12-21-float32-products-and-attention.md) (the tiled kernels of attention and its gradient on `"vulkan"` and `"cuda"`, and [its step 6](done/2026-12-21-float32-products-and-attention.md#step-6-measured-again-what-was-found-2026-12-21), which measured this as an experiment), [faster than PyTorch](2026-12-16-faster-than-pytorch.md) (the transformers' float32 rows).

## Goal

On `"vulkan"` and `"cuda"`, float32 attention with heads of up to 64 numbers runs as one op at every length, its gradient too, through the tiled kernels, which take 0.42 to 0.6 of its decomposition's time at 128 to 512 tokens; on a backend whose kernels do not pay for it there (`"webgpu"`, WebGL), it stays its decomposition, as today. The choice of the gradient's form (`attentionGrad`, or the derivatives of the decomposition) moves from the model's build, where the backend is not known, to the compiler, which makes it for each device.

**Done when** the zoo's float32 transformers with heads of 64 (BERT-base, DeiT-tiny, GPT-2 small, SmolLM-135M) train on `"cuda"` and `"vulkan"` in about what the experiment measured (2 to 9% less than today), `"webgpu"`'s and the CPUs' steps take no longer than today's, and every category of tests passes on every backend, the zoo's included.

## Where it stands

- **The choice today** is `fusesWell()` (`src/ops/definitions/composite/attention.js`), asked twice: by attention's gradient rule as the model is built (where it holds, the backward pass is `attentionGrad`, one op; elsewhere autodiff differentiates the decomposition), and by the compiler through attention's `kernelInputs` (`keepsComposite()`, `src/core/runtime/executable/sides.js`: a composite op stays whole where the op's kernels take its inputs and the device has a general kernel). It holds for float32 and float64 heads of up to 32 numbers, or up to 64 where steps × positions reach 2^20: the rule of the row kernels (`"webgpu"`'s `attention.js` and `attention-grad.js`, an invocation per step), which the tiled kernels do not need.
- **16-bit attention already works as this plan proposes**: `fusesWell()` holds for heads of a multiple of 16 up to 64 at any length, so the graph holds `attentionGrad`; `"vulkan"` and `"cuda"` run both ops on the matrix units, and `"webgpu"`, which has no kernel of them, lowers both.
- **The experiment** (step 6 of float32 products and attention, `fusesWell()` let heads of 64 be one op at any length): the zoo's transformers' float32 steps 2 to 9% faster on `"cuda"` and `"vulkan"` and their predictions 9 to 25%; on `"webgpu"`, whose row kernels then took them, 2 to 7% slower.

## Design

1. **Where attention can be one op** (`oneOp()` beside `fusesWell()`): float32 and float64 heads of up to 64 numbers at any length, 16-bit heads as today. Attention's gradient rule emits `attentionGrad` there, attention's and `attentionGrad`'s `kernelInputs` take it, and the ONNX import reads attention there. `fusesWell()` stays the row kernels' rule; `attentionDropout` keeps it for both choices, unchanged (no tiled kernel takes dropout).
2. **A kernel's cost of Infinity says that its op is not worth keeping whole for it**: the compiler keeps a composite op whole only where, beside the general kernel it already asks for, some kernel of the device that takes the node gives a finite cost. The row kernels of `attention` and `attentionGrad` (`"webgpu"`, `"webgl2"`, `"vulkan"`, `"cuda"`) cost Infinity outside `fusesWell()`; the tiled kernels and those on the matrix units keep their costs; the CPUs' kernels as step 1 measures. Selection is unchanged: a kernel forced by name still runs, and an Infinity is the worst cost.
3. **Lowered, `attentionGrad` costs what autodiff's way cost**: its decomposition finds the weights from the same inputs as the forward pass's decomposition, which the program builder merges (equal work is one instruction: nothing done again), and the scores' gradient from g · o, a sum over the values rather than over the positions. Its three gradients are joined into one result and cut apart again: a slice of a concat that is one of its parts becomes that part, a new exact simplification (`src/core/compiler/program/simplify.js`), so that the joining costs no copies.

## Steps

1. **Measured**: at heads of 64 and 128 to 512 tokens, the CPUs' attention kernels against their decomposition (`"js"` and `"wasm"`, 1 and 8 threads), and on `"webgpu"` the decomposition's derivatives against `attentionGrad` lowered. **Done when** each backend's choice is known.
2. **The change**: `oneOp()`, the costs, `keepsComposite()`, the simplification; the declarations (`cost` in `src/types/backend.d.ts`), the architecture documents and the backend features' note; tests: the compiler's choice per backend, the simplification, autodiff through the decomposition at heads wider than 64. **Done when** every category passes on every backend, the zoo's and the strict WSL run included.
3. **Measured again**: the zoo's transformers on `"cuda"`, `"vulkan"` and `"webgpu"` beside PyTorch, the CPUs on a small transformer; the goal table of faster than PyTorch and `tests/bench/README.md` brought up to date. **Done when** they are.

## Decisions (proposed)

1. **The choice is the compiler's, per device**: the graph holds `attentionGrad` wherever some backend can run attention as one op, as it does for 16-bit attention, and a backend without a kernel that pays for it lowers both ops.
2. **A cost of Infinity, not a new field** of a kernel's definition, says where a kernel is not worth keeping a composite op whole for: one more meaning of `cost`, documented in the declarations; every kernel that gives no such cost, a plugin's included, is chosen as before.
3. **`attentionDropout` stays as it is**: its gradient rule and its kernels keep `fusesWell()`.
4. **Results**: the CPUs stay bit for bit with the interpreter, whose reference is the graph's ops, `attentionGrad`'s decomposition included. Where `attentionGrad` is lowered at short lengths, the gradient's arithmetic is its decomposition's (g · o), not the softmax's derivative: results change within rounding, as 16-bit attention's already do on `"webgpu"`.

## Risks

- **Results that change within rounding** at short lengths with heads of 64 on every backend: tests with values written out (the website's programs, reference comparisons) may need their numbers again.
- **The CPUs**: their kernels may lose to their decomposition at short lengths (each takes a head at a time); step 1 decides, and Infinity costs keep them as they are where they lose.
- **A composite op kept whole by a kernel with limits** on a device where placement puts work on the host: the host then runs it with its general kernel, as it runs every kept op today.
