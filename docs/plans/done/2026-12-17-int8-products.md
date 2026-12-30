# Plan: Products in 8-bit integers on the desktop GPUs (FP8 and NVFP4 when the hardware is at hand)

**Status:** stopped after step 1 (2026-12-17), by its rule: 8-bit products with their quantization measured 1.35 to 1.95 times as fast as bfloat16's at GPT-2 small's shapes on both backends, where 2.5 was asked; step 1 says why, and what would reopen the plan. The owner asked on 2026-12-17 whether narrower arithmetic is worth it on the desktop backends ("in CUDA and Vulkan maybe an option to use the hardware's arithmetic, like NVFP4 or 8-bit integers"), and for the plan before the work. Done: step 1. Next: nothing, until what step 1 names is there. Moved into `done/` on 2026-12-30, as the record of what step 1 measured, as the [DirectX plan](2026-12-15-directx-backend.md) was; a plan that reopens it starts from there.
**Date:** 2026-12-17
**Related:** [closing the gap](2026-12-17-closing-the-gap.md) (its techniques 1, 2 and 5 are what make this pay), [faster than PyTorch](2026-12-16-faster-than-pytorch.md) (its decision 6: a layer of 16-bit outputs calculates its products in that dtype), [int8 and int4 weights](2026-12-06-integer-weights.md) (whose open question 2, integer activations and integer kernels for speed, this plan takes up), [precision optimization](2026-12-01-precision-optimization.md) (precision plans), [the CUDA backend](../2026-12-15-cuda-backend.md) (its table of what each compute capability has), [the Vulkan backend](../2026-12-15-vulkan-backend.md).

## Goal

Training and evaluation faster than bfloat16 allows, where a GPU's matrix units take narrower operands, for a user who asks for it in a precision plan, with the accuracy it costs measured and the correctness promise kept: on the CPU, results bit for bit as the reference gives them; on a GPU, within float32 precision of them. It is a second lever beside [closing the gap](2026-12-17-closing-the-gap.md), not a part of it: PyTorch's numbers there are bfloat16's, as ours are.

**Done when** a model whose plan asks for 8-bit products evaluates and trains on `"cuda"` and `"vulkan"` measurably faster than in bfloat16 (each of ResNet-50's and GPT-2 small's steps, and their predictions), its accuracy within a measured margin of bfloat16's, or when step 1 shows that this GPU cannot give that and says why.

## What the hardware offers

On the RTX 3090 (Ampere, compute capability 8.6), from NVIDIA's GA102 whitepaper; not measured here yet (step 1 does):

| Operands | Matrix units here? | Peak of the RTX 3090 | Against our bfloat16 |
| --- | --- | ---: | ---: |
| bfloat16, float16; float32 sums | yes (what we use) | 71 TFLOPS (our products reach 72 at 4,096³) | 1 |
| int8; int32 sums | yes | 284 TOPS | about 4 |
| int4; int32 sums | yes | 568 TOPS | about 8 |
| FP8 (e4m3, e5m2) | no: Ada (8.9) and Hopper (9.0) on | | about 2 there |
| NVFP4 (4-bit floats in blocks of 16 with a scale) | no: Blackwell (10.0, 12.0) | | about 2 over FP8 there |

GeForce Ampere sums 16-bit products in float32 at half the rate it sums them in float16, which is why int8 stands four times over bfloat16 here and twice on a data-centre GPU. How each backend reaches them:

- **`"cuda"`**: `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (int8, from 8.0; Turing's 7.5 has the shape `m8n8k16`), `m16n8k64` of `.s4` (int4), `.e4m3` and `.e5m2` operands (FP8, from 8.9), the block-scaled `mma` of `.kind::mxf4nvf4` (NVFP4, Blackwell). The PTX writer writes `mma.sync` of 16-bit floats already (`src/backend/cuda/ptx/matrices.js`); 8-bit operands are other fragments of the same instruction.
- **`"vulkan"`**: `VK_KHR_cooperative_matrix` with 8-bit integer components and 32-bit integer results, where the driver lists them (NVIDIA's, AMD's on RDNA 3, Intel's on Arc all have 8-bit integer matrix units); FP8 through `VK_EXT_shader_float8` on the GPUs that have it. Which shapes and types a driver lists takes `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, an extension function reached through a function pointer, which `node:ffi` cannot call yet (docs/architecture/vulkan.md): step 1 finds out by compiling such a shader and making its pipeline. NVFP4 has no Vulkan path that we know of.
- **The browsers** (not this plan's): WGSL's `dot4I8Packed` (a dot product of four 8-bit values a step, no matrix units) for `"webgpu"`'s `quantizedMatmul`; WebGL has nothing of the kind.

## What exists

- **`quantizedMatmul(a, aScale, b, bScale)`** (`src/ops/definitions/quantize.js`): two matrices of integer codes, a scale per row of a and per column of b; the codes' products summed in int32, exactly, then the sum converted to float and multiplied by the scales. These are the semantics of 8-bit matrix units. Kernels: `"js"` (bit for bit), and `"webgpu"`, `"vulkan"` and `"cuda"`'s tiled and split products in integer arithmetic, not on the matrix units.
- **`dequantizedMatmul`, `dequantizedDense`**: a float input times a weight of codes and its scale, the codes scaled as they load; what a quantized model runs (8-bit weights, float activations).
- **`quantize`, `dequantize`, `fakeQuantize`**, and precision plans with `"int8"` and `"int4"` weights: codes with one scale per channel of the last axis from the largest magnitude, a float32 master, the gradient straight through the rounding ([int8 and int4 weights](2026-12-06-integer-weights.md): int8 within 0.1 point of float32 on every benchmark model, fine-tuned); `export({ quantize })`; `tests/bench/inference/quantized.mjs`.
- **The products' template** on the matrix units (`src/backend/vulkan/kernels/matrix-template.js`), of 16-bit operands, its sums stored through workgroup memory and rounded (`matrix-results.js`): the place for 8-bit operands and an epilogue that applies the scales.
- **Packed float dtypes** (`fp8_e4m3`, `fp8_e5m2`, `fp4_e2m1`), held and rounded exactly, calculated in float32 today.

## Where it would pay, and what it costs

Products are 52.6 ms of GPT-2 small's 94.4 ms of GPU (55%), convolutions 10.9 of ResNet-50's 23.8 (45%; [closing the gap](2026-12-17-closing-the-gap.md)). If the products ran four times as fast and nothing else changed, GPT-2's step would lose about 39 ms and ResNet-50's about 8. What it costs:

- **Quantizing the activations**: each product's float input needs its scales (the largest magnitude of each row: a reduction) and its codes (an element-wise pass), and each result its scales applied. Done as passes of their own, these are the memory-bound work we are slower at than PyTorch already; done in the kernels around the product (the previous layer's kernel writes codes and scales; the product's store applies them), they cost little. That is techniques 1, 2 and 5 of [closing the gap](2026-12-17-closing-the-gap.md).
- **The backward pass**: gradients span a range that 8-bit integers hold badly. SwitchBack (2023) trains with the forward product and the input's gradient in int8 and the weight's gradient in 16 bits; FP8's e5m2 exists for gradients. Here the backward products stay bfloat16 at first, so a training step gains on its forward products only (a third of its products); the input's gradient in int8, as SwitchBack has it, is the next measurement.
- **Accuracy**: weights in int8 cost under 0.1 point on our benchmarks; activations in int8 are the open part (transformers have outlier channels: LLM.int8 keeps them in 16 bits, SmoothQuant moves them into the weights). Measured per model in step 5, never assumed.

## Design

1. **8-bit operands on the matrix units.** The WGSL compiler's subgroup matrices take `i8` and `u8` components and `i32` results, written as `SPV_KHR_cooperative_matrix`'s matrices with its signedness operands; the PTX writer writes their fragments and `mma.sync.m16n8k32` (`ldmatrix` loads 8-bit tiles as pairs of bytes). The template takes 8-bit operands, 32 of them along the sum where it takes 16 of 16-bit (the same 16 bytes a load), sums in int32, and stores through the results' epilogue, which multiplies each sum by its row's and column's scale and rounds to the result's dtype.
2. **`quantizedMatmul` on them**, for integer codes of 8 bits; its sums exact, so `"js"`, `"wasm"` and the GPUs agree on them bit for bit, and on the scaled result within float32 precision as every GPU product does. Then convolutions (`conv2d` and its gradients through the template's image loads), as a composite `quantizedConv2d` of the same kind, if step 4 shows the products pay.
3. **Integer products in a precision plan.** A plan may ask that a layer's products take 8-bit operands (the shape of the option is decision 3): its weight is an `"int8"` weight as today, and its float input is quantized as the product reads it, a scale per row (per sample, per token) from the row's largest magnitude, the codes rounded to nearest and clamped to ±127. A rewrite (as `dequantized-matmul`, `ops/rewrites.js`) makes such a layer's `dequantizedDense`, `dequantizedMatmul` or `dense` a `quantizedMatmul` of the quantized input where the backend has the kernel; elsewhere the plan calculates the same values through `fakeQuantize`, so that the CPU's results remain the reference.
4. **Training through it.** The forward product in int8 as above, its gradient straight through the rounding of the input as `fakeQuantize`'s is through the weight's, and the backward products in bfloat16 against the float32 master; the optimizer as today.
5. **FP8 and NVFP4**, later and only on a GPU to measure them on: FP8 products (e4m3 forward, e5m2 for gradients, a scale per tensor from a history of largest magnitudes) through the same template on Ada or newer; NVFP4 weights and products (blocks of 16 values with an FP8 scale, a scale per tensor besides; `fp4_e2m1` exists as a dtype, per-block scales are open question 5 of [int8 and int4 weights](2026-12-06-integer-weights.md)) on Blackwell, on `"cuda"` alone. Nothing of these ships untested.

## Steps

1. **Measure before building.** A product of 8-bit integers on the matrix units of `"cuda"` (PTX of `mma.sync.m16n8k32` in the template's shape) and of `"vulkan"` (an `i8` cooperative matrix shader, whose pipeline either compiles on the driver or does not: that answers whether the driver has them), at GPT-2 small's shapes and 4,096³, against the bfloat16 template; and the cost of quantizing a row-major float input of GPT-2's shapes (the largest magnitude a row, then the codes), alone and as part of the product's loads. A benchmark of its own in `tests/bench/large/`. **Done when** both backends' numbers are in this plan, with the decision: on to step 2 if the products with their quantization take no more than 40% of bfloat16's time (2.5 times as fast) on either backend; else this plan stops there, saying why.

    *Done (2026-12-17); the plan stops here.* `tests/bench/large/int8-products.mjs` times the template's kernel with 8-bit operands against itself with bfloat16 ones: an int8 product [M, K] × [N, K]ᵀ has the bytes of the bfloat16 product [M, K/2] × [N, K/2]ᵀ, so its kernel is that one with the arithmetic changed (on `"vulkan"` the WGSL's matrix types, i8 operands and i32 sums, whose pipeline NVIDIA's driver builds: it has 8-bit cooperative matrices; on `"cuda"` the PTX's `mma.sync.m16n8k32` of s8, whose fragments hold the same bytes as m16n8k16's of bf16); and a pass of its own that quantizes the input per row. In ms, each timed back to back, int8's speed-up in brackets:

    | Product, M × K × N | `"vulkan"` bfloat16 | int8 | with quantizing | `"cuda"` bfloat16 | int8 | with quantizing |
    | --- | --- | --- | --- | --- | --- | --- |
    | `qkv`, 4,096 × 768 × 2,304 | 0.218 | 0.096 (2.28×) | 0.116 (1.89×) | 0.229 | 0.102 (2.24×) | 0.120 (1.91×) |
    | `fc`, 4,096 × 768 × 3,072 | 0.280 | 0.125 (2.25×) | 0.144 (1.95×) | 0.275 | 0.132 (2.08×) | 0.151 (1.83×) |
    | `fc2`, 4,096 × 3,072 × 768 | 0.295 | 0.117 (2.52×) | 0.166 (1.78×) | 0.279 | 0.118 (2.36×) | 0.165 (1.69×) |
    | `proj`, 4,096 × 768 × 768 | 0.082 | 0.038 (2.13×) | 0.057 (1.41×) | 0.075 | 0.038 (1.99×) | 0.056 (1.35×) |
    | 4,096³ | 3.105 | 0.872 (3.56×) | 0.937 (3.31×) | 3.132 | 0.883 (3.55×) | 0.948 (3.31×) |

    - **The products alone are 2.0 to 2.5 times as fast, not 4.** bfloat16 runs at 59 to 70 TFLOPS, near the 71 of the GPU's dense rate; int8 at 126 to 166 TOPS, 44 to 58% of its 284. The template, made for 16-bit operands, then issues its `mma` twice as often for the same bytes from workgroup memory a load, and those loads bound it. (4,096³ is the layout [N, K]ᵀ, which our template runs slowly in bfloat16, 3.1 ms where [K, N] takes 1.93: against that, int8 is 2.2 times as fast there too.)
    - **Quantizing costs what reading the input twice costs**: 17 to 20 µs a [4,096, 768], 47 to 49 a [4,096, 3,072], on both backends; half the int8 product's time at `proj`'s size. It cannot move into the product's loads: a row's scale needs the row's largest magnitude before its first code. It can move into the producer: the layer normalization before `qkv` and `fc` reduces over the row already, and could write codes and scales at almost no cost; GELU's and attention's outputs (`fc2`'s and `proj`'s inputs) are written in tiles, and would need scales per tensor taken from earlier steps, as FP8 training has them.
    - **A training step would gain little**: its forward products, a third of GPT-2's 52.6 ms of products, are about 17.5 ms; at 1.9 times as fast that is 8 ms of a 95 ms step, before the accuracy is measured. A prediction gains on all its products.

    **What would reopen it**: a template for 8-bit operands that keeps the matrix units busier (larger tiles a subgroup, so that each fragment loaded serves more `mma`, and on `"cuda"` stages filled by `cp.async`: what technique 6 of [closing the gap](2026-12-17-closing-the-gap.md) asks of the convolutions), measured at 200 TOPS or more at GPT-2's shapes (`fc` then about 2.9 times as fast); and quantization in the producers' kernels (that plan's techniques 1 and 5: the normalization writing codes and scales, a product's store writing the next one's). The steps below stay as written for then.
2. **8-bit subgroup matrices** in the WGSL compiler and the PTX writer, with their cases (`tests/cases/vulkan/matrices.js`: both signednesses, both layouts, against the host's integer sums), on both backends. **Done when** the cases pass on `"vulkan"` and `"cuda"`.
3. **`quantizedMatmul` on the matrix units** (the template with 8-bit operands and the scales' epilogue), its conformance cases exact in the integer sums. **Done when** it takes GPT-2's shapes at step 1's speed and the conformance sweep passes on both backends.
4. **Evaluation and prediction with 8-bit products**: the plan's option, the input quantized per row, the rewrite; `inference/quantized.mjs` and the large networks measure accuracy and speed against bfloat16. **Done when** ResNet-50's and GPT-2 small's predictions are measured faster than bfloat16's, with their accuracy (GPT-2's loss on its validation text, ResNet-50's top-1 of a trained checkpoint) beside it.
5. **Training with 8-bit forward products**: the benchmarks' models and GPT-2 small trained for a fixed number of steps in bfloat16 and with int8 forward products, from the same weights, their losses and accuracies compared, and the steps timed. **Done when** the comparison is in this plan, and the option is documented with what it costs.
6. **FP8**, when a GPU of compute capability 8.9 or more is at hand: step 1's measurement, then the template with FP8 operands and plans with FP8 products.
7. **NVFP4**, when a Blackwell GPU is at hand: per-block scales as a dtype, the block-scaled products on `"cuda"`, evaluation first.

Steps 1 to 3 need nothing of [closing the gap](2026-12-17-closing-the-gap.md); steps 4 and 5 pay as much as its techniques 1, 2 and 5 let the quantization's passes disappear into the products' kernels, and are measured with and without them.

## Decisions (proposed)

1. **Opt-in only**: through precision plans; a model without such a plan calculates as today. AGENTS.md's rule that a precision plan changes how an op calculates only where it gives a layer's outputs a 16-bit float gains this second case when step 4 lands.
2. **int8 first**, because this machine has it and every vendor's GPU does; FP8 and NVFP4 wait for a GPU to measure them on.
3. **The option's shape**: a plan's layer may ask for integer products (`plan.products[layer] = "int8"`, beside `weights` and `activations`), its weight then int8 if it was float. To confirm before step 4.
4. **Exact integer sums, scales per row and per column**: the CPU's kernels stay the reference, bit for bit; per-row scales of the input are found at every step from its values, not learned.
5. **The backward products stay bfloat16** until a measurement says otherwise.

## Open questions

1. Outlier channels of the transformers' activations: per-row scales, or LLM.int8's mixed decomposition, or SmoothQuant's moving of the scale into the weight; GPT-2 small in step 4 says whether it matters at that size.
2. Convolutions in int8: their channels must be multiples of 16 (16 values in a load of 16 bytes along the sum), which ResNet-50's first layer is not; the template's image loads would read codes.
3. Attention in 8 bits (FlashAttention-3 calculates it in FP8 on Hopper): out of this plan until products have shown what they give.
4. int4 products (twice int8's rate here): for weights already held in int4, if int4 activations keep the accuracy, which the literature doubts.

## Risks

- **The driver may not list 8-bit cooperative matrices** on this GPU: then `"vulkan"` has no path here and step 1 says so; `"cuda"` has `mma.sync` in any case.
- **Quantization eats the gain**: the passes around the product are memory-bound, which is why step 1 measures them with the product and why steps 4 and 5 are measured with and without the fusions of [closing the gap](2026-12-17-closing-the-gap.md).
- **Accuracy**: int8 activations can cost a transformer more than the weights did; every option is measured on a model before it is documented.
- **Time**: this competes with closing the gap for the same parts of the compiler; step 1 is small and decides.
