# Plan: Faster than PyTorch on the GPU, in training and evaluation ("vulkan" first, then "cuda")

**Status:** in progress: the owner asked for it on 2026-12-16 and to start with step 1; the [decisions](#decisions) stand as proposed until changed. Done: step 1 (2026-12-16: the measuring tools, the goal's numbers on both sides, what each step faces). Next: steps 2 to 4, which can start at once.
**Date:** 2026-12-16
**Related:** [the Vulkan backend](2026-12-15-vulkan-backend.md) (its step 4 left matrix units for later, its decision 7 keeps float32 results), [the CUDA backend](2026-12-15-cuda-backend.md) (tensor cores and `cp.async` left for later), [GPU backends](2026-11-27-desktop-gpu-acceleration.md) (decision 15: no ROCm, oneAPI, DirectX or Metal backend), [the first release](2026-12-14-first-release.md) (`tests/bench/large.mjs`, the large networks). Distribution is [another plan](2026-12-10-distributed-training.md) and not part of this one.

## Goal

On a desktop GPU, training and evaluation are where PyTorch rules, and where GradWeaver loses a user who measures. This plan makes GradWeaver faster than PyTorch there, on the GPU backends that run outside a browser: first `"vulkan"`, which reaches every vendor's GPU, then `"cuda"`, which reaches NVIDIA's as PyTorch itself does. It is measured first on this machine (an RTX 3090, an i7-12700KF, Windows 11) and stated for each workload and precision:

| Workload | GradWeaver today, `"vulkan"` | PyTorch 2.14.1, eager, the faster of its defaults and its guide's settings | What "faster" asks for |
| --- | ---: | ---: | --- |
| The eight benchmarks of `compare.mjs`, a training step | 0.28 to 2.20 ms (`"cuda"` 0.24 to 2.08) | 1.08 to 4.41 ms (CUDA) | stay faster ([today](../../tests/bench/README.md#the-first-release-2026-12-16): 1.2 to 5.2 times) |
| Their predictions (`inference.mjs`) | 0.10 to 1.02 ms (`"cuda"` 0.062 to 0.95) | 0.089 to 1.17 ms | stay faster than PyTorch, and reach ONNX Runtime |
| ResNet-50, batch 16, 224 × 224, a training step, float32 | 72.6 ms (GPU; 89.3 by the clock, with the samples loaded) | 42.1 ms (TF32 off) | under 42 ms |
| the same in mixed precision (bfloat16 values, float32 sums and masters) | 74.0 ms (no matrix units yet) | 19.9 ms (autocast, TF32, `cudnn.benchmark`, channels last, fused SGD) | under 19.9 ms |
| ResNet-50, an evaluation of a batch | 14.9 ms (GPU; a prediction 14.0) | 13.8 ms; 6.4 ms in bfloat16 | under each |
| GPT-2 small, batch 4 of 1,024 tokens, a training step, float32 | 321.5 ms (GPU) | 190.5 ms (TF32 off, fused AdamW) | under 190 ms |
| the same in mixed precision | 329.3 ms (no matrix units yet) | 81.5 ms | under 81.5 ms |
| GPT-2 small, an evaluation of a batch | 86.8 ms (GPU; a prediction, its scores left on the device, 80.0) | 63.5 ms; 26.5 ms in bfloat16 | under each |

(`large-profile.mjs`, `large_reference.py --precision` with and without `--guide`, after two seconds of each run so that the GPU has its clocks, 2026-12-16, [step 1](#steps).) The opponent is PyTorch's eager mode as its tuning guide tells users to run it: mixed precision through autocast, TF32, `cudnn.benchmark`, channels-last images, a fused optimizer; each row takes the faster of PyTorch's defaults and those settings (the guide's settings make float32 ResNet-50 five times slower). `torch.compile` (TorchInductor) is the stretch: it is not on this Windows (no Triton), and is measured in WSL, where it is: bfloat16 ResNet-50 trains in 17.7 ms there and evaluates in 4.5, GPT-2 small in 81.9 and 23.7 (PyTorch 2.15).

**Done when** `"vulkan"` trains and evaluates every workload above faster than PyTorch's eager mode at the same precision on the RTX 3090, and `"cuda"` does too; each step's own condition is below. Beside them, how far `torch.compile` is, and one other vendor's GPU measured against PyTorch on it ([open question 4](#open-questions)).

## Where the time goes today

**Against the hardware.** The RTX 3090 computes 35.6 TFLOPS of float32 (and as much of TF32 on its tensor cores: GeForce Ampere gives TF32 no higher peak than float32, though its tensor cores come nearer to it; [step 1](#steps) measured cuBLAS at 30 to 32 TFLOPS in TF32 against 21 to 22 in float32), about 71 TFLOPS of float16 and bfloat16 products with float32 sums on its tensor cores, and moves 936 GB/s ([the GA102 whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)). A training step of GPT-2 small at these sizes is about 3.4 · 10^12 operations (6 per weight and token for 124 M weights and 4,096 tokens, and attention's), of ResNet-50 about 0.39 · 10^12 (three times the forward pass's 8.2 · 10^9 a picture, 16 pictures):

| | GradWeaver | PyTorch float32 | PyTorch bfloat16 |
| --- | ---: | ---: | ---: |
| GPT-2 small | 10.7 TFLOPS, 30% of float32's peak | 17.4, 49% | 38, 53% of the tensor cores' |
| ResNet-50 | 4.8 TFLOPS, 13% | 9.4, 26% | 16.6, 23% |

So the gap has two parts of about the same size: our float32 kernels reach half of what PyTorch's libraries reach, and PyTorch's mixed precision doubles its speed again on tensor cores, which no GradWeaver backend uses yet. ResNet-50 is further from the peak on both sides: its convolutions are small and many of its steps (batch normalization, activations, residual sums) move memory rather than compute.

**Step by step.** The GPU time of a training step by kind of work, on `"vulkan"` (each dispatch timed by the device; a scratch profiler that step 1 makes a benchmark) and in PyTorch (`torch.profiler`, its kernels grouped by name), 2026-12-16, milliseconds:

| ResNet-50, batch 16 | GradWeaver `"vulkan"`, float32 | PyTorch, float32 | PyTorch, bfloat16 |
| --- | ---: | ---: | ---: |
| Convolutions: forward, the input's gradient, the kernel's gradient | 37.8 (11.5, 15.3, 11.0) | 27.8 (cuDNN: implicit products, Winograd, its own gradient engines) | 10.0 (tensor cores: `xmma` implicit products of 4 and 5 stages) |
| Batch normalization: statistics, normalizing, its gradient and sums | 27.6 (five passes) | 7.1 (cuDNN's forward and backward kernels) | 6.6 |
| Element-wise (activations, residual sums, the optimizer) and copies | 10.1 (of them `concat` and `slice` 3.2) | 7.5 | 4.9 |
| Layout changes | none: images are channels last | none | 2.7 (cuDNN turns PyTorch's channels-first tensors to channels last and back) |
| **The step's GPU time** | **76.2** | **43.2** | **24.6** |

| GPT-2 small, batch 4 of 1,024 tokens | GradWeaver `"vulkan"`, float32 | PyTorch, float32 | PyTorch, bfloat16 |
| --- | ---: | ---: | ---: |
| Products: projections, the MLP, the scores, and their gradients | 185.3 (`matmulTransposed` 123.3, `dense` 41.7, `matmul` 20.1) | 126.0 (cuBLAS's `ampere_sgemm`, CUTLASS's SIMT kernels of 128 × 256) | 47.8 (bfloat16 tensor-core kernels, three stages) |
| Attention, forward and backward | 88.7 (backward 72.5) | 41.1 (CUTLASS's memory-efficient attention) | 9.1 |
| Everything else: layer normalization, softmax and cross-entropy, element-wise, sums, the optimizer | 46.5 | 36.2 (AdamW 12.5) | 35.6 (AdamW 12.5, casts 7) |
| **The step's GPU time** | **320.5** | **203.2** | **92.5** |

What it says:

- **ResNet-50's largest gap is batch normalization**, not the convolutions: 27.6 ms against 7.1, 20 of the 33 ms between the two steps. Five passes over every normalized activation (the variance, the normalization, two sums and the gradient), where cuDNN makes two or three. This needs no new hardware feature: it is fusion ([C](#where-the-speed-is)), and it comes first.
- **The convolutions are 1.36 times cuDNN's in float32** (37.8 ms against 27.8), the input's gradient the furthest (15.3 ms). In bfloat16 cuDNN's take 10.0 ms: matrix units ([A](#where-the-speed-is)) are what reaches that.
- **GPT-2's products reach 16.5 TFLOPS, 46% of float32's peak; cuBLAS's 24.2, 68%.** The kernels of [B](#where-the-speed-is) close that; in bfloat16, 64 TFLOPS of products (90% of the tensor cores' peak) are what PyTorch gets.
- **Attention is 2.2 times PyTorch's in float32**, and its backward pass is four fifths of it (both already skip the masked half of causal attention): matrix units, and the work divided as FlashAttention-2 divides it, where ours gives one row of a head to an invocation.
- **PyTorch pays for its layout**: 2.7 ms of a bfloat16 ResNet-50 step turn its tensors to channels last and back. GradWeaver's images are channels last already.
- **Outside products, convolutions and attention, the two are close** on GPT-2 (46.5 ms against 36.2), and PyTorch's AdamW over 124 M weights costs it 12.5 ms in both precisions: a fused optimizer of ours can win there.

## How PyTorch reaches its speed

PyTorch itself writes few of the kernels that matter: it calls NVIDIA's libraries, and adds fused kernels of its own where they lose time. What each contributes, and where GradWeaver stands:

1. **Vendor libraries for products and convolutions.** cuBLAS (and cuBLASLt) for products, cuDNN for convolutions and normalization: hand-written kernels per GPU generation, chosen per shape by heuristics. cuDNN computes convolutions as implicit products (the matrices are never formed) or by transforms (Winograd for 3 × 3), and with `cudnn.benchmark` it tries its algorithms for each shape on the first step and keeps the fastest ([NVIDIA, convolutions](https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional), [PyTorch's tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)). *GradWeaver:* one tiled product of its own (16 × 16 invocations, blocks of up to 8 × 8 results each on `"vulkan"`, one workgroup buffer, two barriers every 16 steps along the sum), a split-sum variant and a few-rows variant, chosen by a cost formula, not by measuring; convolutions as implicit products through the same tile.
2. **How those kernels are built** ([CUTLASS, "Efficient GEMM"](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)): a hierarchy of tiles (a thread block's tile of C, a warp's tile of it, the tensor-core instruction's), shared-memory tiles in several stages so that the next tiles load while the current one is multiplied (`cp.async` on Ampere), register fragments double-buffered, shared memory laid out without bank conflicts, thread blocks launched in an order that shares the L2 cache, and the sum split (split-K, stream-K) where C has too few tiles to fill the GPU. *GradWeaver:* the split sum only.
3. **Tensor cores, through mixed precision.** `torch.autocast` runs products and convolutions in float16 or bfloat16 with float32 sums and keeps float32 weights; the tuning guide puts it at up to three times faster ([tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)). cuDNN's convolutions use TF32 by default even in float32. *GradWeaver:* `compile.precision: "bfloat16"` or `"float16"` already rounds weights and layer outputs to 16 bits, with float32 masters, and leaves how an op calculates alone: exactly the operands a tensor core takes. What is missing is the kernels.
4. **Channels-last images** for tensor-core convolutions ([tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)). *GradWeaver:* images are channels last already (NHWC), its only layout.
5. **Fused kernels where memory decides.** Attention by FlashAttention-2 (tiles, an online softmax, the backward pass recomputing the scores on chip; up to 9 times standard attention, 73% of the peak forward and 63% backward on A100s: [FlashAttention-2](https://arxiv.org/abs/2307.08691)); fused optimizers, `foreach` (one launch per group of tensors) and `fused=True` (all of Adam's arithmetic in one kernel, "vertical and horizontal fusion": [Adam's documentation](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html)); cuBLASLt's epilogues (a product's bias and GELU in its store); cuDNN's fused convolution, bias and activation. *GradWeaver:* attention after FlashAttention but without matrix units, one row of a head per invocation; element-wise work fused into generated shaders (vertical fusion within a step); a layer's product, bias and activation in one kernel (`dense`, `conv2dBias`); the optimizer's update fused per variable, not across them.
6. **No time lost between kernels.** Launches are asynchronous, memory comes from a caching allocator, and CUDA graphs (`torch.compile(mode="reduce-overhead")`) send a step's launches at once. *GradWeaver:* a step's plan is fixed and its memory planned before it runs; `"cuda"` sends a step's launches as one CUDA graph; `"vulkan"` records every dispatch through the FFI at every step.
7. **A compiler, where the user asks for it.** TorchInductor fuses element-wise work and reductions into Triton kernels, generates products from templates (Triton, CUTLASS) with the following element-wise work fused into their stores, and with `max-autotune` measures candidates of each product against cuBLAS and keeps the fastest ([PyTorch, GEMMs in TorchInductor](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend/)). *GradWeaver:* a compiler of its own from the start (simplification, rewrites, fusion, memory plans): the part of this that it lacks is templates of products tuned by measuring, and fusion into products.

**What Vulkan offers for this.** `VK_KHR_cooperative_matrix` exposes tensor cores and other matrix units as matrices that a subgroup multiplies and adds (`OpCooperativeMatrixMulAddKHR`), on NVIDIA's GPUs since Turing, AMD's since RDNA 3 and Intel's Arc ([the extension](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html)); `VK_KHR_shader_bfloat16` adds bfloat16 to shaders and to those matrices ([the extension](https://docs.vulkan.org/features/latest/features/proposals/VK_KHR_shader_bfloat16.html)); NVIDIA's `VK_NV_cooperative_matrix2` adds matrices of a whole workgroup, flexible sizes, and loads and stores by tensor layouts, with reductions and per-element operations ([the proposal](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_matrix2.html)). NVIDIA showed at Vulkanised 2025 that llama.cpp's Vulkan backend, with these, competes with its CUDA backend and in some cases is faster ([Phoronix, March 2025](https://www.phoronix.com/news/NVIDIA-Vulkan-AI-ML-Success); [the talk's slides](https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T47-Jeff-Bolz-NVIDIA.pdf)). This machine's driver (621.01, Vulkan 1.4.357) has all three, `shaderBFloat16CooperativeMatrix` among its features, and `VK_EXT_subgroup_size_control`. The matrix shapes a driver takes come from an extension function that `node:ffi` cannot call ([the Vulkan plan](2026-12-15-vulkan-backend.md), risks): a table by vendor and architecture serves, checked by compiling a pipeline when the device opens, and Deno and Bun ask the driver.

**How a kernel says it.** Dawn's WGSL extension `chromium_experimental_subgroup_matrix` ([its specification](https://dawn.googlesource.com/dawn/+/refs/heads/main/docs/dawn/features/subgroup_matrix.md)) has the types `subgroup_matrix_left<T, K, M>`, `subgroup_matrix_right<T, N, K>` and `subgroup_matrix_result<T, N, M>` and the builtins `subgroupMatrixLoad`, `subgroupMatrixStore`, `subgroupMatrixMultiply` and `subgroupMatrixMultiplyAccumulate`, and maps them to exactly `VK_KHR_cooperative_matrix`'s instructions. Our kernels are WGSL, compiled by our own compiler to SPIR-V for `"vulkan"` and from that SPIR-V to PTX for `"cuda"`: the same spelling in our compiler gives `"vulkan"` cooperative matrices, gives `"cuda"` `mma.sync` (the PTX writer turns the SPIR-V instructions into tensor-core instructions and `ldmatrix`), and lets `"webgpu"` run the same kernels where a browser ships the feature. One kernel, three backends, as today.

## Where the speed is

In the order of what they gain on the workloads above, with what limits each:

| Where | What it gains | On what |
| --- | --- | --- |
| **A. Matrix units** for products and convolutions of 16-bit operands (cooperative matrices; `mma.sync`) | up to 2 times the float32 peak on GeForce Ampere (71 against 35.6 TFLOPS), 4 times and more on data-centre GPUs and newer GeForce parts | models of `precision: "bfloat16"` or `"float16"`, and quantized ones |
| **B. Products and convolutions as CUTLASS builds them** (tiles of 128, warp tiles, stages in workgroup memory, subgroup operations, a launch order for the L2 cache, split sums) | from 30% of the float32 peak to 60 or 70%: about 2 times on the products | every float32 model; and the same kernels under A |
| **C. Fusion where memory decides**: products' stores (bias, activation, residual sum, a cast), batch normalization with its activation, layer normalization, softmax with cross-entropy, the optimizer over every variable at once | each saves one or two passes over a layer's values; the optimizer saves a launch per variable | ResNet-50 (batch normalization and its activations are memory), GPT-2 (scores of 50,257 classes, layer normalizations), every model's optimizer |
| **D. Attention on matrix units** (FlashAttention-2's forward and backward) | 2 to 4 times today's attention | GPT-2, every Transformer |
| **E. Measured kernel choice**: candidates of each product and convolution timed on the first step and kept per GPU, as `cudnn.benchmark` and `max-autotune` do | 10 to 30% where the cost formula picks wrongly | every model |
| **F. Time between kernels**: recorded command buffers replayed (`"vulkan"`), fewer barriers, evaluation without a trip to the host | a fixed cost a step, large for small models | the small benchmarks, evaluation |

A and B carry GPT-2's products and ResNet-50's convolutions; C is ResNet-50's largest gap today (its batch normalization, [above](#where-the-time-goes-today)) and needs nothing new, so it comes first; D is GPT-2's next; E and F hold the small benchmarks' lead. A float32 model gains only from B to F: matrix units would take its products in TF32, which changes its results ([decision 2](#decisions), [open question 1](#open-questions)).

## Design

### Matrix units in the kernels

- **WGSL's spelling, our compiler's instructions.** `src/backend/vulkan/wgsl/` takes `enable chromium_experimental_subgroup_matrix;`, its three types and its builtins, and writes `OpTypeCooperativeMatrixKHR`, `OpCooperativeMatrixLoadKHR`, `OpCooperativeMatrixStoreKHR` and `OpCooperativeMatrixMulAddKHR` with the `CooperativeMatrixKHR` capability, the Vulkan memory model, and a full subgroup of a fixed size (`VK_EXT_subgroup_size_control`). Element types: float16, bfloat16 (`VK_KHR_shader_bfloat16`, a bfloat16 component type), float32 results; int8 with int32 results for quantized models later. The PTX writer (`src/backend/cuda/ptx/`) writes the same SPIR-V as `ldmatrix` and `mma.sync.aligned.m16n8k16` of bf16 or f16 into f32, which every GPU of compute capability 8.0 and later has (7.x has f16 only).
- **Which shapes.** A table by vendor and architecture (NVIDIA: 16 × 16 × 16 of f16 and bf16 into f32; AMD RDNA 3 and Intel Arc by their drivers' lists), each entry checked by compiling a pipeline when the device opens; Deno and Bun read the driver's list. A device without matrix units, or without the shape a kernel asks for, gets the kernels of B.
- **bfloat16 in 16 bits.** `"vulkan"` holds bfloat16 in float32 today (`src/backend/vulkan/dtypes.js`); where the device has `shaderBFloat16Type`, it holds it in 16 bits, as float16 is held, so that a `precision: "bfloat16"` model moves half the bytes and its products' operands load as they are.
- **Who gets them.** A product or convolution whose two operands are float16 or bfloat16 and whose result sums in float32: the kernels of a model of `precision: "bfloat16"` or `"float16"`, of a precision plan that gives a layer such weights and outputs, and of `dequantizedMatmul` (int8 and int4 codes become 16-bit operands as they load). Results agree with the CPU's within the agreement rules of a 16-bit model (`agreement.js`), as other GPU results do: the products of 16-bit values are exact in float32, and only the order of the sums differs.

### The products and convolutions (B, under A too)

One template, written once in WGSL and specialized per shape, as CUTLASS's are:

- a workgroup tile of C (128 × 128 or 128 × 64 where the product is large, smaller where it is not) in subgroups' tiles (64 × 64 or 32 × 64), each a grid of matrix-unit tiles (A) or of register blocks (B);
- the tiles of A and B along the sum in two or three stages of workgroup memory, the next loaded while the current one is multiplied (on `"cuda"`, `cp.async`), the rows padded or swizzled against bank conflicts, loads of vec4 (16 bytes) from global memory;
- workgroups launched along the diagonal of C's tiles in groups, so that neighbours share the L2 cache;
- the sum split (as `matmul.split` does) where C's tiles are too few for the GPU's multiprocessors;
- a store that applies what the fusion gives it ([C](#fusion-c)) and the result's dtype.

Convolutions are the same template on an image unfolded into rows as it loads (implicit products: `conv-tiled.js` does it with today's tile), their input gradient and kernel gradient too, channels last as GradWeaver's images are; a 1 × 1 convolution is a plain product. Winograd for 3 × 3 is [open question 3](#open-questions).

### Fusion (C)

- **Into a product's store:** the element-wise work after a product or convolution that the fusion pass groups today (bias, activation, a residual sum, a cast to the next layer's dtype), so that the result is written once. The fusion pass (`src/core/compiler/fusion.js`) learns that a product can lead a group.
- **Batch normalization** in training: the statistics of a convolution's output read in the pass that normalizes it, the normalization with its activation (and the residual sum of ResNet's blocks) in one pass, the gradient in two (sums, then the values): the passes ResNet-50 spends its memory time in.
- **Layer normalization** in one pass a row (the shared kernels have it for normalization by groups: `normalize.groups`); **softmax with cross-entropy**: the loss and its gradient from the scores without a softmax written out, which GPT-2's 50,257 classes make large.
- **The optimizer over all variables at once:** the update of every variable of a dtype in one dispatch over a table of their offsets, as `foreach` and `fused=True` do; and on `"vulkan"` and `"cuda"` the weights' float32 masters updated in the same pass.

### Measured choice (E)

On a step's first run, the candidates of each product and convolution (the template's tiles and stages, split sums, the plain kernels) are timed on the device and the fastest kept, per GPU, driver and shape, in a cache on disk beside the compiled pipelines, so that the next process takes it at once. The cost formulas stay as the choice before any measurement, and for devices where timing is not possible.

### Time between kernels (F)

`"vulkan"` records a step's command buffer once and replays it while the plan's buffers stay the same, as `"cuda"` replays a CUDA graph; barriers only where `hazards.js` finds one (it does today) and dispatches of one level of the plan without barriers between them. An evaluation keeps its sums on the device and reads them once; a prediction gives its outputs on the device where the caller asks for them there (`predict()` already can, with inputs on the device).

### Where `"cuda"` comes in

`"vulkan"` comes first: it is the one that reaches every vendor's GPU. `"cuda"` gets every kernel from the same WGSL through the PTX writer, so each step serves both. `"cuda"` is also the way out where `"vulkan"` stalls below its target: PyTorch's kernels are CUDA's, so on `"cuda"` the same kernel can be compared with cuBLAS's and cuDNN's instruction by instruction (Nsight Compute; `torch.profiler` for which of them PyTorch runs), and written with what Vulkan does not expose (`cp.async`, `ldmatrix`'s layouts, a chosen register count); what is learned there goes back to the WGSL template where Vulkan can say it, and stays a `"cuda"` kernel where it cannot.

## Steps

Each step is measured before and after on the workloads of the [goal](#goal) and ends with its tests, the documents it touches, and a rebuilt `dist/`.

1. **Measure as PyTorch is measured.** `tests/bench/large-profile.mjs`: the large networks' training step, evaluation and prediction, per kernel and per op on `"vulkan"` and `"cuda"`, with each kernel's operations and bytes, so that its TFLOPS and GB/s say how far it is from the GPU's peak; `large_reference.py` gains the evaluation, channels-last images and the fused AdamW of PyTorch's guide, and a profile of its kernels (`torch.profiler`); a micro-benchmark of single products and convolutions at the networks' shapes beside `torch.matmul` and `torch.nn.functional.conv2d` in float32 and bfloat16. In WSL, `torch.compile` as the stretch. **Done when** every row of the goal has its numbers and its profile on both sides.
   - **Done (2026-12-16).** `tests/bench/large-profile.mjs` (a training step, an evaluation and a prediction of ResNet-50 and GPT-2 small on `"vulkan"` or `"cuda"`, by kind of work with the TFLOPS or GB/s that the graph's work gives, and by kernel), `large_profile_reference.py` (PyTorch's, `torch.profiler`, each kernel given to its aten op), `large-products.mjs` with `large_products_reference.py` (every product and convolution of the two training steps alone, from the model's graph, beside `torch.matmul`, `F.conv2d` and its gradients in float32, TF32 and bfloat16), and `large_reference.py` with the evaluation, `--guide` (channels last, `fused=True`) and `--compile` (in WSL, PyTorch 2.15 with Triton). The large networks take compile options (`large-networks.mjs`). The goal's table has the numbers; the products of the second run are `tests/bench/baselines/2026-12-16-large-products.json`.
   - **Found, measuring:** an idle GPU takes a second or so to reach its clocks, and between short runs it falls to a slower state (P3: 600 to 960 MHz, its memory at half speed). A step's median of ten from cold was up to 1.7 times too long (PyTorch's bfloat16 ResNet-50: 40 ms, 25 after a warm-up), a kernel of a third of a millisecond timed alone twice as long. Every tool now runs two seconds before it times, and a single product is repeated for 40 ms of work.
   - **Found, the products** (GPT-2's 219 a step, alone): `"vulkan"` 199.3 ms (15.2 TFLOPS), PyTorch 137.9 in float32 (22.0), 96.1 in TF32 (31.6), 50.5 in bfloat16 (60.1). The forward products reach 15.5 to 17.8 TFLOPS against cuBLAS's 19.7 to 21.3; the gradients a little less; the largest single gap is the gradient of the scores' input, a sum over 50,257 classes: 33.7 ms against 19.3. On this GeForce, TF32 takes cuBLAS 1.44 times as far as float32, though its peak is float32's ([open question 1](#open-questions)).
   - **Found, the convolutions** (ResNet-50's 161 a step, alone): `"vulkan"` 35.7 ms (10.9 TFLOPS), PyTorch 25.5 in float32, 18.3 in TF32, 9.9 in bfloat16. The input's gradient of a stride-2 convolution takes 3 to 4 times cuDNN's: ours computes every position of the output's gradient spread out with zeros, three quarters of them zeros (step 6 divides it by the stride's phases); the kernel's gradients take 2 to 2.7 times, the forward ones 1.7 to 2.
   - **Found, evaluation:** ResNet-50's prediction takes 14.0 ms of GPU on `"vulkan"`, PyTorch's 13.0 in float32: level. GPT-2's 80.0 against 60.0. An `evaluate()` of ours loads and sends its samples (10 ms of ResNet-50's 25 by the clock), where PyTorch's tensors are on the GPU already: the goal compares GPU time, and step 8 loads the next batch while one runs.
   - **Found, `"cuda"`:** slower than `"vulkan"` on both large networks (GPT-2's step 340 ms of GPU against 321, ResNet-50's 80 against 73), with the same kernels: the PTX writer's code, for step 4 to look at.
   - **Found, joined products:** PyTorch's GPT-2 projects queries, keys and values with one product of 768 × 2,304; ours with three of 768 × 768 (and their gradients): products that read the same input, joined into one, are a rewrite for step 5.
   - **Found, `torch.compile`** (WSL, PyTorch 2.15): in bfloat16, ResNet-50's step 17.7 ms and its evaluation 4.5 (`default` mode), GPT-2's 81.9 and 23.7 (`max-autotune` 83.8 and 24.4); in float32 no faster than eager (ResNet-50 52.2 ms against 41.6).
   - **Fixed with it:** `"vulkan"` lost the device, or gave wrong results after, where a large result was freed before the work that writes it had run (a prediction whose outputs stay on the device, disposed at once): the block of its own was destroyed at once. Now a block left empty is destroyed once the work sent and recorded so far has run (`afterWork()` of `commands.js`, `memory.js`); `tests/cases/vulkan/device.js` has the case. The barriers' and commands' Vulkan flags moved to `driver/flags.js`.
   - **Open:** the bfloat16 GPT-2 small's prediction on `"vulkan"` takes 86 to 1,278 ms between runs (its products and attention ten times slower), at full clocks, with memory to spare, on any tokens, where float32's and the same evaluation's do not vary: for step 3, which changes how bfloat16 is held. Our bfloat16 today (held in float32, no matrix units) trains no faster than float32 (ResNet-50 74.0 ms, GPT-2 329.3).
2. **Fusion where memory decides (C).** Batch normalization in training as cuDNN makes it: the statistics in one pass, the normalization with its activation (and a residual sum) in the next, the gradient in two; layer normalization in one pass a row; softmax with cross-entropy without the softmax written out; the optimizer over every variable of a dtype in one dispatch. **Done when** ResNet-50's batch normalization takes no more than PyTorch's in float32 (7.1 ms), and the time outside products, convolutions and attention of both steps is no more than PyTorch's (step 1's profiles).
3. **bfloat16 in 16 bits on `"vulkan"`** where the device has `shaderBFloat16Type`; a ResNet-50 and a GPT-2 small of `precision: "bfloat16"` train on `"vulkan"` and `"cuda"` and their losses follow float32's. **Done when** both models train in bfloat16 on both backends, with their speed measured (no matrix units yet).
4. **Cooperative matrices in the compiler.** The WGSL extension, its SPIR-V, the shape table and the check at device creation; on `"cuda"`, the PTX writer's `mma.sync` and `ldmatrix`. A first product on matrix units. **Done when** a product of 4,096 × 4,096 × 4,096 bfloat16 values reaches 60% of `torch.matmul`'s bfloat16 TFLOPS on `"vulkan"`, and the compiler's cases (`tests/cases/vulkan/compiler.js`) cover every builtin.
5. **The template of products** (B and A): tiles, stages, swizzled workgroup memory, launch order, split sums, the following element-wise work fused into the store; matmul, dense, matmulTransposed and dequantizedMatmul through it; the measured choice (E) between its variants. **Done when** the products of GPT-2 small's training step take no more than 1.25 times cuBLAS's time at the same precision, float32 and bfloat16, each shape measured beside `torch.matmul`.
6. **Convolutions on the template**, forward and both gradients, channels last. **Done when** ResNet-50's convolutions take no more than 1.2 times cuDNN's time at the same precision, layer by layer.
7. **Attention on matrix units** (D), forward and backward, with dropout. **Done when** GPT-2 small's attention takes no more than PyTorch's `scaled_dot_product_attention` at the same precision.
8. **Time between kernels (F)** on `"vulkan"`: command buffers replayed, evaluation and prediction kept on the device. **Done when** the eight benchmarks train and predict on `"vulkan"` no slower than on `"cuda"`.
9. **The goal, measured.** Every row of the table in float32 and in mixed precision, `"vulkan"` and `"cuda"` beside PyTorch eager and `torch.compile`; the README, the website's speed comparison and `tests/bench/README.md` updated. **Done when** the goal's condition holds, or what is left is named with its measurement.
10. **The other vendors**, when their GPUs are at hand: the shape table checked against AMD's and Intel's drivers, the template tuned there, against PyTorch on ROCm or XPU ([open question 4](#open-questions)).

Steps 2, 3 and 4 can start at once; 5 needs 4; 6 needs 5; 7 needs 4; 8 needs nothing and can go beside the others. Where a step on `"vulkan"` stalls below its condition, its `"cuda"` counterpart is the diagnosis ([above](#where-cuda-comes-in)).

## Decisions

Proposed, for the owner to confirm or change:

1. **`"vulkan"` first, `"cuda"` from the same kernels**, and `"cuda"` as the place to diagnose where `"vulkan"` stalls: no kernel is written for one backend alone until the shared one has been measured.
2. **Matrix units only for 16-bit operands.** A float32 model keeps float32 arithmetic everywhere ([the Vulkan plan's decision 7](2026-12-15-vulkan-backend.md#decisions)); mixed precision is asked for with `compile.precision` or a precision plan, as PyTorch's is with autocast. No TF32 behind the user's back ([open question 1](#open-questions)).
3. **Dawn's WGSL spelling** for matrices in our compiler, not a spelling of our own, so that the kernels can run on `"webgpu"` where a browser ships it.
4. **The opponent is PyTorch's eager mode as its guide tunes it**, at the same precision; `torch.compile` is measured and reported, not the condition.
5. **Measured kernel choice, cached per GPU**, beside the cost formulas, which stay for the first step's plan and where nothing can be timed.

## Open questions

1. **TF32 as an option?** On GeForce Ampere its peak is float32's, but cuBLAS reaches 1.4 to 1.5 times its float32 speed with it (step 1); on data-centre GPUs and newer ones its peak is 2 to 8 times float32's. A `compile` option that lets float32 products use it (as `torch.backends.cuda.matmul.allow_tf32`) would change float32 results within TF32's precision: worth offering, off by default?
2. **Loss scaling for float16.** bfloat16 needs none; float16 gradients underflow without it (PyTorch's `GradScaler`). Built into `precision: "float16"` training, or left to the user?
3. **Winograd for 3 × 3 convolutions** (fewer multiplications, more memory traffic, less exact): only if step 6 stalls on ResNet's 3 × 3 layers.
4. **Other vendors:** AMD's and Intel's GPUs are not at hand, nor are PyTorch's ROCm and XPU builds measured on them; the goal is stated for NVIDIA until they are.
5. **`VK_NV_cooperative_matrix2`** (workgroup-wide matrices, tensor addressing) is NVIDIA's alone: worth a kernel variant where it exists, once the KHR template stands?

## Risks

- **Matching cuBLAS is a known hard problem.** Its kernels are tuned per GPU generation by people who know the hardware's undocumented details; the template may stall at 60 to 70% of it on some shapes. The measured choice keeps the best of several, and `"cuda"` shows where the difference is.
- **Drivers differ.** Cooperative matrices are new on some drivers (NVIDIA's on Blackwell laptops crashed in the property query in one report); every kernel needs the plain variant as its fallback, and the probe at device creation decides.
- **Our compiler carries the load.** Every new instruction is a SPIR-V instruction to write and a PTX instruction to translate; `spirv-val` checks the first, the conformance sweep both.
- **The small benchmarks must not get slower.** Larger tiles and stages lose on small products; the measured choice keeps the small kernels where they win.
