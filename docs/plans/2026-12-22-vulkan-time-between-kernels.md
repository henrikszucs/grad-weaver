# Plan: Time between kernels on `"vulkan"` (barriers, a submit's end, recorded work replayed)

**Status:** begun (2026-12-22). The owner asked on 2026-12-22 for step 8 of [faster than PyTorch](done/2026-12-16-faster-than-pytorch.md) as a plan of its own, and for its start. Step 1 done (2026-12-22): measured, [what was found](#where-the-time-goes-measured-2026-12-22), and the two tools that measure it. Step 2 done (2026-12-22, [what was found](#step-2-barriers-what-was-found-2026-12-22)): barriers of the compute and transfer stages; shakespeare's training step 1.914 ms to 1.610 (`"cuda"`: 1.514), ResNet-50's 6% faster in bfloat16, the graph networks' 7% and 14%, the GPU's time of a prediction 21% to 37% shorter for one sample and 7% to 32% for a batch. Next: step 3, which waits for the owner's [decision 2](#decisions-proposed), and step 4, which does not.
**Date:** 2026-12-22
**Related:** [faster than PyTorch](done/2026-12-16-faster-than-pytorch.md) (its step 8 and its design, [time between kernels (F)](done/2026-12-16-faster-than-pytorch.md#time-between-kernels-f), which this plan takes over), [the Vulkan backend](2026-12-15-vulkan-backend.md), [the CUDA backend](2026-12-15-cuda-backend.md) (its launches replayed as CUDA graphs, `src/backend/cuda/device/launches.js`), [the zoo's gaps and float32](done/2026-12-21-zoo-gaps-and-float32.md) (its step 9: the graph networks' steps on `"vulkan"`), [docs/architecture/vulkan.md](../architecture/vulkan.md)

## Goal

`"vulkan"` is the backend that reaches every vendor's GPU: on AMD's and Intel's it is the only native one, and what its time between kernels costs there is lost. The RTX 3090 runs both it and `"cuda"`, from the same kernels (`"cuda"` writes `"vulkan"`'s SPIR-V as PTX), so the difference between the two there is what `"vulkan"`'s way of sending work costs: its barriers, its submits and their waits, its recording.

**Done when**, on the RTX 3090, the eight benchmarks train and predict (one sample, and the benchmark's batch) on `"vulkan"` no slower than on `"cuda"` (`training/compare.mjs --devices gpu`, `inference/inference.mjs --devices gpu`, the same hour), and so do the zoo's graph networks (`zoo/zoo.mjs gcn gat`), whose steps took two to three times their kernels' time on `"vulkan"`; the large networks no slower than before (`large/large-clock.mjs`: ResNet-50 in float32 and bfloat16, GPT-2 small in bfloat16); or what is left is named here with its measurement. That is step 8's condition, with the graph networks added.

## Where it stands

Milliseconds on `"vulkan"` / on `"cuda"`, and the first as a multiple of the second (above 1, `"vulkan"` is slower): the baselines of 2026-12-22 (`2026-12-22-goal-gpu.json`, `-goal-gpu-mnist-cnn.json`, `-goal-inference-gpu.json`) and, for the graph networks, of 2026-12-21 (`2026-12-21-zoo-graphs.json`, float32, a prediction of the graph):

| Benchmark | A training step | A prediction of one sample | A prediction of a batch |
| --- | ---: | ---: | ---: |
| mnist | 0.586 / 0.553 (1.06) | 0.105 / 0.070 (1.50) | 0.141 / 0.126 (1.12) |
| fashion-mnist | 0.503 / 0.505 (0.99) | 0.111 / 0.092 (1.20) | 0.145 / 0.122 (1.19) |
| cifar10 | 0.914 / 1.018 (0.90) | 0.110 / 0.055 (2.00) | 0.288 / 0.229 (1.26) |
| cifar10-cnn | 1.276 / 1.306 (0.98) | 0.157 / 0.077 (2.05) | 0.522 / 0.414 (1.26) |
| cifar100 | 0.934 / 0.964 (0.97) | 0.127 / 0.081 (1.56) | 0.322 / 0.266 (1.21) |
| california-housing | 0.294 / 0.341 (0.86) | 0.117 / 0.041 (2.86) | 0.100 / 0.043 (2.30) |
| shakespeare | 1.812 / 1.554 (1.17) | 0.356 / 0.170 (2.09) | 1.006 / 0.902 (1.12) |
| mnist-cnn | 0.793 / 0.833 (0.95) | 0.149 / 0.097 (1.53) | 0.273 / 0.231 (1.18) |
| GCN (the zoo) | 1.499 / 1.353 (1.11) | 0.464 / 0.275 (1.69) | |
| GAT (the zoo) | 2.435 / 2.043 (1.19) | 0.811 / 0.474 (1.71) | |

So `"vulkan"` trains six of the eight as fast as `"cuda"` or faster, and predicts every one more slowly, by 12% to 2.9 times: most where a call is a few small dispatches.

## Where the time goes (measured, 2026-12-22)

With `tests/bench/kernels/vulkan-spans.mjs` (the GPU's busy time of each call or step beside the clock: a timestamp at the start and the end of each command buffer, none between, the busy time the union of those spans; and the host's calls into Vulkan by function) and `tests/bench/kernels/vulkan-latency.mjs` (a submit's end, asked each way Vulkan has), on the RTX 3090 (NVIDIA's driver 621.01, Windows 11, Node 26.13), 300 predictions or 60 training steps after a warm-up; milliseconds, or µs where said:

1. **A prediction is the host's time; a training step of the convolutional networks or shakespeare the GPU's.** The GPU works 16 to 58 µs of a prediction of one sample's 93 to 164 µs (shakespeare: 167 µs of 354), and a training step of shakespeare, cifar10-cnn and mnist-cnn keeps it busy 96% to 98% of the time (1.873 ms of 1.914; 1.252 of 1.291; 0.807 of 0.844), where one of the networks of Dense layers keeps it busy 13% to 32% (california-housing 0.074 of 0.321, mnist 0.106 of 0.847, cifar10 0.330 of 1.041): those are the host's, its work for the step (the batch made and sent, the plan run) with the device's recording and waits; `"cuda"`'s took 0.313, 0.577 and 0.814 ms.
2. **Barriers cost about 2 µs of the GPU's time each.** `hazards.js` recorded every barrier as `ALL_COMMANDS` to `ALL_COMMANDS` with `MEMORY_WRITE` to `MEMORY_READ | MEMORY_WRITE`. The same barriers as the compute and transfer stages, with the shaders' and the copies' writes to their reads and writes (what the device records between a submit's start and its barrier to the host), took the GPU's time of shakespeare's training step (184 dispatches, 158 barriers) from 1.785 ms to 1.481, 1.9 µs a barrier, with the losses after 60 steps the same to the last digit: measured first with a variant of `vulkan-spans.mjs` that recorded them so, once each (the RTX 3090 shares the display: [risks](#risks)); [step 2](#step-2-barriers-what-was-found-2026-12-22) made it so and measured it again (1.873 to 1.569). The first measurement:

    | | full barriers | compute and transfer | `"cuda"` |
    | --- | ---: | ---: | ---: |
    | shakespeare, a training step (GPU) | 1.825 (1.785) | 1.520 (1.481) | 1.517 to 1.554 |
    | shakespeare, a prediction of one (GPU) | 0.328 (0.159) | 0.286 (0.108) | 0.170 |
    | mnist-cnn, a training step (GPU) | 0.811 (0.776) | 0.761 (0.728) | 0.817 to 0.833 |
    | mnist-cnn, a prediction of one (GPU) | 0.143 (0.045) | 0.125 (0.030) | 0.097 |
    | california-housing, a training step (GPU) | 0.359 (0.073) | 0.355 (0.043) | 0.290 to 0.341 |

3. **A submit's end is told 20 µs after the GPU has done its work.** A submit of one command buffer that writes a word into host memory (`vulkan-latency.mjs`): the word arrives 3 to 4 µs after `vkQueueSubmit` returns; the timeline semaphore reads the submit's value 24 to 26 µs after it, a fence (`vkGetFenceStatus`) 25 µs, and `vkWaitSemaphores` returns after 28 µs. A submit without a command buffer signals at once (0.4 µs; `vkWaitSemaphores` 2 µs): the time is the driver's, from a command buffer's end to its signal, whichever way it is asked (medians of 2,000 submits; the 10th and 90th percentiles of each wait within 4 µs of its median, all of them in `tests/bench/README.md`).
4. **A wait is polled on each turn of the event loop.** A prediction of california-housing: `submit()` resolves 71 µs after it is called, for 19 µs of the GPU's work: `vkQueueSubmit` 11 µs, the work, the 20 µs, and 20 polls of the semaphore (1 µs each in the FFI, and the turn). One of shakespeare polls 128 times, a training step of it 717 times (0.44 ms of calls, while the GPU works). `"cuda"`'s `submit()` resolves 7 µs after it is called: it waits in its copy to the host, inside the driver.
5. **Recording costs 0.3 to 1.1 µs a call into Vulkan.** A push of constants 0.3, a bind or a dispatch 0.5 to 0.9, a barrier 0.7 to 1.1, the start of a command buffer 2 to 9: california-housing's prediction (3 dispatches, 6 barriers, 2 copies) is recorded in about 15 µs, shakespeare's (30 dispatches, 31 barriers) in 71, its training step (184, 158) in 0.40 ms; `vkQueueSubmit` takes 10 to 26 µs more, and about as long for a command buffer recorded once and submitted again (`vulkan-latency.mjs`: 9.8 µs, 10.7 recorded each time). A training step hides its recording behind the GPU's work (it is sent every 64 dispatches); a prediction waits for all of it. `"cuda"` sends a run of launches it has seen before as one CUDA graph: shakespeare's prediction and training step are one `cuGraphLaunch` each (9 to 12 µs).

So a prediction of shakespeare on `"vulkan"` was its recording (71 µs), a submit (15), the GPU's work (167, of which about 50 were barriers), the semaphore's 20 µs and the polls; each has its part below.

## Design

### Barriers for what the device records

Between a submit's start and its barrier to the host, the device records dispatches (the compute stage; their reads and writes are storage accesses through buffer addresses) and copies (the transfer stage). Its barriers say so: `COMPUTE_SHADER | TRANSFER` to `COMPUTE_SHADER | TRANSFER`, `SHADER_WRITE | TRANSFER_WRITE` to `SHADER_READ | SHADER_WRITE | TRANSFER_READ | TRANSFER_WRITE`. That is all the hazards between them need: the first command of a command buffer, which follows earlier submits' work, has that work in its first scope by submission order. The barrier at a submit's end (`ALL_COMMANDS` to `HOST`) stays, and so does the host's side of a submit (its writes into coherent memory before `vkQueueSubmit` are visible to the device). A command the device does not know the stages of gets a full barrier still (there is none today: no indirect dispatches, no descriptor sets).

### A submit's end, from the GPU's own write

Each submit ends with its number written into a word of host-visible, coherent memory: a barrier (everything before it to the transfer stage and the host, its writes made available), a fill of the word (`vkCmdFillBuffer`), then the barrier to the host that ends a submit today. A wait reads the word, a load from mapped memory and not a call into Vulkan, with `Atomics.load` (an acquire on every host: on ARM, a later load of the results cannot be taken before it); the results' reads resolve once it has the number. The semaphore stays what lets go of command buffers and memory (`#reclaim()`): a command buffer the driver has not seen end may not be reset. The word holds the low 32 bits of the submit's number and is compared as such, never far behind (a few submits are in flight at most).

This reads results once the GPU has written them and said so in memory, not once Vulkan says the submit has ended: outside Vulkan's guarantee, which orders the host's reads after a wait on a semaphore or a fence. Hence [decision 2](#decisions-proposed) and the test of [step 3](#steps).

### Recorded work replayed

As `"cuda"`'s `launches.js` keeps runs of launches it has seen before as CUDA graphs: a run of dispatches between copies (the same pipelines, push constants and grids, by a hash checked by comparison) seen a second time is recorded into a secondary command buffer (`VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT`: a plan may be in flight twice) with its barriers, and executed by `vkCmdExecuteCommands` from then on; the copies (their staging memory changes each time) stay in the primary command buffer, and the hazards at a run's edges are those of the run as a whole (its reads and writes). A plan's dispatches take the same push constants while its buffers stay the same, as they do for `"cuda"`'s graphs; a run whose buffers moved is a new run, recorded the first time again. The secondary command buffers are kept per device, the most recent few dozen (as `REMEMBERED` keeps CUDA graphs), and freed with it.

### Evaluation's sums on the device

From the design of F: an evaluation keeps its sums on the device and reads them once, a prediction gives its outputs on the device where the caller asks for them there (`predict()` already can, with inputs on the device). A pass already reads a step's losses while the next one runs (`src/model/pass.js`), so this is measured before it is built: an evaluation's step beside a training step's, on `"vulkan"` and `"cuda"`.

## Steps

Each step is measured before and after with `vulkan-spans.mjs` (and `vulkan-latency.mjs` where it is about a submit's end), checked on lavapipe in WSL before it runs on the RTX 3090, and ends with its tests, the documents it touches, and a rebuilt `dist/`.

1. **Measure.** `tests/bench/kernels/vulkan-spans.mjs` and `tests/bench/kernels/vulkan-latency.mjs`, in the catalog; [where the time goes](#where-the-time-goes-measured-2026-12-22). **Done when** each part of the time has its number.
   - **Done (2026-12-22).** The numbers above. The two tools wrap the process's Vulkan (the driver's functions, which the devices read at each call), as the lost-device cases do (`tests/cases/vulkan/lost.js`); `vulkan-spans.mjs` takes `--backends vulkan,cuda`, `"cuda"`'s side the clock and its calls into CUDA, without spans.
2. **Barriers for what the device records** ([design](#barriers-for-what-the-device-records)): `hazards.js`'s barrier; a unit test of the barriers a device records, with a driver of its own (no GPU). **Done when** the `vulkan` category passes on lavapipe and on the RTX 3090, and the eight benchmarks, the graph networks and the large networks are measured before and after.
   - **Done (2026-12-22)**, [what was found](#step-2-barriers-what-was-found-2026-12-22).
3. **A submit's end, from the GPU's own write** ([design](#a-submits-end-from-the-gpus-own-write)), if the owner agrees ([decision 2](#decisions-proposed)). **Done when** a prediction's `submit()` resolves within a few µs of the GPU's last write (`vulkan-spans.mjs`), and a case reads results the moment the word has its number, many times (shakespeare's predictions beside the semaphore's, on lavapipe and the RTX 3090), and finds them the same.
4. **Recorded work replayed** ([design](#recorded-work-replayed)). **Done when** a prediction of shakespeare and a training step of california-housing record no more than their copies and a few commands the second time (`vulkan-spans.mjs`: the calls into Vulkan by function), the `vulkan` category passes with replay and without it (a run of each), and the benchmarks are measured.
5. **Evaluation's sums on the device** ([design](#evaluations-sums-on-the-device)): measured first. **Done when** an evaluation's step is within a training step's time on `"vulkan"`, or it is measured and recorded here why not.
6. **Measured.** The goal's table again, the same hour on both backends, with the large networks and the graph networks; `docs/architecture/vulkan.md`, the README's `"vulkan"` row, the website's speed comparison and `tests/bench/README.md` updated. **Done when** the goal's condition holds, or what is left is named with its measurement.

### Step 2: barriers, what was found (2026-12-22)

`hazards.js` records its barriers with the compute and transfer stages and the shaders' and copies' accesses; `tests/unit/backends/vulkan-commands.test.js` checks each barrier a device records, on a driver of its own (it fails on the barriers before). The `vulkan` category passed on lavapipe (409, 37 skipped) and on the RTX 3090 (436, 10 skipped), whose conformance sweep compares every op with the CPU.

`vulkan-spans.mjs --backends vulkan,cuda` before and after, the same hour: ms by the clock, the GPU's busy time in brackets, `"cuda"` of the second run (every row in `tests/bench/README.md`):

| | before | after | `"cuda"` |
| --- | ---: | ---: | ---: |
| shakespeare, a training step | 1.914 (1.873) | 1.610 (1.569) | 1.514 |
| cifar10-cnn, a training step | 1.291 (1.252) | 1.215 (1.181) | 1.319 |
| mnist-cnn, a training step | 0.844 (0.807) | 0.780 (0.724) | 0.830 |
| shakespeare, a prediction of one | 0.354 (0.167) | 0.294 (0.115) | 0.160 |
| cifar10-cnn, a prediction of one | 0.164 (0.058) | 0.146 (0.039) | 0.073 |
| mnist-cnn, a prediction of one | 0.164 (0.045) | 0.150 (0.032) | 0.106 |
| california-housing, a prediction of one | 0.110 (0.019) | 0.107 (0.012) | 0.045 |

The large networks by the clock (`large-clock.mjs --backends vulkan`, the barriers before and after alternated, two rounds; ms a training step / a prediction): ResNet-50 in bfloat16 from 20.86 and 20.80 / 6.76 and 5.80 to 19.61 and 19.62 / 5.22 and 5.24; in float32 from 42.01 and 42.20 / 13.90 and 14.04 to 40.55 and 41.04 / 12.01 and 11.93; GPT-2 small in bfloat16 from 88.72 and 88.97 / 26.77 and 26.67 to 87.27 and 88.39 / 26.29 and 26.69. So ResNet-50 trains and predicts faster on `"vulkan"` than the goal's numbers of the morning on `"cuda"` (20.9 / 5.35 in bfloat16, 42.7 / 12.1 in float32), and GPT-2 small trains in 1.03 to 1.04 times PyTorch's bfloat16 step (84.7 ms; 1.05 in the rounds before, 1.06 in the goal's run). The graph networks (`zoo.mjs gcn gat --backends vulkan --precisions float32`, alternated likewise): the GCN from 1.40 and 1.37 / 0.47 and 0.46 to 1.29 and 1.28 / 0.41 and 0.42, the GAT from 2.42 and 2.41 / 0.79 and 0.82 to 2.05 and 2.09 / 0.68 and 0.68; `"cuda"`'s of 2026-12-21: 1.35 / 0.27 and 2.04 / 0.47.

What is left: the training steps that are the GPU's are at `"cuda"`'s pace or faster, shakespeare's 1.06 times (1.00 in the first measurement); the predictions, which are the host's, take 1.1 to 2.4 times `"cuda"`'s (one less, where `"cuda"` took twice its own time of the run before): steps 3 and 4.

## Decisions (proposed)

1. **Barriers of the compute and transfer stages**, not of all commands: within Vulkan's rules for what the device records, and 1.9 µs of the GPU's time saved a barrier on the RTX 3090.
2. **A submit's end read from the GPU's own write**, for the results' reads and the waits; the semaphore for command buffers and memory. Outside Vulkan's guarantee (above), worth about 20 µs a wait on NVIDIA's Windows driver, which is a sixth of a prediction of one sample; with `Atomics.load` on the host's side and a barrier that makes the results available before the word is written on the GPU's. If the owner would keep to the guarantee, the 20 µs stay and the rest of the plan stands.
3. **Secondary command buffers for replay**, executed from a primary that holds the copies, not whole primaries replayed (which would need the copies' staging memory fixed per plan).
4. **Two new benchmarks**, not a mode of `webgpu-profile.mjs`: its timing writes a timestamp before and after every dispatch, each once all the work before it has run, which changes the time between kernels that is measured here; `vulkan-spans.mjs` stamps a command buffer's start and end only. (`timestamps.js` and `docs/architecture/vulkan.md` said that timing put a barrier before every dispatch; it never did, since barriers follow hazards (2026-12-15), and both say so now.)

## Open questions

1. Decision 2 is the owner's: the results read once the GPU has written them, outside what Vulkan promises, or the semaphore kept for them.
2. The other vendors' drivers (AMD's RADV and AMDVLK, Intel's ANV): what a barrier costs there and how late their semaphores are told, unmeasured until such a GPU is at hand (as step 10 of faster than PyTorch).
3. NVIDIA's driver on a native Linux: the semaphore's lateness may be Windows' (its kernel's scheduling of the GPU); WSL has only lavapipe for Vulkan.

## Risks

1. **The RTX 3090 shares the display:** a device lost there resets it. On 2026-12-22 a scratch version of `vulkan-spans.mjs` lost it once: its query pool, made on the first device, was used in the next device's command buffers after the first was removed (Vulkan requires a pool and the command buffer it is written in to share their device). The tool keeps one pool per device and destroys it with the device; every step runs on lavapipe in WSL first, then once on the GPU.
2. **Barriers too narrow:** a race gives wrong values without an error. The device records nothing beyond dispatches and copies today; a command of another kind must get its own stages, which the unit test of step 2 names. The conformance sweep and the training cases on the RTX 3090 compare every op with the CPU.
3. **A result read before it has arrived** (decision 2): the case of step 3, and the barrier before the word.
4. **Replay keeps stale work:** a run is replayed only where its commands are the same, compared, not only hashed; a device destroys its secondary command buffers with it.
