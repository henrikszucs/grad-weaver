# Plan: Time between kernels on `"vulkan"` (barriers, a submit's end, recorded work replayed)

**Status:** done (2026-12-22). The owner asked on 2026-12-22 for step 8 of [faster than PyTorch](2026-12-16-faster-than-pytorch.md) as a plan of its own, and for its start. Step 1 done (2026-12-22): measured, [what was found](#where-the-time-goes-measured-2026-12-22), and the two tools that measure it. Step 2 done (2026-12-22, [what was found](#step-2-barriers-what-was-found-2026-12-22)): barriers of the compute and transfer stages; shakespeare's training step 1.914 ms to 1.610 (`"cuda"`: 1.514), ResNet-50's 6% faster in bfloat16, the graph networks' 7% and 14%, the GPU's time of a prediction 21% to 37% shorter for one sample and 7% to 32% for a batch. Step 4 done (2026-12-22, [what was found](#step-4-recorded-work-replayed-what-was-found-2026-12-22)): runs of dispatches seen before executed from command buffers recorded once; a prediction of shakespeare 0.294 ms to 0.210 (`"cuda"`: 0.156), a training step of california-housing 0.303 to 0.224 (`"cuda"`'s time), the graph networks' predictions 0.42 and 0.68 to 0.35 and 0.55, and no run of GPT-2 small's bfloat16 training step in NVIDIA's slow phases (none of 11, where 7 of 13 without replay fell into one). Step 5 done (2026-12-22, [what was found](#step-5-evaluation-what-was-found-2026-12-22)): measured, not built ([decision 5](#decisions-proposed)); an evaluation's step on `"vulkan"` is within a training step's time for all eight benchmarks and at `"cuda"`'s pace for six (1.2 times it for two), its time the host's, not its sums' reads. Step 6 done (2026-12-22, [what was found](#step-6-measured-what-was-found-2026-12-22)): the goal measured again, both backends in the same ten minutes; `"vulkan"` trains the eight benchmarks and the graph networks at `"cuda"`'s pace (0.90 to 1.04 times its time) and the large networks faster than before (ResNet-50 faster than on `"cuda"`, GPT-2 small's bfloat16 step in 1.02 times its time); it predicts one sample in 1.13 to 2.04 times `"cuda"`'s time (california-housing's in 0.93) and a batch in up to 1.26 times, which is what is left, named there. Step 3 done (2026-12-22, [what was found](#step-3-a-submits-end-from-the-gpus-word-what-was-found-2026-12-22)), the owner having agreed to [decision 2](#decisions-proposed): a read's wait ends once the GPU has written its submit's number into host memory, not once Vulkan's semaphore says so; `submit()` resolves 15 to 36 µs sooner on every prediction, a prediction takes 0.83 to 0.98 times its time before for one sample and 0.71 to 0.96 for a batch (but shakespeare's, within its runs' spread), training and the large networks as before. What is left of a prediction, 1 to 59 µs a call beside `"cuda"`, is the host's side of a submit, named there; other vendors' drivers and NVIDIA's on a native Linux wait for machines ([open questions 2 and 3](#open-questions)).
**Date:** 2026-12-22
**Related:** [faster than PyTorch](2026-12-16-faster-than-pytorch.md) (its step 8 and its design, [time between kernels (F)](2026-12-16-faster-than-pytorch.md#time-between-kernels-f), which this plan takes over), [the Vulkan backend](../2026-12-15-vulkan-backend.md), [the CUDA backend](../2026-12-15-cuda-backend.md) (its launches replayed as CUDA graphs, `src/backend/cuda/device/launches.js`), [the zoo's gaps and float32](2026-12-21-zoo-gaps-and-float32.md) (its step 9: the graph networks' steps on `"vulkan"`), [docs/architecture/vulkan.md](../../architecture/vulkan.md)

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

So `"vulkan"` trains six of the eight as fast as `"cuda"` or faster, and predicts every one more slowly, by 12% to 2.9 times: most where a call is a few small dispatches. After steps 2, 4 and 5: [step 6](#step-6-measured-what-was-found-2026-12-22); after step 3: [its closing measurement](#step-3-a-submits-end-from-the-gpus-word-what-was-found-2026-12-22).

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

As `"cuda"`'s `launches.js` keeps runs of launches it has seen before as CUDA graphs: a run of dispatches between copies (the same pipelines, push constants and grids, by a hash checked by comparison) seen a second time is recorded into a secondary command buffer (`VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT`: a plan may be in flight twice) with its barriers, and executed by `vkCmdExecuteCommands` from then on; the copies (their staging memory changes each time) stay in the primary command buffer. At a run's edges the hazards are those of its dispatches before its first barrier (a barrier before the run where they touch what is pending) and after its last (pending after it). A plan's dispatches take the same push constants while its buffers stay the same, as they do for `"cuda"`'s graphs; a run whose buffers moved is a new run, recorded the first time again. The secondary command buffers are kept per device, the most recent few dozen (as `REMEMBERED` keeps CUDA graphs), and freed with it. A secondary command buffer holds pipelines, which live as long as the device, and buffers only as addresses in push constants: nothing it holds goes before it does.

### Evaluation's sums on the device

From the design of F: an evaluation keeps its sums on the device and reads them once, a prediction gives its outputs on the device where the caller asks for them there (`predict()` already can, with inputs on the device). A pass already reads a step's losses while the next one runs (`src/model/pass.js`), so this is measured before it is built: an evaluation's step beside a training step's, on `"vulkan"` and `"cuda"`. Measured in [step 5](#step-5-evaluation-what-was-found-2026-12-22) and not built ([decision 5](#decisions-proposed)): an evaluation's step waits for the host, not for its sums.

## Steps

Each step is measured before and after with `vulkan-spans.mjs` (and `vulkan-latency.mjs` where it is about a submit's end), checked on lavapipe in WSL before it runs on the RTX 3090, and ends with its tests, the documents it touches, and a rebuilt `dist/`.

1. **Measure.** `tests/bench/kernels/vulkan-spans.mjs` and `tests/bench/kernels/vulkan-latency.mjs`, in the catalog; [where the time goes](#where-the-time-goes-measured-2026-12-22). **Done when** each part of the time has its number.
   - **Done (2026-12-22).** The numbers above. The two tools wrap the process's Vulkan (the driver's functions, which the devices read at each call), as the lost-device cases do (`tests/cases/vulkan/lost.js`); `vulkan-spans.mjs` takes `--backends vulkan,cuda`, `"cuda"`'s side the clock and its calls into CUDA, without spans.
2. **Barriers for what the device records** ([design](#barriers-for-what-the-device-records)): `hazards.js`'s barrier; a unit test of the barriers a device records, with a driver of its own (no GPU). **Done when** the `vulkan` category passes on lavapipe and on the RTX 3090, and the eight benchmarks, the graph networks and the large networks are measured before and after.
   - **Done (2026-12-22)**, [what was found](#step-2-barriers-what-was-found-2026-12-22).
3. **A submit's end, from the GPU's own write** ([design](#a-submits-end-from-the-gpus-own-write)), if the owner agrees ([decision 2](#decisions-proposed)). **Done when** a prediction's `submit()` resolves within a few µs of the GPU's last write (`vulkan-spans.mjs`), and a case reads results the moment the word has its number, many times (shakespeare's predictions beside the semaphore's, on lavapipe and the RTX 3090), and finds them the same.
   - **Done (2026-12-22)**, [what was found](#step-3-a-submits-end-from-the-gpus-word-what-was-found-2026-12-22): the owner agreed to decision 2 on 2026-12-22.
4. **Recorded work replayed** ([design](#recorded-work-replayed)). **Done when** a prediction of shakespeare and a training step of california-housing record no more than their copies and a few commands the second time (`vulkan-spans.mjs`: the calls into Vulkan by function), the `vulkan` category passes with replay and without it (a run of each), and the benchmarks are measured.
   - **Done (2026-12-22)**, [what was found](#step-4-recorded-work-replayed-what-was-found-2026-12-22).
5. **Evaluation's sums on the device** ([design](#evaluations-sums-on-the-device)): measured first. **Done when** an evaluation's step is within a training step's time on `"vulkan"`, or it is measured and recorded here why not.
   - **Done (2026-12-22)**: measured, and not built, [what was found](#step-5-evaluation-what-was-found-2026-12-22).
6. **Measured.** The goal's table again, the same hour on both backends, with the large networks and the graph networks; `docs/architecture/vulkan.md`, the README's `"vulkan"` row, the website's speed comparison and `tests/bench/README.md` updated. **Done when** the goal's condition holds, or what is left is named with its measurement.
   - **Done (2026-12-22)**, [what was found](#step-6-measured-what-was-found-2026-12-22): the condition holds for training and for the large networks; the predictions are what is left, named there.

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

### Step 4: recorded work replayed, what was found (2026-12-22)

`replays.js` holds the dispatches the device queues until their run ends (a copy, a submit) and records a run into the command buffer being recorded the first time it is seen, into a secondary command buffer of its own the second time (`SIMULTANEOUS_USE`, the barriers between its dispatches in it), and from then on only executes that (`vkCmdExecuteCommands`). A run is found by a hash of its pipelines, grids and push constants, and compared with the one remembered, the ranges it touches too. The 32 runs used last are remembered, as `"cuda"`'s graphs are; one forgotten has its command buffer freed once the work that may execute it has run. A run of one dispatch is recorded as it is, and so is each dispatch a tool times (between timestamps). `tests/unit/backends/vulkan-replays.test.js` checks it on a driver of its own (`vulkan-recorder.js`, which `vulkan-commands.test.js` shares now): a run recorded, then into a secondary command buffer, then only executed; the barriers at its edges; a run that differs in its constants, grid or ranges recorded again; timed dispatches never replayed; the oldest of 33 runs forgotten, its command buffer freed after the work. A case of `tests/cases/vulkan/device.js` checks it on the GPU: a prediction made a third time records no dispatch, and each gives the first one's values. The `vulkan` category passed with replay on lavapipe in WSL (410, 37 skipped; Deno's and Bun's runs too) and on the RTX 3090 (437, 10 skipped); without it (`FEWEST` past any run, on lavapipe) every case passed but that one, which failed in Node, Deno and Bun as it should.

What a call or a step records once it has been seen (`vulkan-spans.mjs`, the calls into Vulkan by function, on lavapipe in WSL and on the RTX 3090 alike): a prediction of shakespeare, which recorded 30 dispatches and 31 barriers, records its two copies, four barriers (before the first copy, before the run, before the copy to the host, and the one to the host that ends a submit) and one execute: 10 calls into Vulkan beside the polls of the semaphore, from 124. A training step of california-housing records its seven copies, four barriers and one execute (15 calls, from about 110), one of shakespeare three submits of 18 copies, 8 barriers and 3 executes (38, from 731).

`vulkan-spans.mjs --backends vulkan,cuda` after step 2 and after step 4 (not alternated; the GPU's busy time of the same work stays within 1%): ms by the clock, the GPU's busy time in brackets, `"cuda"` of the second run (every row in `tests/bench/README.md`):

| | after step 2 | after step 4 | `"cuda"` |
| --- | ---: | ---: | ---: |
| shakespeare, a prediction of one | 0.294 (0.115) | 0.210 (0.115) | 0.156 |
| cifar10-cnn, a prediction of one | 0.146 (0.039) | 0.121 (0.039) | 0.071 |
| california-housing, a prediction of one | 0.107 (0.012) | 0.086 (0.013) | 0.043 |
| california-housing, a training step | 0.303 (0.046) | 0.224 (0.046) | 0.224 |
| cifar100, a training step | 1.042 (0.309) | 0.974 (0.311) | 0.966 |
| mnist, a training step | 0.695 (0.084) | 0.620 (0.085) | 0.717 |
| shakespeare, a training step | 1.610 (1.569) | 1.604 (1.568) | 1.517 |

The large networks and the graph networks, replay off (`FEWEST` past any run) and on, alternated, two rounds (ms a training step / a prediction): ResNet-50 in bfloat16 19.63 and 19.54 / 5.20 and 5.17 off, 19.53 and 19.54 / 5.07 and 5.07 on; in float32 40.75 and 41.51 / 11.86 and 11.88 off, 40.61 and 40.67 / 11.79 and 11.75 on; GPT-2 small's prediction in bfloat16 25.96 and 26.02 off, 26.00 and 26.07 on; the GCN 1.27 and 1.26 / 0.43 and 0.42 off, 1.27 and 1.25 / 0.35 and 0.34 on; the GAT 2.08 and 2.08 / 0.67 and 0.68 off, 2.07 and 2.08 / 0.55 and 0.55 on (`"cuda"`'s of 2026-12-21: 1.35 / 0.27 and 2.04 / 0.47). The large networks' runs fit in the 32 remembered: `large-clock.mjs` executed 9,728 secondary command buffers in 11,834 submits for ResNet-50, and 4,178 in 4,706 for GPT-2 small, which recorded 2,689 dispatches in all.

GPT-2 small's training step in bfloat16 (`large-clock.mjs gpt2 --backends vulkan`, the lesser of two fits of 40 steps), without replay (the commit before, or replay off) beside it, alternated, in either order: without it 7 of 13 runs fell into NVIDIA's slow phases ([the hardening plan's open question 7](2026-12-18-hardening-the-backends.md#open-questions)) and took 143 to 386 ms, the other 6 87.5 to 90.1; with it none of 11 did, 87.3 to 88.0 ms. What in the recording brings them on is not known ([open question 4](#open-questions)).

What is left: six of the eight training steps run at `"cuda"`'s pace or within 6% of it (shakespeare's); those of fashion-mnist and cifar10, which are the host's, take 1.15 and 1.26 times its time (`"cuda"`'s cifar10 took 0.797 to 0.923 ms in the three runs). The predictions take 1.3 to 2.4 times `"cuda"`'s for one sample and 1.1 to 1.8 for a batch. `submit()` resolves 56 to 165 µs after its call, for 12 to 115 µs of the GPU's work: `vkQueueSubmit` (10 to 13 µs), the semaphore's 20 µs, its polls. Step 3 is for that part.

### Step 5: evaluation, what was found (2026-12-22)

`tests/bench/kernels/vulkan-evaluation.mjs` (new; on lavapipe in WSL first): each benchmark trains for an epoch of 60 steps and evaluates the same batches, the two alternated twice, steps following each other as in a `fit()` or an `evaluate()` (a step's losses read while the next one runs, `src/model/pass.js`). On the RTX 3090, ms a step by the clock, the two runs, and the GPU's busy time of an evaluation's step on `"vulkan"` in brackets:

| | `"vulkan"`, a training step | `"vulkan"`, an evaluation's step | `"cuda"`, a training step | `"cuda"`, an evaluation's step |
| --- | ---: | ---: | ---: | ---: |
| mnist | 0.581, 0.558 | 0.534, 0.468 (0.057) | 0.573, 0.558 | 0.488, 0.496 |
| mnist-cnn | 0.811, 0.755 | 0.520, 0.488 (0.170) | 0.835, 0.843 | 0.588, 0.511 |
| fashion-mnist | 0.505, 0.698 | 0.490, 0.420 (0.056) | 0.517, 0.799 | 0.435, 0.509 |
| cifar10 | 0.961, 0.979 | 0.899, 0.887 (0.157) | 0.967, 0.947 | 0.890, 0.869 |
| cifar10-cnn | 1.232, 1.210 | 0.906, 0.942 (0.343) | 1.299, 1.317 | 0.843, 0.748 |
| cifar100 | 0.997, 0.990 | 0.906, 0.933 (0.173) | 0.902, 0.836 | 0.758, 0.878 |
| california-housing | 0.254, 0.253 | 0.221, 0.197 (0.023) | 0.236, 0.225 | 0.193, 0.186 |
| shakespeare | 1.531, 1.518 | 0.336, 0.345 (0.320) | 1.551, 1.545 | 0.317, 0.327 |

- **An evaluation's step is within a training step's time on `"vulkan"`** for all eight, in each run: step 5's condition.
- **It is at `"cuda"`'s pace for six of the eight** (0.96 to 1.06 times its time, the better run of each), and takes 1.2 times it for cifar10-cnn and cifar100, whose `"cuda"` runs differ by 13% and 16% between themselves.
- **Its sums read each step are not what it waits for.** An evaluation's step is one submit: the batch's two copies to the device, its dispatches (replayed), the copy of its sums to the host, four barriers. Its calls into Vulkan take 29 to 49 µs (the submit 15 to 27 of them; shakespeare's 85, most of them polls while its GPU works), about what `"cuda"`'s calls into CUDA take (32 to 59 µs; shakespeare's 67 to 70). The rest of a step is the host's, as on `"cuda"`: the GPU is busy 10% to 38% of the step but for shakespeare's (93% to 95%), and the read of a step's sums ends while the next step is made.

So the sums are not kept on the device: that would save each step at most its submit (several steps sent at once), on every backend, and would change what a pass does with each step's losses (the callbacks after a batch, a step that fails), for a few percent of a step that `"cuda"` spends too ([decision 5](#decisions-proposed)).

### Step 6: measured, what was found (2026-12-22)

The goal's measurement again at commit `0829a0df` (steps 2, 4 and 5 in), on the RTX 3090 otherwise idle, everything one after another within ten minutes: `compare.mjs --devices gpu --runs 5` (`tests/bench/baselines/2026-12-22-between-kernels-gpu.json`), `inference.mjs --devices gpu` (`-between-kernels-inference-gpu.json`), `zoo.mjs gcn gat --backends cuda,vulkan --precisions float32` (`-between-kernels-zoo-graphs.json`), and `large-clock.mjs --backends cuda,vulkan` for ResNet-50 in float32 and bfloat16 and GPT-2 small in bfloat16, each with PyTorch's `large_reference.py` after it as in the goal's run. Milliseconds on `"vulkan"` / on `"cuda"`, and the first as a multiple of the second, as in [where it stands](#where-it-stands):

| Benchmark | A training step | A prediction of one sample | A prediction of a batch |
| --- | ---: | ---: | ---: |
| mnist | 0.506 / 0.488 (1.04) | 0.098 / 0.053 (1.84) | 0.133 / 0.124 (1.07) |
| fashion-mnist | 0.470 / 0.488 (0.96) | 0.086 / 0.048 (1.79) | 0.123 / 0.098 (1.26) |
| cifar10 | 0.920 / 0.926 (0.99) | 0.092 / 0.063 (1.47) | 0.261 / 0.228 (1.14) |
| cifar10-cnn | 1.203 / 1.296 (0.93) | 0.132 / 0.065 (2.04) | 0.470 / 0.433 (1.08) |
| cifar100 | 1.009 / 0.987 (1.02) | 0.115 / 0.068 (1.69) | 0.302 / 0.277 (1.09) |
| california-housing | 0.215 / 0.210 (1.02) | 0.086 / 0.093 (0.93) | 0.079 / 0.088 (0.90) |
| shakespeare | 1.513 / 1.526 (0.99) | 0.236 / 0.209 (1.13) | 0.890 / 0.967 (0.92) |
| mnist-cnn | 0.743 / 0.829 (0.90) | 0.126 / 0.093 (1.35) | 0.259 / 0.223 (1.16) |
| GCN (the zoo) | 1.367 / 1.364 (1.00) | 0.343 / 0.288 (1.19) | |
| GAT (the zoo) | 2.073 / 2.108 (0.98) | 0.553 / 0.465 (1.19) | |

The large networks by the clock (ms a training step / a prediction of the batch): `"vulkan"` in the goal's run of the morning, before this plan, and now, beside `"cuda"` and PyTorch now:

| | `"vulkan"`, before | `"vulkan"` | `"cuda"` | PyTorch |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50, float32 | 42.16 / 12.30 | 40.57 / 11.70 | 42.66 / 12.17 | 43.8 / 14.5 |
| ResNet-50, bfloat16 | 20.73 / 6.03 | 19.49 / 5.04 | 20.94 / 5.36 | 22.4 / 6.5 |
| GPT-2 small, bfloat16 | 89.45 / 26.98 | 87.45 / 25.95 | 85.55 / 24.81 | 84.5 / 24.2 |

- **Training: the condition holds.** `"vulkan"` trains the eight benchmarks in 0.90 to 1.04 times `"cuda"`'s time, shakespeare's at its pace (1.17 times before the plan), and the graph networks in 1.00 and 0.98 times it (1.11 and 1.19 before). The three a little slower (mnist 1.04, cifar100 and california-housing 1.02) are within what `"cuda"`'s own steps vary between runs, with no change to it: its mnist took 0.553 ms in the morning's run and 0.488 now, its california-housing 0.341 and 0.210.
- **The large networks: the condition holds.** Each is faster on `"vulkan"` than before: ResNet-50 by 4% in float32 and 6% in bfloat16 (its prediction by 5% and 16%), faster than on `"cuda"` in both; GPT-2 small in bfloat16 by 2% (its prediction by 4%), in 1.02 times `"cuda"`'s step (1.05 times its prediction) and 1.03 times PyTorch's.
- **Predictions: what is left.** `"vulkan"` predicts one sample in 1.13 to 2.04 times `"cuda"`'s time (california-housing's in 0.93), a batch in 1.07 to 1.26 times (california-housing's and shakespeare's in 0.90 and 0.92), the graph networks in 1.19 times; before the plan, 1.20 to 2.86, 1.12 to 2.30, and 1.69 and 1.71. A prediction is a submit or two, and what is left is a submit's cost: `submit()` resolves 56 to 165 µs after its call, for 12 to 115 µs of the GPU's work ([step 4](#step-4-recorded-work-replayed-what-was-found-2026-12-22)); beside that work, `vkQueueSubmit` takes 10 to 13 µs, the driver tells the end 20 µs after it, and the semaphore is polled on the event loop's turns. Step 3 would take the 20 µs off each call (a fifth of mnist's 0.098 ms), if the owner agrees ([decision 2](#decisions-proposed)).

The speed of each backend in the README's and the website's tables, as times `"js"` on one thread, stays: this run gives `"vulkan"` 121, `"cuda"` 119 and `"webgpu"` 96, the goal's run of the morning 110, 108 and 92, and the release's and 2026-12-20's 104 to 110 (`"vulkan"` and `"cuda"`) and 87 to 89 (`"webgpu"`); `"cuda"`'s and `"webgpu"`'s code did not change, so runs differ by about 10% between themselves, and `"vulkan"` keeps within 2% of `"cuda"` in each run since 2026-12-20 (5% below it in the release's).

### Step 3: a submit's end from the GPU's word, what was found (2026-12-22)

The owner agreed to [decision 2](#decisions-proposed) on 2026-12-22, asking for step 3. `waits.js` (new) builds the [design](#a-submits-end-from-the-gpus-own-write) for the submits that have reads, whose values the host takes; a submit without reads writes no word, since only the release of its command buffer and memory waits for it, and that is the semaphore's:

- A submit with reads records, before the barrier to the host that ends every submit, a barrier (`ALL_COMMANDS` to `TRANSFER | HOST`, `MEMORY_WRITE` to `TRANSFER_WRITE | HOST_READ`) and a fill (`vkCmdFillBuffer`) of the low 32 bits of its number into a word of host-visible, coherent memory (cached where the GPU has such, not device-local).
- A wait for it resolves on the first poll on which `Atomics.load` finds its number in the word, compared in 32 bits (`((word - number) | 0) >= 0`; a few submits are in flight at most). Polls run on the event loop's turns (`../gpu/polls.js`, as before) and read the semaphore every 16th time, or each time while a wait has no word: the semaphore still lets go of command buffers and memory, and tells a lost device, which rejects every wait.
- A read's staging range is given back once its values are taken, after the word; a staging block that it leaves empty is destroyed only once the semaphore says its submit has ended (`afterWork`), since Vulkan lets a buffer go only once the work that uses it has completed, which the semaphore says.
- `device.endsByWord = false` (the test's, below) and a tool's timing (whose timestamps are read once the semaphore says) make every wait the semaphore's.

Tests: `tests/unit/backends/vulkan-waits.test.js`, through the recording driver of step 2 (no GPU): a submit with reads records the barrier before the word, the fill with its number and the barrier to the host; a wait ends by the word before the semaphore, and by the semaphore without the word; each of eight waits ends, however the word moves while they are checked (the GPU's writes put between the host's reads of it, `Atomics.load` wrapped); with `endsByWord` false or a tool's timing, by the semaphore alone; the word is compared across 2^32; a semaphore that fails rejects the waits, and a device destroyed rejects them and frees the word; a poll still asked for when the device ends reads nothing of it, and a wait after the end rejects. On the GPU, `tests/cases/vulkan/ends.js` (`tests/vulkan/vulkan-ends.test.js`, and a group of Deno's and Bun's runs): a buffer written on the GPU and read back 200 times at 1 MiB and 8 times at 20 MiB (a staging block of its own), every value checked; 32 buffers of 4 KiB read at once, 50 times, by a submit each, sent behind a kernel that keeps the GPU busy for a million steps of a generator (2.2 ms on the RTX 3090, 23 ms on lavapipe), so that every read is waited for before the first ends, and their words then come a few µs apart while the others' waits are checked; and shakespeare's Transformer predicting one sample 64 times and a batch of 16 16 times, other tokens each time, each prediction read once the word has its number and again once the semaphore has, the same bit for bit. They pass on lavapipe in WSL and on the RTX 3090. With the barrier before the word taken out they pass on the RTX 3090 too, whose driver finishes the copies before the fill: the barrier stays, since only it orders them in Vulkan's rules ([risk 3](#risks)). `tests/cases/vulkan/lost.js` loses its device at a wait now by taking its submits and never running them (`vkQueueSubmit` answers `VK_SUCCESS`), as a GPU that has stopped, so that no word comes and the semaphore's `VK_ERROR_DEVICE_LOST` tells the loss; before, the submits ran, and a word could have ended a read before the semaphore's failure was read (on lavapipe the semaphore's read came first).

The gate's first run of the `vulkan` category on the RTX 3090 with the word hung in the conformance sweep, which checks 8 builds at once: `gather`'s case timed out after 10 minutes, a read never resolved, and `reduceWidened`'s on the device without its optional features was still waiting minutes later, when the run was stopped (91 ms in step 4's run); each passed on the other device. `#end()` judged each wait three times, the word read anew each time (any ended, those ended, those left), and a wait judged not ended and then ended, the GPU having written its number between the two, was in neither list. Each wait is judged once now, against the word read once a poll. Before the fix, the unit test of eight waits lost two in its first round, and the case of 32 reads at once lost a read in 10 of 11 runs on the RTX 3090 (in its 2nd to 38th round) and in 3 of 3 on lavapipe (in its 2nd), a read unresolved after 10 s; since, both pass. A wait was lost only where the GPU wrote a word within the few µs in which a poll judged the waits, that is, where words came a few µs apart: reads that the GPU kept up with as they were sent (8 at once, or 64 of 16 KiB, written and read by a submit each) ended before there were waits to judge, and passed before the fix too, and so mostly did reads whose words came tens of µs apart (32 behind a kernel of 65 µs each: a read lost in 2 of 5 runs of 50 rounds). 32 reads of 1 MiB, written by one submit, lost one in every run too, in 13 times the time (3.9 s a run on the RTX 3090, against 0.3 s).

The fix brought a fault of its own, which the next run found: the conformance sweep's process ended after 11 s without a message. A poll read the word on every turn, and one asked for before the last waits ended outside it (by the semaphore, read as staging memory was let go) still ran after the device was destroyed, and read the word's memory, unmapped and freed. A poll that finds no wait left reads nothing now, and a wait asked for after the device's end rejects; the recording driver takes mapped memory away when it is freed, so that a read after it throws, and a unit test ends the device while a poll is asked for. The poll before step 3 read the semaphore in the same way after its destruction, a call Vulkan does not allow, on which neither lavapipe nor NVIDIA's driver faulted; it reads nothing either now.

Measured on the RTX 3090, before and after alternated, two rounds each, the lesser shown (every row in `tests/bench/README.md`):

- **`submit()` resolves 15 to 36 µs sooner on every prediction** (`vulkan-spans.mjs --backends vulkan,cuda`): 41 to 68 µs after its call for one sample of the small networks (57 to 91 before), 150 for shakespeare's (168). For one sample that is 15 to 25 µs beyond the time of `vkQueueSubmit` and of the GPU's work together (34 to 49 before), of which about 10 are the host's work in `submit()` before `vkQueueSubmit` and 3 to 4 the word's way from the GPU ([where the time goes](#where-the-time-goes-measured-2026-12-22), 3): a wait now ends a poll or two after the GPU's last write, the step's condition. The GPU's busy time grows by 0 to 4 µs (the barrier and the fill); a prediction's calls into Vulkan fall from 19 to 280 to 14 to 43, the semaphore read every 16th poll; `vkQueueSubmit` takes 10 to 14 µs, as before.
- **Predictions** (`inference.mjs --devices gpu --frameworks gradweaver`): one sample in 0.83 to 0.98 times the time before, a batch in 0.71 to 0.96 times (shakespeare's in 1.10, whose two runs before differed by 12%).
- **Training as before** (`compare.mjs --devices gpu --frameworks gradweaver --runs 5`): the steps the GPU's time decides (mnist-cnn, cifar10-cnn, shakespeare) within 0.5%, the others within what both backends' runs vary (`"cuda"`'s california-housing 0.193 to 0.332 ms in the four runs); a training step's losses are read while the next step is made, so their wait was not on its way. `vulkan-spans.mjs`, which wraps every call into Vulkan and adds to each, moved the training steps by up to 7% either way (shakespeare's 1.61 to 1.51 ms, cifar10-cnn's 1.20 to 1.26), where `compare.mjs`, which wraps nothing, finds them the same: its training steps are not compared here.
- **A submit right after a word.** A scratch test of `vulkan-latency.mjs`'s kind (1,000 submits of a command buffer that only fills the word): a submit made at once after the word of the one before, before the driver has told that one's end, takes 35 µs in `vkQueueSubmit` (the median; 10.2 to 36.7 from the 10th to the 90th percentile) where one made after the semaphore takes 10, and its own word comes 0.2 µs after `vkQueueSubmit` returns (4.2 otherwise): NVIDIA's Windows driver finishes the earlier submit's end in the next one. A prediction's next submit comes after tens of µs of the host's own work, by when the driver has told the end (its `vkQueueSubmit` takes 10 to 14 µs above); reads one after another with nothing between them would gain less. On lavapipe a submit after the word takes no longer.

The closing measurement, on the working tree of step 3 and the RTX 3090 otherwise idle, one after another within five minutes: `inference.mjs --devices gpu` (`tests/bench/baselines/2026-12-22-ends-by-word-inference-gpu.json`), `zoo.mjs gcn gat --backends cuda,vulkan --precisions float32` (`-ends-by-word-zoo-graphs.json`), and `large-clock.mjs --backends cuda,vulkan` for ResNet-50 in float32 and bfloat16 and GPT-2 small in bfloat16. Milliseconds a prediction on `"vulkan"` / on `"cuda"`, the first as a multiple of the second, and `"vulkan"`'s of [step 6](#step-6-measured-what-was-found-2026-12-22):

| Benchmark | One sample | Step 6 | A batch | Step 6 |
| --- | ---: | ---: | ---: | ---: |
| mnist | 0.092 / 0.038 (2.43) | 0.098 | 0.129 / 0.098 (1.32) | 0.133 |
| fashion-mnist | 0.060 / 0.041 (1.47) | 0.086 | 0.111 / 0.096 (1.15) | 0.123 |
| cifar10 | 0.080 / 0.056 (1.43) | 0.092 | 0.246 / 0.228 (1.08) | 0.261 |
| cifar10-cnn | 0.105 / 0.095 (1.10) | 0.132 | 0.448 / 0.423 (1.06) | 0.470 |
| cifar100 | 0.097 / 0.096 (1.01) | 0.115 | 0.285 / 0.276 (1.03) | 0.302 |
| california-housing | 0.083 / 0.076 (1.10) | 0.086 | 0.066 / 0.053 (1.24) | 0.079 |
| shakespeare | 0.203 / 0.180 (1.13) | 0.236 | 0.956 / 0.897 (1.06) | 0.890 |
| mnist-cnn | 0.101 / 0.066 (1.54) | 0.126 | 0.226 / 0.220 (1.03) | 0.259 |

The graph networks (ms a training step / a prediction): the GCN 1.38 / 0.31 on `"vulkan"` (step 6: 1.37 / 0.34), 1.34 / 0.29 on `"cuda"`; the GAT 2.08 / 0.52 (2.07 / 0.55), 2.11 / 0.47. The large networks: ResNet-50 in float32 40.54 / 11.67 on `"vulkan"` (40.57 / 11.70), 42.77 / 12.09 on `"cuda"`; in bfloat16 19.51 / 5.04 (19.49 / 5.04), 20.94 / 5.37; GPT-2 small in bfloat16 86.99 / 25.76 (87.45 / 25.95), 85.07 / 25.02.

- **Every prediction of one sample is faster than in step 6's run**, the graph networks' by 0.03 ms (1.07 and 1.12 times `"cuda"`'s time, from 1.19). The batches are too but shakespeare's (0.956 ms from 0.890, where `"cuda"`'s went from 0.967 to 0.897: both vary by about 7% between runs).
- **Training and the large networks as in step 6**: the large networks within 1% of it, ResNet-50 faster than on `"cuda"` in both precisions and GPT-2 small's step in 1.02 times its time.
- **What is left.** `"vulkan"` predicts one sample in 1.01 to 1.54 times `"cuda"`'s time in this run (mnist's in 2.43, where `"cuda"` took 0.038 ms, the least it has taken: 0.050 to 0.105 in the four runs of the A/B above) and a batch in 1.03 to 1.32 times, 1 to 59 µs more a call. That is no longer a wait on the driver: a wait ends a poll or two after the GPU's word. It is the host's side of a submit, `vkQueueSubmit`'s 10 to 14 µs among it, which other drivers may make cheaper ([open questions 2 and 3](#open-questions)).

## Decisions (proposed)

1. **Barriers of the compute and transfer stages**, not of all commands: within Vulkan's rules for what the device records, and 1.9 µs of the GPU's time saved a barrier on the RTX 3090.
2. **A submit's end read from the GPU's own write**, for the results' reads and the waits; the semaphore for command buffers and memory. Outside Vulkan's guarantee (above), worth about 20 µs a wait on NVIDIA's Windows driver, which is a sixth of a prediction of one sample; with `Atomics.load` on the host's side and a barrier that makes the results available before the word is written on the GPU's. *Agreed by the owner (2026-12-22)*; built in [step 3](#step-3-a-submits-end-from-the-gpus-word-what-was-found-2026-12-22), where a submit without reads writes no word.
3. **Secondary command buffers for replay**, executed from a primary that holds the copies, not whole primaries replayed (which would need the copies' staging memory fixed per plan).
4. **Two new benchmarks**, not a mode of `webgpu-profile.mjs`: its timing writes a timestamp before and after every dispatch, each once all the work before it has run, which changes the time between kernels that is measured here; `vulkan-spans.mjs` stamps a command buffer's start and end only. (`timestamps.js` and `docs/architecture/vulkan.md` said that timing put a barrier before every dispatch; it never did, since barriers follow hazards (2026-12-15), and both say so now.)
5. **An evaluation's sums read each step, as now**, not kept on the device: measured in [step 5](#step-5-evaluation-what-was-found-2026-12-22), an evaluation's step on `"vulkan"` is within a training step's time and at `"cuda"`'s pace or near it, its time the host's; keeping the sums would save at most a submit a step, on every backend, and change what a pass does with each step's losses.

## Open questions

1. *Answered (2026-12-22):* decision 2 was the owner's, who agreed to it: the results are read once the GPU has written them, outside what Vulkan promises ([step 3](#step-3-a-submits-end-from-the-gpus-word-what-was-found-2026-12-22)).
2. The other vendors' drivers (AMD's RADV and AMDVLK, Intel's ANV): what a barrier costs there and how late their semaphores are told, unmeasured until such a GPU is at hand (as step 10 of faster than PyTorch).
3. NVIDIA's driver on a native Linux: the semaphore's lateness may be Windows' (its kernel's scheduling of the GPU); WSL has only lavapipe for Vulkan.
4. Why GPT-2 small's runs fall into NVIDIA's slow phases without replay and not with it ([step 4](#step-4-recorded-work-replayed-what-was-found-2026-12-22)), and whether its training in float32, which lost the device on the RTX 3090 ([the zoo's gaps](2026-12-21-zoo-gaps-and-float32.md), step 10), keeps it now: not tried there, where a lost device resets the display.

## Risks

1. **The RTX 3090 shares the display:** a device lost there resets it. On 2026-12-22 a scratch version of `vulkan-spans.mjs` lost it once: its query pool, made on the first device, was used in the next device's command buffers after the first was removed (Vulkan requires a pool and the command buffer it is written in to share their device). The tool keeps one pool per device and destroys it with the device; every step runs on lavapipe in WSL first, then once on the GPU.
2. **Barriers too narrow:** a race gives wrong values without an error. The device records nothing beyond dispatches and copies today; a command of another kind must get its own stages, which the unit test of step 2 names. The conformance sweep and the training cases on the RTX 3090 compare every op with the CPU.
3. **A result read before it has arrived** (decision 2): the cases of step 3 (`tests/cases/vulkan/ends.js`) read results both ways and compare them, and the barrier before the word orders the fill after the copies. NVIDIA's driver orders them without it (the cases pass with it taken out, on the RTX 3090), so there the cases cannot tell a barrier missing; other drivers may run the fill beside the copies, which is what the barrier is for.
4. **Replay keeps stale work:** a run is replayed only where its commands are the same, compared, not only hashed; a device destroys its secondary command buffers with it.
