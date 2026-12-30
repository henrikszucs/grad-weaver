# Plan: Distributed training, as replicas and as sections

**Status:** in progress. The owner confirmed the design and its [decisions](#decisions) on 2026-12-10. Done: steps 1, 3, 4, 6, 7, 9, 10, 11, 14 and 17 (2026-12-10 to 2026-12-14); implemented, their conditions not yet measured where they need real machines or the benchmarks: 5, 8 (1.56 times one machine on the test link at an epoch of `mnist`'s length), 12, 15 and 16; partly done: 2 (the test link and `tests/bench/distributed/distributed.mjs`, by which the cost formula is within 13% of the times measured on five test networks; two real computers are open); 13 investigated, not possible in Dawn's Node binding, but `"vulkan"` and `"cuda"` choose a GPU by its index (untested on equal cards); 18 waits on measuring 15 on real machines. What each leaves open is named in [Steps](#steps). Measured beside PyTorch on two processes of one computer on 2026-12-16 ([below](#beside-pytorch-on-two-processes)), which found and fixed two bugs of step 15 (the parts' gradients went through the host, the optimizer's state to the first section). Step 19 done (2026-12-22): replicas with batch normalization differed from run to run because the shares by speed, measuring, divided each batch by the timing; such a model's batches are now in the groups of equal shares, a resource computing whole ones, so that it trains as with equal shares in every run, on the CPU and on `"webgpu"`, `"vulkan"` and `"cuda"`. Next: two real computers, which steps 2, 15 and 18 need.
**Date:** 2026-12-10
**Related:** [core architecture](2026-11-27-core-architecture.md#multiple-resources) (milestone 8, whose "Next" this plan takes up), [GPU backends, Phase 4](2026-11-27-desktop-gpu-acceleration.md#phase-4-remote-resource-with-distributed-training) (channels), [the dataset cache](done/2026-12-03-cache-memory.md)

## Goal

Two ways to use several machines, chosen with one option, and a cache that keeps training data on the machines that compute with it:

1. **Replicas:** every machine holds the whole model. The library is a load balancer: it gives each machine as much of the training data as it can finish in time, and each prediction to a machine that is free. A machine that would only slow the others down gets nothing.
2. **Sections:** each machine holds a part of the model, so a model may be larger than any one machine's memory. The library decides where to cut, from what each machine can compute and hold and from how fast the connections are.

```js
const model = await gw.model.create({
    "inputs": [input], "outputs": [output], "losses": [loss], "optimizer": optimizer,
    "resources": ["laptop", "desktop", "server"],
    "distribution": "replicas"      // or "sections", or "auto"
});
```

**Names.** In the literature, replicas are *data parallelism* and sections are *model parallelism* (run as a *pipeline*). This plan says replicas and sections, because "model parallelism" is easily taken for either.

### What it is for

The owner's three use cases (2026-12-10), which the steps are ordered by:

| | Use case | Mode | What decides it |
|---|---|---|---|
| A | **A small model, trained faster.** The dataset is split among the machines, a slower one works on less of it, and the master gets the updated weights | Replicas | The network. Exchanging gradients at every step costs more than it gains on fast GPUs ([below](#what-a-step-sends-today)), so the machines must train for a while on their own ([rounds](#rounds-training-without-an-exchange-at-every-step)) |
| B | **A large language model over several small cards**, such as a 31B model on five 8 GB cards: to run it, and to train what no single card can hold | Sections | Memory per weight ([what fits](#large-language-models-what-fits)) |
| C | **Evaluation and prediction as a load balancer:** whichever hardware is free gets the next job | Replicas | Nothing new: the jobs do not depend on each other |

## Where things stand

Data parallelism exists (`src/model/parallel.js`), on local and `"remote"` resources: equal shares of every batch, gradients averaged on the host, the update on the primary (the first resource), the new weights sent to the others.

### What a step sends today

Measured on 2026-12-10 over a loopback channel: batch 128, Adam, the benchmarks' layers on made-up samples. KB per training step, both directions added. The last two columns are calculated for a 1 Gbit/s network at 117 MB/s, without latency.

| Model | Remote alone | Local and remote | Time on the network, alone | Time on the network, both |
|---|---:|---:|---:|---:|
| `mnist` | 397 | 995 | 3 ms | 9 ms |
| `mnist-cnn` | 397 | 1,921 | 3 ms | 17 ms |
| `cifar10` | 1,541 | 14,110 | 13 ms | 123 ms |
| `cifar10-cnn` | 1,541 | 1,730 | 13 ms | 15 ms |

On the RTX 3090, a whole step of these models takes 0.6 to 1.7 ms ([baselines](../../tests/bench/README.md#on-the-gpu-2026-11-30)). Sharing them between two such GPUs over this network would add 9 to 123 ms to each step, about 10 to 100 times the step itself. On CPUs, where `mnist-cnn` takes 240 ms, it pays. So **the balancer must be able to answer "use one machine"**, and a remote machine on its own sends only samples, which a cache there removes.

### What was wrong or missing

Points 1 to 3 are fixed (step 1).

1. **A local CPU and another machine do not compute at the same time.** `Parallel.step()` starts the remote shares first, but their messages are encoded and sent in later microtasks, and the local `"js"` or `"wasm"` step blocks the thread before those run. `mnist-cnn` on `"wasm"`, one thread each, the peer in a worker thread:

    | Resources | ms per step |
    |---|---:|
    | local alone | 243 |
    | remote alone | 239 |
    | local and remote, before | 242 |
    | local and remote, since step 1 | 128 |

    The same held for a local GPU with a local CPU, since a GPU's step waits for its turn in a microtask. On Mesa's software GPU (llvmpipe), where the GPU alone takes 196 to 208 ms: 269 ms together before, 170 since.

2. **Batches are not loaded ahead on several resources.** `Parallel.batchesOn` is null, which also turns off `batches.ahead()`.
3. **One message per variable.** Weights are broadcast one variable after the other. With a remote primary each is read with a round trip of its own: `cifar10-cnn` takes 12 answers per step.
4. **Shares are equal**, so the slowest machine sets the pace. `mnist-cnn` on an RTX 3090 (in WSL, through OpenGL) takes 10 ms per step, on one CPU thread 273 ms, and on both together 161 ms: adding the CPU makes the GPU 16 times slower.
5. **`predict()` uses the primary only**, and calls wait for each other.
6. **Samples never stay on another machine**: every epoch sends every batch again.
7. **No limits**: an offering instance allocates whatever it is asked for, and the library does not know how much memory a resource has.
8. **A lost machine stops `fit()`**, also where the others could go on.

## The API

`resources` stays as it is. Without `distribution`, a model on several resources works as it does today: equal shares, repeatable from its seed. Everything new is opt-in.

### Choosing the mode

```ts
// model.ModelOptions and model.LoadOptions
distribution?: "replicas" | "sections" | "auto" | DistributionOptions;

interface DistributionOptions {
    mode: "replicas" | "sections" | "auto";
    /** Replicas: "speed" (the default) measures; numbers fix the proportions, one per resource. */
    shares?: "speed" | "equal" | number[];
    /** Replicas: go on without a lost resource ("continue", the default), or reject ("error"). */
    onLost?: "continue" | "error";
    /** Replicas: the dtype gradients travel in. Default: their own. */
    gradientDType?: DTypeLike;
    /** Replicas: steps each machine trains alone before the weights are averaged; "auto" measures. Default: 1. */
    syncEvery?: number | "auto";
    /** Sections: the resource of some layers, by layer name; the library places the others. */
    layers?: Record<string, string>;
    /** Sections: the parts a batch is cut into, to keep all sections busy. Default: "auto". */
    microbatches?: number | "auto";
}
```

`"auto"` estimates one machine, replicas and sections, and takes the fastest that fits in memory. An option of the other mode is a `TypeError`, as unknown options are. The distribution is not saved in a model file: a checkpoint resumes on any resources, in any mode.

### Memory and cache: the settings that exist, extended

| Setting | Today | Added |
|---|---|---|
| `addResource({ memory })` | does not exist | A `MemorySize`: the most the library may allocate on this resource, counted as `gw.memory().bytes[id]` counts it. Beyond it: `OutOfMemoryError`. WebGPU and WebGL do not say how much memory a GPU has, so sections need it from the user. Default: no limit |
| `Dataset` `cacheMemory` | `size`, or `{ host, gpu }` | `{ host, gpu, remote }`. `remote`: host memory on **each other machine**. `gpu` stays "per GPU resource", another machine's included. A single size covers each place, as today |
| `offerResources(channel, { resources })` | no limits | `memory` (per resource) and `cacheMemory` (`{ host, gpu }`): the most the other side may use. The smaller of the two sides' limits counts. `loaders`: see [Data](#data-sharing-and-cache) |
| `gw.memory()` | this instance | `bytes[<remote id>]`: what this instance's models and datasets hold there, as of the last answer |
| `ResourceInfo` | features, dtypes, threads | `memory`, and for a remote resource `link: { bytesPerSecond, latency }` once measured |
| remote `options` | `{ channel, resource }` | `timeout` in seconds: a request that takes longer loses the resource. Default: none |

There is no heartbeat: an instance that computes on `"js"` or `"wasm"` blocks its thread and could not answer one, so a busy machine would look dead.

### Seeing what was decided

`model.distribution()` returns, as data:

- the mode, and why: the estimated step time of each alternative;
- per resource: its share or its layers, its measured compute and transfer time, and its planned memory.

A resource that gets no work has a diagnostic, `resource-idle` (an info), which says what it would have cost. `plan(resource)` and `diagnostics(resource)` work as before.

## Replicas: the load balancer

### Training

For resource *r* and a share of *n* samples, a step takes about

```
t_r(n) = fixed_r + n * perSample_r
fixed_r     = latency + (gradient bytes + weight bytes) / bandwidth + the step's fixed compute time
perSample_r = compute time per sample + (bytes of a sample not cached there) / bandwidth
```

The best shares let every resource finish at the same time *T*: the smallest *T* for which the sum of `(T - fixed_r) / perSample_r`, over the resources with `fixed_r < T`, reaches the batch size. A resource whose fixed cost alone exceeds *T* gets nothing, and then needs no weights either. All traffic passes through the machine that trains, so transfers to several machines add up on its connection.

- **Measuring:** each answer carries the seconds the other machine computed; the rest of the round trip is transfer. The first run of each batch size prepares plans and is not counted. Training starts with equal shares, and the first decision comes after about 8 steps.
- **Changing shares rarely:** an executable keeps the plans of 4 batch sizes (`PLAN_LIMIT`), and a new size costs a preparation. So shares are rounded to 1/16 of the batch, and change only for an estimated gain of 10%, at most every 32 steps.
- **One machine:** every candidate for the primary is compared too, each alone and with others. If another machine alone is fastest, the primary moves there, with the weights and the optimizer's state. It runs the gradient step and the update step with the gradients kept on its device, so only samples travel. The training machine takes a copy of the weights and state after every epoch.
- **Losing a machine:** the batch is still here and the primary holds the weights, so the lost share is computed by the others and `fit()` goes on. If the primary was moved and is lost, training goes back to the last copy. A primary that was lost without a copy stays final, as today.

**Repeatability.** Shares that follow measured times differ from run to run, and so does the order of additions; BatchNormalization and Dropout work per share. `model.distribution()` gives the shares used, and passing them as `shares: [...]` makes a run repeatable. This is why `"speed"` is not the default of a model without `distribution`. Since step 19 (2026-12-22), a model with a BatchNormalization, which normalizes each share by its own statistics, is divided in groups, those of equal shares, each resource computing whole ones: it trains as with equal shares in every run, and its primary does not move. A Dropout without one still follows the division.

### Prediction and evaluation

- **`predict()`**: waiting predictions are in one queue, and **a machine that is free takes the next one**; if several are free, the fastest. A free machine is passed over only where a busy one is expected to finish the job sooner (a slow CPU beside a GPU that is done in a millisecond). For this, the call queue lets predictions run side by side, while `fit()`, `loadWeights()` and `dispose()` still run alone. The other replicas already hold every weight a prediction reads, so this adds compiled steps but no weights. A prediction whose machine is lost runs again on another. Inputs on a GPU here stay there, since outputs are promised to be where the inputs are.
- **`evaluate()`** needs no exchange between batches, so it works the same way: each replica takes the next whole batch when it is free. This balances itself, without estimates. The metrics' accumulators are added up as today.
- Results may differ between machines within float32 precision, so the same input can give slightly different outputs from call to call.

### Rounds: training without an exchange at every step

This is what makes use case A work for small models (`syncEvery`). Instead of sharing each batch, the machines share the dataset:

1. The master gives every machine the weights, and a number of whole batches in proportion to its speed.
2. Each machine trains on its batches alone, with an optimizer state of its own.
3. The master averages the weights, weighted by the samples each machine trained on, and the next round starts.

A round of *k* steps costs one exchange of the weights instead of *k* exchanges of gradients and weights. An estimate for `mnist` on two RTX 3090s at 1 Gbit/s: 64 steps each take 38 ms and the exchange about 7 ms, so 128 steps take 45 ms instead of the 76 ms of one GPU, 1.7 times as fast. Sharing every batch would be about 15 times *slower* than one GPU.

- **`"auto"`** makes a round as long as it must be for the exchange to take at most 15% of it, and at most a tenth of an epoch.
- **It is not the same training:** the averaged model is not the one that a single machine would have reached. So it is off by default, and its step measures the accuracy on every benchmark after the same number of epochs. If that is within the spread of different seeds, `"auto"` becomes the default of `"replicas"`.
- BatchNormalization's averages are averaged like weights. A lost machine costs its part of the round, which the others train on next.

### Smaller gradients

**`gradientDType`** (`"float16"`, `"bfloat16"`, `"fp8_e4m3"`), for training with an exchange at every step: gradients are rounded to the dtype before they travel, and each machine adds its rounding error to its next gradient. Half or a quarter of the gradient bytes; weights still travel as they are. It changes the results, so it is off by default.

## Sections: cutting the model

### Cutting the graph

A model is one graph of ops, so the cut is made on the graph, and it works for loaded models, which have no layer objects.

- **Which section an op belongs to:** a forward op, its layer's. A backward op, that of the forward op it differentiates. Backward ops have no scope today, so `gradients()` must record this, beside the graph, so that saved files and graph hashes do not change. Every other op (losses, metrics, clipping, the optimizer) goes where its inputs are, or where most of their bytes are.
- **Stages:** each section has a forward, a backward and an update step. A value that crosses from one step to another becomes a graph input there, as the gradients of `build/split.js` do today. Values the backward step needs from its own forward step stay on the device.
- **What follows from this without special cases:** a weight shared by two sections is read in one and sent to the other, at a cost the partitioner sees. `clipNorm` sums each section's part and sends the scale back. Scalars of the optimizer are calculated once and sent, since `Math.exp` may differ between JavaScript engines.
- **Where a cut is allowed:** between layers, where each crossing value has the plain batch dimension or none. Inputs cannot be fed a multiple of the batch dimension today (`feedValue()`); values kept between a section's own steps need that, so internal inputs get it.

**The test that holds it together:** with one microbatch, the sectioned step does the same ops as the step on one resource, so on `"js"` and `"wasm"` it must give the same results **bit for bit**.

### Deciding where to cut

The partitioner is a function of plain data, so that it can be tested without machines:

| Input | From |
|---|---|
| Work per layer | Multiply-adds and bytes per op, from its shapes; a composite op through its decomposition; an unknown op by its elements |
| Speed per resource | A short calibration when first needed (a product, a convolution, an element-wise loop), then corrected by measured step times |
| Memory per layer | Weights, masters, optimizer state, gradients, and the values kept for the backward pass |
| Memory per resource | `memory` |
| Bytes at each possible cut | Shapes and dtypes of the crossing values, and their gradients |
| Connections | Measured with two messages, a small and a large one; through the training machine, the sum of both ways |

With *M* microbatches a step takes about `(sum of all stages and transfers) + (M - 1) * (the slowest stage or transfer)`. The partitioner goes through the layers in order and finds the cuts, the machine for each part and *M* that minimise this within every memory limit, by dynamic programming over (layers placed, machines used, last machine). That is exact for up to 8 machines and 48 possible cuts; with more layers, the cheapest neighbours are joined first. It may leave machines out.

Then the sections are compiled and their real `peakMemory` is compared with the limits; if one does not fit, the estimate is corrected and the search runs again. If no division fits, `model.create()` rejects and says how much memory is missing where. After measured steps, layers move between machines only between epochs, and only for an estimated gain of 20%, because their weights must travel.

### Running

Without microbatches only one section works at a time: that gives room for a larger model, but no speed. With them, section 1 starts on the second part while section 2 works on the first. Gradients are added up on each device over the microbatches, weighted by their sizes, and the update runs once, so the weights are never out of date. As with replicas, results then differ from one resource's by the order of additions, and BatchNormalization and Dropout work per microbatch.

`predict()` and `evaluate()` use the forward steps. `export()` and `loadWeights()` read and write each variable where it is. Starting values are made and sent one variable at a time, so the training machine never holds the whole model.

**Losing a section** loses its weights, so `fit()` rejects with `ResourceLostError` and training resumes from a checkpoint on the machines that are left. `onLost` is therefore an option of replicas only.

### Large language models: what fits

Five cards of 8 GB hold 40 GB. For a model of 31 billion weights, without what its activations and buffers need:

| | Bytes per weight | 31B takes | On 40 GB |
|---|---:|---:|---|
| Run, int4 | 0.5 | 15.5 GB | fits, about 3.1 GB per card |
| Run, int8 | 1 | 31 GB | fits, with 1.8 GB per card for everything else |
| Run, float16 | 2 | 62 GB | does not fit |
| Run **as this library holds int4 on a GPU today** | 4 | 124 GB | does not fit |
| Train small adapters (LoRA) on frozen int4 weights | 0.5, and the adapters | about 16 GB | fits, with short sequences and small batches |
| Train every weight with Adam in float32 (weight, gradient, two averages) | 16 | 496 GB | does not fit |

So on these cards a 31B model can be **run** and **adapted**, but not trained in full. In full, five such cards train a model of up to about 2 billion weights, where one card alone trains up to about 0.4 billion.

The network is not the problem here: between two sections only the activations of the new token travel, some 10 to 20 KB. For a single conversation the cards work one after the other, so it runs at the speed of one card that had enough memory; several conversations at once keep more cards busy.

What this needs besides cutting the model, none of which exists today:

1. **Packed weights on the GPU.** WebGPU and WebGL hold an int4 or int8 in 32 bits. Frozen weights must stay packed, eight or four to a word, and the products must unpack them in the shader. This is the precondition of use case B.
2. **Telling equal cards apart.** `listDevices()` finds one GPU per power preference, and Dawn chooses others by name, so five cards of one model in one computer cannot each be a resource. To be investigated: whether Dawn can be given an index, or a process per card can be shown only its own. (Dawn cannot; `"vulkan"` and `"cuda"` take an index: [step 13](#steps).)
3. **A key-value cache:** variables that a prediction keeps for the next token. Without it, every token computes the whole text again.
4. **Reading published models** (safetensors), straight to the section that holds each weight. `load()` collects a file's values in this machine's memory.
5. **Adapter layers** (LoRA), and rotary position embeddings, which most published models use.

Points 4 and 5, and tokenizers, are about language models and not about distribution, so they get a plan of their own. This plan makes the room for such a model. *Since:* the key-value cache is the decoding pass of `generation: true`, and safetensors are read by `importWeights()` (both 2026-12-10, [training essentials](done/2026-12-10-training-essentials.md)); attention takes `rotary` positions (2026-12-14, [the first release](2026-12-14-first-release.md)); point 2 is [step 13](#steps); LoRA is not a layer yet.

## Data: sharing and cache

Today the training machine loads every sample and sends it every time. Two additions, which work together:

**1. Samples stay where they are computed** (`cacheMemory.remote` and `.gpu`).

- Every sample gets a number. The first time a machine needs it, its tensors travel and the machine keeps them while its budget lasts, on its GPU first and then on its host: the same `SampleCache`, running there. Later only numbers travel, and the batch is stacked there.
- The training machine knows who holds what. Of each batch, a machine gets the samples it holds, up to its share; the rest go where there is room. **The batch itself does not change**, so shuffling stays global.
- So the data spreads over the machines: each holds about its share, and together they can hold a dataset that fits on none. With two equal machines that each hold half of the data and a batch of 64, about 3 samples per batch are on the wrong machine (the spread of a random split), so about 95% of the samples' traffic goes away. Where a budget has room, those samples are kept too, until nothing travels.
- Nothing is evicted, as today: an epoch goes through everything once, where dropping the least recently used sample is the worst choice.
- With sections, `x` is cached where the first layers are, and `y` where the losses are.

**2. Machines load samples themselves** (named loaders), for data on a shared disk or copied to each machine:

```js
// On the machine that offers its GPU
gw.backend.offerResources(channel, { "resources": ["gpu0"], "cacheMemory": { "host": "16GB" }, "loaders": { "photos": loadPhoto } });

// On the machine that trains
const dataset = new gw.data.Dataset(loadPhoto, { "batch": 64, "remoteLoader": "photos", "cacheMemory": { "host": "2GB", "gpu": "4GB", "remote": "16GB" } });
```

The definition travels as JSON, never code, as ops travel by name. A machine without a loader of that name is sent the samples. The documentation must say that a definition comes from the other side: a loader that takes a file path has to check it.

**Ahead of time:** the next batch is loaded, or sent, while the current step computes.

## The protocol

`PROTOCOL` becomes 2, then 3 (times and parts, 2026-12-14); both sides must be updated together, as today.

- **Values kept on the other side:** a result can stay there under a number, and a step can be fed such a number instead of a tensor. Sections, a moved primary and cached batches all use this.
- **Order per replica, not per channel:** today a peer answers one message at a time, so a slow loader would hold up training. Samples and values are taken in as they arrive; a step waits for the values it names.
- **Several variables per message**, read and set.
- **Times and memory** in every answer.
- **Parts:** long messages are cut, so that a small one is not stuck behind a large one, and transports with a size limit work.
- **Direct connections between machines** (last step): until then, what goes from section 1 to section 2 passes through the training machine, which forwards the bytes without decoding them.

## Steps

Each step ends with its tests, declarations and documents. CPU backends first, then WebGPU and WebGL, as usual.

1. **Fix what is there.** *Done (2026-12-10).* Shares on a GPU or another instance have really left before a local CPU step takes the thread (`#runAll()` in `parallel.js`); the next batch loads while a step runs on several resources too; variables travel together, in groups of up to 2^22 values (`src/model/values.js`), so a step sends a remote machine 2 messages (3 to a remote primary), where `cifar10-cnn` took 11 and 12. No change of the protocol was needed. The tests are in `tests/unit/backends/remote-edge-cases.test.js`.
2. **Two real machines.** Run `examples/getting-started/05-distributed/` over a WebSocket between two computers, which was never done; add `tests/bench/distributed/distributed.mjs` and a test channel with a set bandwidth and latency. *Done when* the measured times are in this plan and the cost formula is within 25% of them. *Partly done (2026-12-14):* the test link (`tests/helpers/links.js`, tested in `tests/unit/backends/remote-link.test.js`) and the benchmark, over the link to a worker thread or between two computers over TCP (`--serve`, `--connect`); on the link and over TCP within one computer the formula is within 13% and 16% of every measured time, with two corrections ([measurements](#measured-over-a-test-link)). Open: two real computers, the benchmark's `--serve` and `--connect` and the example over a WebSocket.
3. **Protocol 2**, with kept values, times, parts, `timeout`, and `link` in `ResourceInfo`. *Done (2026-12-14):* protocol 2 keeps values between stages on the other instance and forgets them when told (2026-12-10); protocol 3 (2026-12-14) has every answer say how long its request waited and was handled there (`waited`, `seconds`), from which the connection measures its link (`src/backend/remote/link.js`: the shortest transfer of a small request for the latency, the median of the last 16 large ones for the bandwidth), given as `ResourceInfo.link` once both are known; a channel's `partSize` sends longer messages in parts (`parts.js`), which every channel puts together; a remote resource's `timeout` loses the resource when a request outlasts it, after the messages that arrived meanwhile were taken in. Tested in `tests/unit/backends/remote-protocol.test.js`: over the test link of 20 MB/s and 4 ms, the link measures 20.3 MB/s and 4.3 ms. A large request back sooner than a round trip of the latency shows that latency too long, and the connection pings to measure it again, one ping at a time (2026-12-26: CI's run #123 failed where a busy runner had the pings after the handshake measure 7 ms of a link's 2 ms, and no step then gave a bandwidth; `tests/unit/backends/remote-link-edge-cases.test.js`). Parts follow each other in order, so a small message still waits behind a large one: that comes with order per replica, which is not done. Memory in the answers is step 4's.
4. **Memory limits:** `memory` on resources and offers, and remote bytes in `gw.memory()`. *Done (2026-12-14):* `addResource({ memory })` on every backend, told to another instance (`src/core/memory-limit.js`, 2026-12-10); `offerResources({ memory })`, a size for each offered resource or sizes by id, an account charged with what the resource gains or loses while that instance's requests are answered (what else allocates there meanwhile counts too), the smaller of it and the resource's own limit told in the handshake; every answer says what the other instance's models hold there (`used`), which `gw.memory()` gives under the remote resource's id until it is removed. Offering a `"js"` resource makes models keep their variables in its buffers, so that they are counted. Tested in `tests/unit/backends/remote-memory.test.js`. Open: what a CPU section keeps between its stages is planned for, but not counted against the limit; a model's `dispose()` sends no answer, so `gw.memory()` shows the bytes of its last request until the next one or the removal; `cacheMemory` of offers comes with step 7.

Use cases A and C:

5. **Jobs for whoever is free** (C): `distribution: "replicas"` for `predict()` and `evaluate()`. *Done when* two equal machines do at least 1.8 times the work of one, and a machine half as fast does about half as many jobs. *Implemented (2026-12-10)* (`router.js`, `jobs.js`), tested on simulated machines of a set speed (`tests/helpers/machines.js`).
6. **Balanced training** (A): shares by speed, the moved primary, going on after a loss, `model.distribution()`. *Done when*, on the test channel, a machine half as fast gets about a third of the batch; one behind a slow connection gets nothing; and no case is more than 5% slower than the best single machine, after the first 50 steps. *Done (2026-12-14), but the measurement of its condition:* shares by speed, going on after a loss, `model.distribution()` (2026-12-10); the moved primary: each other replica is weighed as the primary, its cost less the exchange its measured link prices, and where it wins by 10% the primary moves there before the next pass, with every variable and the optimizer's state; the first resource keeps a copy on the host after every epoch and takes over from it if the moved primary is lost, the pass running again (its steps counted again); `onLost` ("continue", "error"); the diagnostic `resource-idle`. Tested on simulated machines (`tests/unit/model/balanced-primary.test.js`). Open: the condition measured on a GPU beside a CPU, which the measurements below suggest (the GPU first: 10.5 ms; the CPU first, before the primary moved: 27.0). See [measurements](#measured-on-a-gpu-and-a-cpu).
7. **The cache on other machines** (A). *Done when* a dataset that fits sends no samples after the epochs that fill the cache, and one that fits only on two machines together sends less than 10% of what it sends without a cache. *Done (2026-12-14):* every definition has a number, unique over all datasets; with `cacheMemory: { remote }` a remote replica's run names its samples, sends only those the other instance lacks, and marks which of those to keep while the dataset's budget and the offer's `cacheMemory` last (`src/model/remote/rows.js`: both sides count a row's bytes alike, so they agree on what is kept); on several resources a remote replica gets first the samples it holds, up to its share (`sharesOfBatch()`). Tested in `tests/unit/backends/remote-rows.test.js`: a dataset that fits sends each sample once (128, 0, 0 rows), and trains bit for bit as without; on a local and a remote resource whose budget holds 80 of 128 samples, the fifth epoch sends less than 10% of the 64 rows it sends without one. Kept on the other instance's host, not its GPU; nothing is dropped until the model is disposed; with sections, nothing is kept yet.
8. **Rounds** (A): `syncEvery`. *Done when* two equal machines finish an epoch of `mnist` at least 1.5 times as fast as one over a 1 Gbit/s test channel, with the accuracy of every benchmark measured beside one machine's. *Implemented (2026-12-14):* `distribution: { mode: "replicas", syncEvery }` (a number, or `"auto"`), `src/model/distribution/rounds.js` and `round-jobs.js`: the model is built without the split step, every replica trains whole batches alone with an optimizer state of its own, and after `syncEvery` batches per replica the weights are averaged, weighted by the samples each trained on; batches fill every place, two on a replica that does not hold the thread, the host first giving the event loop a turn so that the others' answers are taken in; a remote replica names the samples it keeps (step 7). `"auto"`: the exchange at most 15% of a round, a round at most a tenth of the last epoch. Also found: the link measured on a connection whose other side started slowly kept the handshake's wait as its latency, and so no bandwidth; the connection now pings after the handshake and every 64 requests, and the latency is the shortest of the last 8 small requests. Measured with `tests/bench/distributed/distributed.mjs` (`mnist`, `"wasm"` on one thread each side, the worker behind the `lan` test link of 117 MB/s, its samples kept there): 2.8 and 2.9 ms per batch in rounds of 15, against 4.2 on one CPU, 1.45 to 1.5 times as fast, with epochs of 300 batches, whose tenth capped the rounds; with an epoch as long as `mnist`'s (469 batches, `--steps 469`), rounds of 18 (by the exchange's 15%, not the cap) and 2.7 ms per batch: 1.56 times as fast, the condition met on the test link. What a round costs: over 42 rounds of 1,200 batches, 256 ms waiting for the last batches and 440 ms averaging (reading 400 KB from the other instance and giving it the mean), 0.58 ms a batch. Tried and left out (2026-12-14): reading each replica's weights as soon as its own batches allowed (the other instance's at once, as it answers in order), so that they travel while the others finish: 2.9 ms a batch with it and without, measured side by side. Tested in `tests/unit/model/rounds.test.js` on simulated machines: two equal ones 1.5 times as fast or more. The accuracy (`tests/bench/training/rounds-accuracy.mjs`: 3 epochs from the same starting weights, two `"wasm"` resources, one seed): `mnist` 95.6% on one resource, 95.5% in rounds of 8, 95.6% in rounds of 32; `fashion-mnist` 87.5%, 87.5%, 87.8%; `cifar10` 45.5%, 44.3%, 44.9%; `california-housing` an error of $43,302, $43,346, $43,375. Within a point but `cifar10`'s rounds of 8 (1.2). Over three seeds (`--seeds 3`, 2026-12-14), the means on one resource, in rounds of 8 and of 32: `mnist` 95.60%, 95.60%, 95.60% (one resource's seeds 95.5 to 95.7%); `fashion-mnist` 87.77%, 87.87%, 87.67% (87.5 to 88.3%); `cifar10` 45.63%, 45.50%, 44.90% (44.5 to 46.9%); `california-housing` $43,338, $43,603, $43,473 ($42,406 to $44,306), rounds a little worse at every seed (0.1 to 0.9%). Every one within the spread of seeds; the first run's 1.2 points were too (the same seed gave 45.9% this time: which machine trains which batch follows timing). By this plan's rule, `"auto"` could become the default of `"replicas"`; the owner decided so on 2026-12-14, before the convolutional benchmarks and `shakespeare` were measured (slow on a CPU). Measured after it (`--seeds 3`, the same 3 epochs), the means on one resource, in rounds of 8 and of 32: `mnist-cnn` 98.37%, 98.30%, 98.40% (one resource's seeds 98.0 to 98.7%); `cifar10-cnn` 65.87%, 65.30%, 65.03% (63.3 to 67.8%); `shakespeare` 42.30%, 42.17%, 41.70% (42.0 to 42.6%). Within the spread of seeds but `shakespeare`'s rounds of 32, 0.6 points below one resource and under its lowest seed at two of three: a cost, small, where rounds are long; rounds of 8 cost nothing measurable anywhere. The default stands; `"auto"` caps a round at a tenth of the last epoch. Since then `distribution: "replicas"` trains in rounds (`syncEvery: "auto"`) but where something divides a batch: `shares`, `gradientDType`, or an optimizer with `accumulationSteps` above 1 (which rounds cannot do); `syncEvery: 1` asks for divided batches. Decision 1 holds: without `distribution`, nothing changes; and `"auto"` still chooses divided batches, which its estimates are of.
9. **Named loaders.** *Done (2026-12-14):* `Dataset({ remoteLoader })` and `offerResources({ loaders })`, the loaders' names in the handshake; a remote replica's run sends the definitions of the samples the other instance neither keeps nor has been sent, where it offers that loader and the definition is JSON (checked as a value: strings, finite numbers, booleans, null, arrays and plain objects), and that loader makes the samples there, which it keeps as samples sent (`src/model/remote/rows.js`; offerResources' options in `offer-options.js`). Tested in `tests/unit/backends/remote-loaders.test.js`: every sample loaded there, the same training bit for bit, once with a budget; a loader it lacks or a typed array definition sent as values. The training machine still loads every batch itself: what is spared is the sending.

Use case B:

10. **Packed weights on WebGPU:** int4 and int8 weights that are not trained take 4 and 8 bits. *Done when* a quantized model's weights take at most 1.1 times their size in its file, with the same results as today. (Useful on one card too.) *Done (2026-12-14):* `src/backend/webgpu/device/packed.js` and the device variable store: such a variable (int8, uint8, int4, uint4) is held four or eight to a 32-bit word, and a step is given its values unpacked by a kernel into a buffer that lives as long as the run; the kernels are unchanged. A model of a 64 → 512 → 4 network from an int8 file of 286 KB holds 281 KB on the GPU (1.1 MB before), from an int4 file of 150 KB 144 KB, with the same predictions and weights read back; a GPU case (`tests/cases/webgpu/device.js`) checks it. A step first gave every such weight unpacked to its kernels, a buffer of its 32-bit values for the run; since 2026-12-14 the `dequantize` that reads a quantized file's codes unpacks them as it loads them (`core/runtime/executable/packed-reads.js`), and a prediction makes no unpacked copy (the GPU case counts the unpack passes: none). What a step still makes: the `dequantize` writes each weight in float32 for the product that takes it, a buffer of the plan (on every backend), which the plan reuses once the product has read it, so that about the largest layer's weights in float32 are there at a time (the test model's 1 MB beside its 281 KB of packed weights). That too is gone (2026-12-14): `dequantizedMatmul` and `dequantizedDense` (composite, `src/ops/definitions/composite/dequantized.js`), which rewrite rules put where a matrix of codes times its scale is a product's weight, and whose WebGPU kernels (the tiled, split and few-rows products) read the codes packed and scale each as they load it; the "js" and "wasm" kernels make the weight in scratch memory, which a host plan now shares among its kernels (one region, the largest request). The test model's plan: a peak of 15 KB on the GPU, 154 KB before. A 1024 → 4096 → 4096 → 1024 network on the RTX 3090 (medians of 30 predictions, fused and unfused alternating, the CPU busy with another benchmark): int8 at batch 1 1.47 ms against 4.88, at batch 64 0.95 against 1.13; int4 0.35 against 0.64, and 0.98 against 1.16; the plan's peak 84 MB against 168 MB.
11. **Cutting the graph**, with the layers placed by hand (`layers`), one microbatch. *Done when* every benchmark model gives the same results bit for bit on 1, 2 and 3 CPU sections, checkpoints included. *Done (2026-12-14):* implemented on 2026-12-10 and tested on four small models that cut in different ways; since 2026-12-14 also on every benchmark's architecture, made small (`tests/unit/model/sections-benchmarks.test.js`: the networks of Dense layers, the convolutional ones, the regression and the Transformer, with their losses and optimizers), each bit for bit on 1, 2 and 3 CPU sections, losses, evaluation, predictions and checkpoint.
12. **The partitioner.** *Done when* it finds the best division of small cases that a test tries exhaustively, and a model with a `memory` limit below its size on each machine trains on two. *Implemented (2026-12-10)*, on `"js"`, `"wasm"` and `"webgpu"`.
13. **Equal cards in one computer** as resources of their own, as far as the runtime allows. *Investigated (2026-12-14), not possible in this runtime:* Dawn's Node binding (the `webgpu` package, 0.6.2) chooses an adapter only by its name (`create(["adapter=<name>"])`, the first adapter whose name matches) or by WebGPU's power preference, and lists the others only in an error message, by backend and name; `requestAdapter()` gives one adapter per preference. Cards of one model share a name, so a second one cannot be reached, and no index or LUID is exposed. Browsers give one adapter per preference too. What remains is a process per card that sees only its own, where the operating system or driver can hide the others (Mesa's Vulkan drivers by `MESA_VK_DEVICE_SELECT`, which takes vendor and device ids, also equal for equal cards), each offering its resource over IPC as `examples/getting-started/05-distributed/ipc.mjs` does: the `"remote"` backend makes each a resource. Not tried here: this computer has one GPU (an RTX 3090). To do once Dawn exposes adapter enumeration in Node, or with a machine of equal cards. *Since (2026-12-16):* the native backends tell equal cards apart in one process: `"vulkan"` (2026-12-15) and `"cuda"` (2026-12-16) take `device` as an index into `gw.backend.listDevices()`, or a name, so that each card can be a resource of its own; not tried on equal cards, which this computer lacks. Dawn (`"webgpu"` in Node) and the browsers still cannot, and for them a process per card stays the way.
14. **The key-value cache**, held by each section for its layers. *Done (2026-12-14):* a model with `generation: true` may be in sections; `decode` and `prefill` are cut as the other steps, and each layer's states (attention's keys and values, a recurrent layer's states) stay on the section that holds the layer between tokens (`Sections.decode()`): the generator is given an empty tensor for each, which, fed back, stands for the state there; a state is freed once a step took it, or once another replaced it untaken. On 2 and 3 CPU sections it decodes bit for bit as on one resource, token by token and with a prompt, and a token's answers from a section on another instance carry less than its keys and values (`tests/unit/model/sections-generation.test.js`).
15. **Microbatches.** *Done when* two equal sections on a fast connection train at least 1.5 times as fast as one machine. *Implemented (2026-12-14):* `distribution: { mode: "sections", microbatches }` (a number, or `"auto"`; default 1, which keeps step 11's results): the split training step, every part's gradient stages started at once, the gradients averaged by size, one update (`src/model/distribution/sections/microbatches.js`). Tested in `tests/unit/model/sections-microbatches.test.js`: within 1e-4 of one resource after three epochs; on simulated machines charged by their share of the work (the test machines now wait exactly, not by Windows' 15.6 ms timer steps), two sections in 8 parts train at least 1.5 times as fast as one machine doing all of it. Evaluations and predictions are cut into parts too, and `"auto"` chooses *M* by the formula above once the sections are planned, from their measured speeds and links (`sections/parts.js`, 2026-12-14; `tests/unit/model/sections-parts.test.js`). *M* is chosen together with the cut (2026-12-14, `partitionInParts()`): the division of the least sum puts a model that fits on one resource there, which parts cannot speed up, while two balanced sections in parts can be faster; the partitioner takes a bound on a section's seconds, and the divisions of the least sum under a bound lowered below the last one's slowest are each weighed with their best *M* (four equal layers on two equal resources: one section of 4 s by the sum; two of 2 s in parts, under 2.4 s). *Measured on real compute (2026-12-16)*, two processes of one computer over TCP ([beside PyTorch](#beside-pytorch-on-two-processes)): it found two bugs, both fixed. Every part's gradients came to the host to be averaged there, and the mean went back (for eight Dense layers of 1,024 units, 84 MB a step through the connection); and the optimizer's state of every section's weights was placed on the first section, since the split update takes a gradient as a graph input, which belongs to no section, so the moments travelled at every update and the first section held all of them. Now a part's gradient step adds its gradients, times its size, to sums of optimizer state beside the weights (`accumulate()`, as the optimizer's `accumulationSteps` does), the update runs the optimizer on their mean and sets them to zero, and an assign fed by an input `gradient:<variable>` goes with that variable (`place.js`); a local section runs one stage at a time, so that two parts never add to its sums at once, and a batch that fails midway has its sums set to zero by the step `reset` before the next one (`tests/unit/model/sections-edge-cases.test.js`). The eight Dense layers in four parts, four threads a process: 389 ms a batch before, 149 after, against 142 on one process. The condition is not met on this computer: the best measured, one thread a process and eight parts, is 1.17 times one process (436 ms against 510); smaller parts make smaller products, which use the threads worse, and Windows' TCP over localhost stalls on messages of a few hundred KB. Open: real machines, and a measurement on Linux.

Then:

16. **`"auto"`.** *Done when* it picks the fastest measured mode, or one within 10% of it, for every benchmark model on three test networks. *Implemented (2026-12-14):* `distribution: "auto"` in `model.create()` and `model.import()` (`src/model/distribution/auto.js`; an import is built again from what it read, `rebuild()`, where replicas split its training step): the estimates of one resource, replicas and sections from the layers' work and what each resource measures; the fastest that fits taken, `distribution().estimates` giving them. Tested in `tests/unit/model/distribution-auto.test.js` on three cases: a CPU beside a machine behind a slow link trains alone; two machines that compute slowly behind fast links take replicas; resources without room for the model take sections; an imported model takes replicas and keeps the file's weights. Sections that it chooses choose their microbatches too (`"auto"`), where the resources have room for twice the model's estimate: parts split the training step, which keeps every gradient beside the weights, and sections chosen for want of room may have none to spare (found 2026-12-14 by `npm run test:wasm`: on `"wasm"` the test's two resources of 4 MB no longer held the split step; such sections now take one part). Open: the condition measured on the benchmarks and three test networks; rounds are not among the choices (they change the training, and stay opt-in).
17. **Smaller gradients:** `gradientDType`, with its accuracy measured on the benchmarks. *Implemented (2026-12-14):* `distribution: { mode: "replicas", gradientDType }` ("float16", "bfloat16", "fp8_e4m3", "fp8_e5m2"): the split gradient step rounds each gradient plus a residual to the dtype, the residual keeping what the rounding left (error feedback), each replica's own optimizer state (`src/model/build/split.js`); the host averages them into float32. Tested in `tests/unit/model/gradient-dtype.test.js`: the gradients from another instance over 4 epochs took 186 KB in float32, 96 KB in float16 and 51 KB in fp8_e4m3, at the same loss to four digits (0.52073, 0.52073, 0.52071); residuals are not weights, and a checkpoint resumes without the option. The accuracy on the benchmarks (`tests/bench/training/gradient-accuracy.mjs`, 2026-12-14: 3 epochs from the same starting weights, one `"wasm"` resource beside two replicas whose gradients are sent in each dtype, three seeds): `mnist`, seeds 0 to 2, one resource 95.6%, 95.7%, 95.5%; float32 95.4%, 95.7%, 95.5%; float16 95.3%, 95.9%, 95.9%; bfloat16 95.5%, 95.8%, 95.7%; fp8_e4m3 95.3%, 95.6%, 95.3%. `fashion-mnist`: 87.5%, 88.3%, 87.5%; float32 the same; float16 87.5%, 87.9%, 87.8%; bfloat16 87.5%, 88.1%, 88.3%; fp8_e4m3 87.8%, 87.7%, 87.8%. `cifar10`: 45.5%, 44.5%, 46.9% (a mean of 45.63%); float32 45.8%, 43.4%, 46.0% (45.07%); float16 45.7%, 43.6%, 44.3% (44.53%); bfloat16 45.4%, 44.4%, 45.8% (45.20%); fp8_e4m3 45.8%, 45.1%, 47.6% (46.17%). `california-housing`, the error: $43,302, $44,306, $42,406 (a mean of $43,338); float32 the same; float16 $43,259, $44,240, $42,487 ($43,329); bfloat16 $43,379, $44,159, $42,371 ($43,303); fp8_e4m3 $43,362, $44,295, $42,502 ($43,386). Every dtype within the spread of the seeds (the widest, `cifar10`'s, 44.5% to 46.9% on one resource), and its mean within 0.6 points or 0.2% of float32 replicas': no dtype costs accuracy that these runs can tell. *Done (2026-12-14).*
18. **Direct connections**, if step 15 shows that forwarding is what limits sections.
19. **Replicas with batch normalization, repeatable.** Found by step 2 of [the hardening plan](done/2026-12-18-hardening-the-backends.md) (2026-12-18) and moved here by the owner the same day: replicas that divide each batch (`syncEvery: 1`) of a model with a BatchNormalization train differently from run to run. On a chain of a Dense layer, a BatchNormalization and two Dense layers (`waveSamples(40)`, batches of 16, Adam, three epochs), the second epoch's loss is 0.669187 or 0.685526 from one run to the next, on any two resources (`js` and `js`, `js` and `vulkan`, `vulkan` and `vulkan`, `vulkan` and `cuda`, `js` and `cuda`): two values, not a spread, so timing decides something structural, not the order of sums. Without the BatchNormalization every pair gives one `"js"` resource's losses to six digits. That each share normalizes over its own samples is by design (the GPU cases' replicas case leaves the normalization out for it); that the same run differs from run to run is not. *Done when* the cause is found, and such a model gives the same losses in every run on every pair of resources (a case beside `distribution.js`'s, with the normalization). *Done (2026-12-22).* **The cause is the shares by speed**, not a race: `syncEvery: 1` without `shares` divides by `"speed"` (`speed-shares.js`), whose first steps measure with divisions that follow the timing. Three batches of the first size take equal shares, the next three give the faster half of the resources 3 parts of 4 (`#uneven()`), then the division of `balance()` is tried against the primary alone. So which resource measured faster on its equal share decides whether a batch of 16 goes 12 and 4 or 4 and 12, and a BatchNormalization normalizes each share by its own statistics: two values. On two `"js"` resources (the step's chain, a Dense layer of 16, the normalization, Dense layers of 16 and 2, `waveSamples(40)`, batches of 16, Adam at 0.01, three epochs), one run in six divided 12 and 4 and gave a second epoch of 0.560390, the five others 4 and 12 and 0.542798; with `shares: "equal"`, `[3, 1]` or no `distribution` every run gave the same, and without the normalization both divisions gave 0.665718. A Dropout follows the division alike, each share drawing numbers of its own: 0.613350 or 0.573587. The plan's own rule did it, "BatchNormalization and Dropout work per share" ([Repeatability](#training)): the timing chose what a step computes. **The fix:** where a training pass assigns what it calculates from its batch (BatchNormalization's averages; `followsDivision()` in `balanced.js`), shares by speed cut a batch into groups, those of equal shares, one per resource (`equalGroups()` in `shares.js`); the balancer gives each resource whole groups (`balance()` over as many parts as resources), and a resource with several computes them one after another (`runShares()`), each group drawing the random numbers its equal share draws. The division then changes where a group is computed, never what. One size is measured, a group's, whose cost holds its fixed part; and the primary does not move, since a primary with several groups sends their gradients to the host as the others do, which moving it was to save. Such a model trains as with equal shares in every run, bit for bit on the CPU, whichever resource computes which group (on two `"js"` resources, one alone is as fast as both, and the balancer gave one of them both groups): the chain with and without a Dropout, three runs each, and on two simulated machines, one ten times slower, which gets no group (`tests/unit/model/replicas-edge-cases.test.js`, which fails before the change); `SpeedShares` in groups on plain numbers (`partition.test.js`). The GPU case "replicas with a normalization whose shares follow their speed train the same in every run on the GPU and the CPU, as equal shares" (`tests/cases/webgpu/distribution.js`): the chain of that file on the GPU and the CPU, either first, two runs each, within 1e-3 of two `"js"` resources with equal shares. It passes on `"webgpu"`, `"vulkan"` and `"cuda"` on the RTX 3090 (2026-12-22, with the rest of their distribution groups); with `"js"` and `"wasm"` in the GPU's place it passes too, and before the change it fails (0.6728 against 0.6146 in the second epoch). A resource that gets no group has the note "resource-idle" as before, its cost per sample: measured at one size, a cost holds its fixed part in its time per sample. Everything else trains as before, compared before and after the change: bit for bit without `distribution`, with equal and given shares, a Dropout alone, on one and on three resources; by speed without a normalization, to six digits, as before. What groups cost: a share is never smaller than a group, and a resource with several runs a step for each and sends their gradients to the host, where shares by speed gave a resource the whole batch in one step, its gradients kept on its device. Open: a model with a Dropout and no normalization still follows the division under shares by speed (its losses were to stay as they are); groups would serve it as well, or Dropout's numbers drawn by a sample's place in the batch, which would make any division draw what one resource draws.

### Measured on a GPU and a CPU

On 2026-12-10, in WSL: an RTX 3090 through OpenGL (`options: { api: "opengl" }`) and the CPU on one `"wasm"` thread, in one process. One run each, so differences of a few milliseconds mean little.

`mnist-cnn`'s layers without dropout on made-up samples, batch 128, the second timed epoch, in ms per batch:

| Resources | Training | Evaluation |
|---|---:|---:|
| GPU alone | 7.7 | 4.0 |
| CPU alone | 189.3 | 63.2 |
| Both, equal shares | 142.1 | 40.6 |
| Both, `"replicas"`, GPU first | 10.5 | 5.8 |
| Both, `"replicas"`, CPU first | 27.0 | 5.6 |

With the GPU first, the balancer leaves the CPU out, as it should. With the CPU first, the CPU still updates the weights, and training takes 2.6 times as long: what moving the primary would gain.

Seven hidden Dense layers of 2,048 units with Adam, batch 64, take 437 MB on that GPU. On resources of the same GPU limited to 180 MB each, one fails with an `OutOfMemoryError`, and three of four train it in sections, within their limits and to the same loss, at 41 ms a step where the whole model takes 5.4: every value between sections goes through the host. Limited to 140 MB, the model is refused when it is created: two of its large layers need about 150 MB together, and there are six for four resources.

### Measured over a test link

On 2026-12-14, `tests/bench/distributed/distributed.mjs` on an Intel Core i7-12700KF under Windows: the other instance a worker thread of the same process behind the test link (`tests/helpers/links.js`), `"wasm"` on one thread on both sides, batch 128, Adam, the benchmarks' layers on made-up samples, 20 timed steps; ms per step, measured and by the formula. The link's networks: `10gbit` 1.25 GB/s and 0.05 ms each way, `lan` 117 MB/s and 0.25 ms, `wifi` 12.5 MB/s and 2 ms, `internet` 2.5 MB/s and 15 ms; `loopback` adds nothing.

`mnist`: a step sends the other instance 397 KB alone, 597 KB with equal shares and receives 398 KB; 2 messages and 1 answer.

| Network | Other instance alone | Formula | Both, equal shares | Formula | Both, `"replicas"` | Formula | Shares |
|---|---:|---:|---:|---:|---:|---:|---|
| loopback | 4.4 | 4.4 | 5.7 | (calibrates) | 4.7 | 4.3 | 128/0 |
| 10gbit | 4.5 | 4.4 | 6.6 | 6.2 | 5.0 | 4.3 | 128/0 |
| lan | 4.5 | 4.4 | 14.4 | 14.5 | 4.8 | 4.3 | 128/0 |
| wifi | 33.0 | 32.6 | 91.6 | 90.8 | 4.6 | 4.3 | 128/0 |
| internet | 164.5 | 162.8 | 442.9 | 442.6 | 4.2 | 4.3 | 128/0 |

`mnist-cnn`: 397 KB alone; 1,060 KB sent and 861 KB received with equal shares.

| Network | Other instance alone | Formula | Both, equal shares | Formula | Both, `"replicas"` | Formula | Shares |
|---|---:|---:|---:|---:|---:|---:|---|
| loopback | 238.1 | 239.0 | 130.7 | (calibrates) | 127.9 | 130.7 | 64/64 |
| 10gbit | 237.3 | 239.0 | 127.6 | 131.5 | 129.5 | 131.5 | 64/64 |
| lan | 239.1 | 239.0 | 146.9 | 147.2 | 146.1 | 147.2 | 64/64 |
| wifi | 242.0 | 239.0 | 287.6 | 291.2 | 235.7 | 238.9 | 88/40 |
| internet | 247.7 | 239.0 | 942.2 | 946.5 | 234.9 | 239.4 | 128/0 |

Over TCP between two processes of the same computer (`--serve`, `--connect localhost`), the connection measured by its echoes: `mnist` 5.3 alone (formula 4.5), 15.9 with equal shares (17.2), 4.6 with `"replicas"` (4.3, the CPU alone); `mnist-cnn` 258.4 (244.8), 183.3 (154.9), 166.1 (154.9, 64/64).

- **The formula holds, with two corrections.** Every time on the link is within 13% of it (`mnist`'s `"replicas"` on `10gbit`, 5.0 against 4.3; the others within 9%), and over TCP within 16%.
    - *The host's work on the exchange* is part of a step's fixed time: encoding, decoding and adding up the gradients on the training machine, 160 to 360 MB/s of exchanged bytes here, 2.7 ms for `mnist`'s 1 MB, as much as the other instance's compute. The benchmark measures it once over no delay (the run marked "calibrates") and uses it on the other networks. The balancer measures whole steps and so counts it already; the partitioner's costs (sections) do not.
    - *A resource alone does not wait for each answer:* the next step leaves before the last one's answer is in, so a step takes the slowest of computing and sending each way, not their sum: `mnist` over `internet`, 164.5 ms where the sum gives 197. The moved primary of step 6 is such a resource.
- **The balancer chose well everywhere:** the CPU alone for `mnist` on every network, where the exchange costs more than the other half of a step; both halves of `mnist-cnn` on fast networks (1.9 times as fast as one CPU); 88/40 over `wifi` (235.7 ms, where equal shares take 287.6 and the CPU alone 239); the CPU alone over `internet`.
- **A test link holds a message back on the side that receives it**, from when it was sent. Its first version held it on the sending side, whose thread then computed the CPU's share: at 0.06 ms of latency, `mnist-cnn` on both took 240 ms, as long as one CPU.
- **A channel's `send()` must resolve once the connection has taken the bytes.** `runTogether()` waits for it before a CPU step takes the thread (`haveLeft()`), and a large message that Node has not written by then waits for the end of that step: over TCP, `mnist-cnn` on both took 188 ms with a `send()` that resolved at once and 147 ms with one that waits for `socket.write()`'s callback. The declarations, the website and `gpu-machine.mjs` say so now; `createChannel()` already waited for the "ws" package's callback.
- **TCP over localhost on Windows stalls** 20 to 35 ms on some messages of a few hundred KB, Node alone too, so the benchmark measures a connection by the mean of its echoes and gives the best beside it. Two real computers have yet to show what their network does.

### Beside PyTorch, on two processes

On 2026-12-16, `tests/bench/distributed/distributed-compare.mjs` on an Intel Core i7-12700KF under Windows: two processes of the same computer, each on CPU threads of its own, joined over TCP on localhost, GradWeaver's (`"wasm"`, the other process offering its resource) and PyTorch 2.14.1's (gloo) alike; the benchmarks' networks and eight Dense layers of 1,024 units (`dense-8x1024`, whose halves take equal work) on made-up samples, batch 128, Adam; milliseconds per batch, the median of 3 passes of 20 steps, and in brackets the speed against one process of the same framework. *Divided*: each process half of every batch, the gradients exchanged at every step (GradWeaver's resources without `distribution`; PyTorch's DistributedDataParallel). *Rounds*: each trains whole batches alone, the weights averaged every 8 batches of each (`syncEvery: 8`; PyTorch's PeriodicModelAverager, local SGD). *Sections*: the network cut after half of its layers with weights but the scores', 4 parts of every batch (PyTorch's pipelining, GPipe's schedule), measured after the fixes of step 15.

One thread a process:

| Network | GradWeaver one | divided | rounds | PyTorch one | DDP | local SGD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 4.2 | 14.7 (0.28) | 6.9 (0.61) | 1.0 | 1.8 (0.52) | 0.6 (1.71) |
| `mnist-cnn` | 241.7 | 154.1 (1.57) | 127.1 (1.90) | 61.5 | 45.1 (1.36) | 34.3 (1.79) |
| `cifar10-cnn` | 451.6 | 241.6 (1.87) | 249.9 (1.81) | 96.4 | 54.1 (1.78) | 52.1 (1.85) |

Four threads a process:

| Network | GradWeaver one | divided | rounds | sections | PyTorch one | DDP | local SGD | GPipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 1.8 | 9.5 (0.19) | 2.9 (0.61) | | 0.6 | 1.8 (0.32) | 0.4 (1.33) | |
| `mnist-cnn` | 69.1 | 58.0 (1.19) | 42.9 (1.61) | 85.0 (0.79) | 21.0 | 29.2 (0.72) | 16.1 (1.30) | 38.5 (0.58) |
| `cifar10-cnn` | 125.3 | 85.6 (1.46) | 86.4 (1.45) | 123.3 (1.05) | 32.2 | 24.8 (1.30) | 21.3 (1.51) | 48.1 (0.69) |
| `dense-8x1024` | 138.3 | 300.9 (0.46) | 186.3 (0.74) | 149.3 (0.95) | 28.1 | 443.1 (0.06) | 46.9 (0.60) | 41.9 (0.70) |

- **PyTorch computes 2.5 to 5 times as fast on the CPU**, process for process: its kernels are native code. That decides most of these rows, before any distribution.
- **What a second process gains is alike** on the convolutional networks: 1.5 to 1.9 times on one thread in both, divided or in rounds. GradWeaver's divided batches gain more than DistributedDataParallel at four threads (1.19 and 1.46 against 0.72 and 1.30), partly because its longer steps hide the exchange.
- **Small networks gain nothing from dividing**, in either; PyTorch's local SGD gains 1.3 to 1.7 times on `mnist`, GradWeaver's rounds lose (0.61), where over the test link to a worker thread they gained 1.56 times (step 8): a round's averaging reads 400 KB of weights from the other instance and sends their mean back, messages of the size that Windows' TCP over localhost stalls on ([above](#measured-over-a-test-link)); not yet measured elsewhere.
- **Large weights do not divide**: `dense-8x1024`'s 34 MB of gradients a step make both slower than one process, DistributedDataParallel on gloo under Windows 16 times.
- **Sections in parts**, after step 15's fixes, keep more of one process's speed than GPipe on every network (0.79 to 1.05 against 0.58 to 0.70), but neither gains on this computer: the networks are small, and parts make products smaller.

## Where the code goes

- `src/model/distribution/`: measuring (`speed.js`, `links.js`), `shares.js`, `router.js` (predictions), `report.js`; `sections/`: `cut.js`, `costs.js`, `partition.js`, `pipeline.js`, and `store.js` (a variable store over several resources). `shares.js`, `costs.js` and `partition.js` are functions of plain data.
- The runner keeps its shape: beside `Single` and `Parallel` come `Balanced` and `Sections`, with the same surface.
- `src/model/remote/` and `src/backend/remote/`: the protocol. `src/data/`: numbered samples, who holds what, the cache on the other side.
- `src/core/compiler/autodiff.js`: which forward op a backward op comes from.

## Risks

- **Most small models gain nothing from a network** if they exchange gradients at every step, as the table shows. Rounds help, but train differently; where neither pays, the balancer has to say so.
- **Work per op is a rough measure of time.** Caches, fusion and drivers matter. Hence the correction by measured times, and `layers` to overrule it.
- **Keeping values for the backward pass** stops some fusion at the border between a section's steps. Step 11 measures what that costs.
- **More trust:** named loaders and caches widen what another machine can ask for. Limits come first (step 4), and who may connect stays the application's decision.
- **Size:** step 11 is the largest single change here; it touches the build, autodiff and the runner.

## Not in this plan

- Replicas of sections (several machines per section), and splitting one layer's matrices over machines.
- Updates with out-of-date weights: faster pipelines, but results that depend on timing.
- Discovering machines, encryption and access control: the application's.
- Data that exists on only one machine and may not leave it.
- Recomputing values in the backward pass to save memory: useful later, as one more choice for the partitioner.

## Decisions

Confirmed by the owner on 2026-12-10:

1. **Opt-in:** without `distribution`, nothing changes, because shares by speed are not repeatable from a seed.
2. **The names** `"replicas"` and `"sections"`.
3. **The primary may move** to a faster machine under `distribution: "replicas"`, with a copy of the weights after every epoch. Without it, a slow laptop with a fast desktop always pays for gradients and weights.
4. **`cacheMemory.remote`** is one budget per other machine, rather than budgets by resource id, in line with the cache plan's first decision. A single size then also allocates on other machines.
5. **Replicas before sections:** they need less, and sections reuse their measuring, protocol and limits.

From the use cases, the same day:

6. **A free machine takes the next job** in prediction and evaluation, rather than each job being given to a machine in advance.
7. **Rounds (`syncEvery`) moved up** from the last steps, since small models on fast machines gain nothing without them.
8. **Packed weights on the GPU joined this plan**, as the precondition of use case B.
