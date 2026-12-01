# Benchmarks

How fast GradWeaver trains, on its own and against PyTorch, TensorFlow and TensorFlow.js. `npm test` does not run these: they take minutes, and their numbers depend on the machine.

| Script | What it measures |
| --- | --- |
| `train.mjs` (`npm run bench`) | GradWeaver's training speed on every backend this machine has |
| `compare.mjs` (`npm run bench:compare`) | the same models trained in GradWeaver, PyTorch, TensorFlow and TensorFlow.js |
| `kernels.mjs` | the GPU time of single kernels, at the shapes of `cifar10-cnn` |

## The benchmarks

`workloads.mjs` defines them, as data, so that every framework builds the same model. They stay as they are, so that timings can be compared over time; a new benchmark is added, not changed.

| Benchmark | Model | Batch |
| --- | --- | --- |
| `mnist`, `fashion-mnist` | Dense 784 → 128 (relu) → 10 | 128 |
| `mnist-cnn` | two 3 × 3 convolutions (32, 64 filters, relu, each with 2 × 2 max pooling), Dense 64 → 10 | 128 |
| `cifar10`, `cifar100` | Dense 3072 → 512 → 256 (relu) → 10 or 100 | 128 |
| `cifar10-cnn` | three 3 × 3 convolutions (32, 64, 64 filters), Dense 64 → 10 | 128 |
| `california-housing` | Dense 8 → 64 → 64 → 1, mean squared error | 64 |
| `shakespeare` | the [Shakespeare tutorial](../../examples/nlp/shakespeare/)'s Transformer: 64 characters, width 64, 2 blocks of causal attention (4 heads), AdamW | 64 |

The others train with Adam (learning rate 0.001) and softmax cross-entropy.

## A fair comparison

`compare.mjs` writes each benchmark's samples into a temporary folder and runs every framework in a process of its own on them:

- **The same model**: the same layers and GradWeaver's initializers:
  - He-normal Dense and convolution kernels, untruncated
  - Glorot for each attention projection, as a matrix of its own
  - embeddings uniform in [-0.05, 0.05]
  - zero biases

  Also its epsilons and optimizer settings, and its targets: one-hot rows for classes, class numbers for the Transformer's characters.
- **The same arithmetic**: float32 everywhere; on an NVIDIA GPU, TF32 is turned off.
- **The same work**: the same samples, batch size and number of steps (default 100).
- **The same timing**: the first 10 steps compile and are not timed. Then the other steps are timed, `--runs` times over (default 3), and the median counts. Each timed pass ends once the device has finished.
- **Each framework as it is usually used**:
  - PyTorch runs eagerly (no `torch.compile`), with `cudnn.benchmark` on, as training scripts with fixed shapes usually set it. Each pass gathers its shuffled samples into pinned memory, allocated once before the timing, and each batch goes to the GPU without waiting, as a `DataLoader` with `pin_memory` does.
  - Keras (TensorFlow) trains with `model.fit()`, without XLA (`jit_compile=False`), as PyTorch runs eagerly.
  - TensorFlow.js trains with `model.fit()`.
  - GradWeaver trains with `model.fit()` on a `Dataset`, from `dist/`.
- **The CPU with one thread too**: GradWeaver's `"js"` backend and TensorFlow.js's CPU backend run on one thread. PyTorch and TensorFlow run once with all their threads and once with one. TensorFlow's one-thread run gets a process of its own, because its threads cannot change once it has started.

A GPU is compared with GPUs, the CPU with CPUs. The `×` column is a framework's speed against GradWeaver's on the same kind of device: 2.00 means twice as fast as GradWeaver, 0.50 half as fast. The accuracy column shows that every framework really trained the same model.

Not measured:

- **TensorFlow.js on the Transformer**: its Layers API has no MultiHeadAttention.
- **TensorFlow.js's CPU backend on the convolutional networks**: it takes over a minute per step of `cifar10-cnn`.

## Setting up the other frameworks

They are not dependencies of GradWeaver, and all are optional: `compare.mjs` looks for each at its start, measures those it finds, and skips the others with a line that says what is missing.

**PyTorch and TensorFlow** run in Python, each in an environment of its own in `.venvs/` (in the repository, ignored by git), since their CUDA builds bring CUDA libraries of different versions at the same paths. Where there is a Python 3, `npm run dependency -- --python` makes them, and installs what is still missing when run again. Where `nvidia-smi` finds an NVIDIA GPU, they get the CUDA builds: PyTorch's (replacing a CPU build), and TensorFlow's CUDA libraries on Linux and WSL (TensorFlow has no GPU on native Windows since version 2.11). That is about 6.5 GB to download; `npm run dependency -- --python --cpu` installs the CPU builds instead (about 900 MB).

Where a framework has no build for the Python yet, pip says so and installs the other; `npm run dependency -- tensorflow --python-path <path>` makes its environment again with another Python (for example `python3.12`). `npm run dependency -- --python --check` shows what the environments have. The comparison uses them, or else the first of `python3` and `python` that has the framework and NumPy; to use a Python of your own, set `GRADWEAVER_PYTHON` to it.

**TensorFlow.js** is installed next to GradWeaver's own packages, without changing `package.json`. Its WebGPU backend runs in Node through the `webgpu` package, as GradWeaver's does. Its Layers API has no MultiHeadAttention, so it does not run `shakespeare`.

```sh
npm install --no-save @tensorflow/tfjs @tensorflow/tfjs-backend-webgpu
```

## Running

```sh
npm run bench:compare                                     # every benchmark, framework and device
npm run bench:compare -- mnist shakespeare                # only these benchmarks
npm run bench:compare -- --devices gpu                    # only GPUs (gpu, cpu)
npm run bench:compare -- --frameworks gradweaver,pytorch  # only these (gradweaver, pytorch, tensorflow, tfjs)
npm run bench:compare -- --steps 200 --runs 5             # more steps, more timed passes
npm run bench:compare -- --threads 8                      # GradWeaver's "js" backend on 8 threads (default 1)
npm run bench:compare -- --json results.json              # also writes the results
npm run bench:compare -- --baseline baselines/<file>      # shows each result's change since that file
```

The CPU is slow for the larger models: single-threaded JavaScript (GradWeaver's `"js"` backend and TensorFlow.js's CPU backend) takes seconds per step of `cifar10-cnn`. So measure the CPU with fewer steps, for example `--devices cpu --steps 30 --runs 1`.

## Baselines

`baselines/` holds results of `compare.mjs` on the machine GradWeaver is developed on, under Windows and in WSL. They are the reference that later work is measured against. To see how much a change gained, measure GradWeaver alone against the baseline of the system you are on:

```sh
npm run bench:compare -- --devices gpu --runs 5 --frameworks gradweaver --baseline tests/bench/baselines/2026-11-30-gpu.json
npm run bench:compare -- --devices cpu --steps 30 --runs 1 --frameworks gradweaver --baseline tests/bench/baselines/2026-11-30-wsl-cpu-blocks.json
npm run bench:compare -- --devices cpu --steps 30 --runs 1 --frameworks gradweaver --baseline tests/bench/baselines/2026-11-30-wsl-cpu-wasm-products.json
npm run bench:compare -- --devices cpu --steps 30 --runs 1 --frameworks gradweaver --threads 8 --baseline tests/bench/baselines/2026-11-30-wsl-cpu-8-threads.json
```

**The machine:**
- Windows 11, Intel Core i7-12700KF (12 cores, 20 threads), NVIDIA GeForce RTX 3090 (driver 621.01)
- WebGPU through Dawn on D3D12 (the `webgpu` package 0.6.2), Node 26.13

**The libraries:** GradWeaver at commit `b28ed13`, PyTorch 2.14.1 (CUDA 13.0), TensorFlow 2.22.0-rc1 with Keras 3.16, TensorFlow.js 4.22.0.

### On the GPU, 2026-11-30

`2026-11-30-gpu.json`, from `--devices gpu --runs 5`: 100 steps, the median of 5 timed passes. Milliseconds per training step; in brackets, the speed against GradWeaver's.

| Benchmark | GradWeaver | PyTorch (CUDA) | TensorFlow.js (WebGPU) |
| --- | ---: | ---: | ---: |
| `mnist` | 0.59 | 1.09 (0.54×) | 4.95 (0.12×) |
| `mnist-cnn` | 1.01 | 1.42 (0.71×) | 39.0 (0.03×) |
| `fashion-mnist` | 0.56 | 1.23 (0.45×) | 4.77 (0.12×) |
| `cifar10` | 1.08 | 1.49 (0.72×) | 6.27 (0.17×) |
| `cifar10-cnn` | 1.71 | 1.92 (0.89×) | 53.5 (0.03×) |
| `cifar100` | 1.11 | 1.30 (0.85×) | 6.29 (0.18×) |
| `california-housing` | 0.38 | 1.43 (0.26×) | 5.96 (0.06×) |
| `shakespeare` | 2.71 | 4.04 (0.67×) | — |

These models are small. A step's arithmetic takes a fraction of a millisecond on this GPU, so what counts is each framework's cost per operation: eager PyTorch launches every operation from Python, while GradWeaver runs a compiled step. Large models, where the GPU's arithmetic decides, are not among the benchmarks yet. There, PyTorch's cuBLAS and cuDNN would likely lead. TensorFlow.js on the same WebGPU is 6 to 39 times slower than GradWeaver.

### On the CPU, 2026-11-30

`2026-11-30-cpu.json`, from `--devices cpu --steps 30 --runs 1`: 30 steps, one timed pass. Milliseconds per training step.

| Benchmark | GradWeaver (1 thread) | PyTorch (12 threads) | PyTorch (1 thread) | TensorFlow (20 threads) | TensorFlow (1 thread) | TensorFlow.js (1 thread) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 27.1 | 0.77 | 1.09 | 3.19 | 3.03 | 59.5 |
| `mnist-cnn` | 1,591 | 15.8 | 62.9 | 10.1 | 29.4 | — |
| `fashion-mnist` | 26.3 | 0.64 | 1.00 | 3.16 | 3.05 | 59.1 |
| `cifar10` | 409 | 4.69 | 11.2 | 7.66 | 14.0 | 949 |
| `cifar10-cnn` | 3,687 | 24.5 | 88.3 | 14.4 | 51.1 | — |
| `cifar100` | 420 | 4.35 | 11.3 | 7.95 | 14.2 | 971 |
| `california-housing` | 1.35 | 0.49 | 0.46 | 2.35 | 2.33 | 3.26 |
| `shakespeare` | 1,845 | 17.0 | 54.4 | 22.3 | 54.4 | — |

GradWeaver's CPU backend is single-threaded JavaScript. It is 25 to 42 times slower than PyTorch on one thread, whose kernels are vectorized native code, except on `california-housing`, the smallest model, where it is 3 times slower. It is 2.2 to 2.4 times as fast as TensorFlow.js's CPU backend, also single-threaded JavaScript.

### In WSL, 2026-11-30

The same machine in WSL 2 (Debian 13, Linux 6.18), where PyTorch and TensorFlow both train on CUDA (TensorFlow has no GPU on native Windows), and GradWeaver has no GPU: WSL has no Vulkan driver, which Dawn needs. GradWeaver at commit `9b21d93`, Node 26.13; PyTorch 2.14.1 (CUDA 13.0), and TensorFlow 2.22.0-rc1 with its CUDA 12 libraries and Keras 3.16, on Python 3.14, as `npm run python` (now `npm run dependency -- --python`) installed them. TensorFlow.js was not installed.

`2026-11-30-wsl-gpu.json`, from `--devices gpu --runs 5`: 100 steps, the median of 5 timed passes. Milliseconds per training step; in brackets, PyTorch's change since Windows. GradWeaver's column is from Windows (`2026-11-30-gpu.json`).

| Benchmark | GradWeaver (WebGPU, Windows) | PyTorch (CUDA) | TensorFlow (CUDA) |
| --- | ---: | ---: | ---: |
| `mnist` | 0.59 | 1.10 (+1%) | 3.51 |
| `mnist-cnn` | 1.01 | 1.74 (+23%) | 4.89 |
| `fashion-mnist` | 0.56 | 1.22 (-1%) | 3.71 |
| `cifar10` | 1.08 | 1.45 (-2%) | 5.09 |
| `cifar10-cnn` | 1.71 | 2.40 (+25%) | 6.38 |
| `cifar100` | 1.11 | 1.48 (+14%) | 5.15 |
| `california-housing` | 0.38 | 1.23 (-15%) | 3.68 |
| `shakespeare` | 2.71 | 4.21 (+4%) | 18.7 |

PyTorch is within 4% of its speed on Windows on four models, 14 to 25% slower on `cifar100` and the convolutional networks, and 15% faster on `california-housing`. TensorFlow takes 2.7 to 4.4 times as long per step as PyTorch. GradWeaver on WebGPU under Windows stays the fastest on every benchmark.

`2026-11-30-wsl-cpu.json`, from `--devices cpu --steps 30 --runs 1`: 30 steps, one timed pass, measured in two parts (`mnist-cnn`, `cifar10-cnn` and `shakespeare`, then the others) that the file joins. Milliseconds per training step; in brackets, GradWeaver's change since Windows.

| Benchmark | GradWeaver (1 thread) | PyTorch (10 threads) | PyTorch (1 thread) | TensorFlow (20 threads) | TensorFlow (1 thread) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 28.5 (+5%) | 0.67 | 1.10 | 3.83 | 3.55 |
| `mnist-cnn` | 1,658 (+4%) | 17.1 | 58.8 | 12.8 | 32.4 |
| `fashion-mnist` | 27.0 (+3%) | 0.62 | 0.94 | 3.81 | 4.70 |
| `cifar10` | 424 (+4%) | 5.80 | 12.4 | 9.84 | 15.5 |
| `cifar10-cnn` | 3,754 (+2%) | 26.2 | 77.3 | 18.3 | 54.1 |
| `cifar100` | 431 (+3%) | 6.19 | 12.2 | 10.4 | 15.4 |
| `california-housing` | 1.41 (+4%) | 0.73 | 0.36 | 2.85 | 2.57 |
| `shakespeare` | 1,898 (+3%) | 16.4 | 52.8 | 38.2 | 56.6 |

GradWeaver's CPU backend is 2 to 5% slower than on Windows on every benchmark. It is 26 to 49 times slower than PyTorch on one thread, and 4 times on `california-housing`. PyTorch takes 10 threads by default here, 12 on Windows.

### In WSL, after the register blocks, 2026-11-30

`2026-11-30-wsl-cpu-blocks.json`, from `--devices cpu --frameworks gradweaver --steps 30 --runs 1`: GradWeaver alone, at commit `3fccc5b`, whose `"js"` kernels sum blocks of 4 by 4 results in local variables (still single-threaded JavaScript, still the interpreter's results bit for bit). The same machine and settings as `2026-11-30-wsl-cpu.json`, whose PyTorch column is repeated here. Milliseconds per training step.

| Benchmark | GradWeaver before | GradWeaver after | Speed | PyTorch (1 thread) |
| --- | ---: | ---: | ---: | ---: |
| `mnist` | 28.5 | 11.2 | 2.5× | 1.10 |
| `mnist-cnn` | 1,658 | 766 | 2.2× | 58.8 |
| `fashion-mnist` | 27.0 | 11.5 | 2.3× | 0.94 |
| `cifar10` | 424 | 202 | 2.1× | 12.4 |
| `cifar10-cnn` | 3,754 | 1,345 | 2.8× | 77.3 |
| `cifar100` | 431 | 199 | 2.2× | 12.2 |
| `california-housing` | 1.41 | 0.68 | 2.1× | 0.36 |
| `shakespeare` | 1,898 | 861 | 2.2× | 52.8 |

Every benchmark reaches the same accuracy (or error) as before. GradWeaver's products and convolutions now run at 5.2 to 5.7 GFLOP/s, about what scalar JavaScript reaches; it is 10 to 17 times slower than PyTorch on one thread, and 2 times on `california-housing`. Faster CPU training needs vector instructions, which the planned `"wasm"` backend brings ([its plan](../../docs/plans/done/2026-11-30-webassembly-backend.md)), and threads, which came next (below).

### In WSL, on 8 threads, 2026-11-30

`2026-11-30-wsl-cpu-8-threads.json`, from `--devices cpu --frameworks gradweaver --steps 30 --runs 1 --threads 8`: GradWeaver alone, at commit `33ad48d`, its `"js"` backend on 8 threads (the resource option `threads`). The same machine and settings as the baselines above; the 1-thread column is `2026-11-30-wsl-cpu-blocks.json`, and PyTorch's are from `2026-11-30-wsl-cpu.json`. Milliseconds per training step.

| Benchmark | GradWeaver, 1 thread | GradWeaver, 8 threads | Speed | PyTorch (1 thread) | PyTorch (10 threads) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 11.2 | 3.90 | 2.9× | 1.10 | 0.67 |
| `mnist-cnn` | 766 | 204 | 3.7× | 58.8 | 17.1 |
| `fashion-mnist` | 11.5 | 4.12 | 2.8× | 0.94 | 0.62 |
| `cifar10` | 202 | 51.5 | 3.9× | 12.4 | 5.80 |
| `cifar10-cnn` | 1,345 | 330 | 4.1× | 77.3 | 26.2 |
| `cifar100` | 199 | 52.3 | 3.8× | 12.2 | 6.19 |
| `california-housing` | 0.68 | 0.76 | 0.9× | 0.36 | 0.73 |
| `shakespeare` | 861 | 484 | 1.8× | 52.8 | 16.4 |

Every benchmark reaches the same result as on one thread. The threads share the products and convolutions; the rest of a step (attention, normalization, pooling, the optimizer's update) is not shared yet, which is why `shakespeare` gains least, and `california-housing`'s products are below the 2^20 multiply-adds that threads take. On 8 threads GradWeaver is 3.5 to 4.3 times slower than PyTorch on one thread on the Dense and convolutional networks (9 times on `shakespeare`), and 6 to 13 times slower than PyTorch on its 10 threads.

### In WSL, on 8 threads, every kernel shared, 2026-11-30

`2026-11-30-wsl-cpu-8-threads-all.json`, from the same command as the baseline above: the reductions, max pooling's gradient and normalization now share the slices of their first axis among the threads (a reduction of leading axes only, its columns), and attention and its gradient their heads. Milliseconds per training step.

| Benchmark | GradWeaver, 1 thread | 8 threads, products and convolutions | 8 threads, every kernel | Speed | Against 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 11.2 | 3.90 | 4.39 | 0.9× | 2.6× |
| `mnist-cnn` | 766 | 204 | 130 | 1.6× | 5.9× |
| `fashion-mnist` | 11.5 | 4.12 | 4.14 | 1.0× | 2.8× |
| `cifar10` | 202 | 51.5 | 51.6 | 1.0× | 3.9× |
| `cifar10-cnn` | 1,345 | 330 | 221 | 1.5× | 6.1× |
| `cifar100` | 199 | 52.3 | 52.4 | 1.0× | 3.8× |
| `california-housing` | 0.68 | 0.76 | 0.95 | 0.8× | 0.7× |
| `shakespeare` | 861 | 484 | 246 | 2.0× | 3.5× |

Every benchmark reaches the same result as before. `shakespeare` gains most (attention's gradient went from 157 to 27 ms of its step, attention from 71 to 14, `normalizeGrad` from 44 to 16), then the convolutional networks (max pooling's gradient from 69 to 7.5 ms, its forward from 31 to 4.6). The Dense networks have no work above the threads' threshold in these kernels; `mnist` and `california-housing` measured alone, 3 runs each, take 3.8 to 4.1 and 0.69 to 0.74 ms before and after this change alike, so their numbers here are the noise of a single run. What is left on the CPU is the products and convolutions themselves.

### In WSL, the "wasm" backend's products, 2026-11-30

`2026-11-30-wsl-cpu-wasm-products.json`, from `--devices cpu --steps 30 --runs 1 --frameworks gradweaver`: GradWeaver alone, on both CPU backends, one thread each (`compare.mjs` runs every CPU backend, and its "×" is against `"wasm"`, the faster). `"wasm"` has its matrix products in WebAssembly SIMD (phase 2 of [its plan](../../docs/plans/done/2026-11-30-webassembly-backend.md)) and runs every other op on the `"js"` kernels. The same machine and settings as the baselines above; PyTorch's column is from `2026-11-30-wsl-cpu.json`. Milliseconds per training step.

| Benchmark | `"js"` | `"wasm"` | Speed | PyTorch (1 thread) |
| --- | ---: | ---: | ---: | ---: |
| `mnist` | 11.4 | 5.54 | 2.1× | 1.10 |
| `mnist-cnn` | 706 | 700 | 1.0× | 58.8 |
| `fashion-mnist` | 11.2 | 5.89 | 1.9× | 0.94 |
| `cifar10` | 193 | 95.2 | 2.0× | 12.4 |
| `cifar10-cnn` | 1,231 | 1,224 | 1.0× | 77.3 |
| `cifar100` | 194 | 93.4 | 2.1× | 12.2 |
| `california-housing` | 0.68 | 0.63 | 1.1× | 0.36 |
| `shakespeare` | 859 | 610 | 1.4× | 52.8 |

Both backends reach the same result on every benchmark: `"wasm"` gives the interpreter's results bit for bit, as `"js"` does. The Dense networks train twice as fast; the convolutional networks do not change until the convolutions come to WebAssembly (phase 3), and `shakespeare` gains from its projections only. On one thread, `"wasm"` is 5 to 8 times slower than PyTorch on the Dense networks.

### In WSL, the "wasm" backend's convolutions, 2026-11-30

`2026-11-30-wsl-cpu-wasm-conv.json`, from the same command as the baseline above: `"wasm"` now also has its convolutions in WebAssembly SIMD (phase 3 of [its plan](../../docs/plans/done/2026-11-30-webassembly-backend.md)). Milliseconds per training step.

| Benchmark | `"js"` | `"wasm"`, products | `"wasm"`, and convolutions | Against `"js"` | PyTorch (1 thread) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 11.0 | 5.54 | 5.45 | 2.0× | 1.10 |
| `mnist-cnn` | 703 | 700 | 329 | 2.1× | 58.8 |
| `fashion-mnist` | 10.9 | 5.89 | 5.37 | 2.0× | 0.94 |
| `cifar10` | 192 | 95.2 | 92.4 | 2.1× | 12.4 |
| `cifar10-cnn` | 1,231 | 1,224 | 604 | 2.0× | 77.3 |
| `cifar100` | 196 | 93.4 | 94.1 | 2.1× | 12.2 |
| `california-housing` | 0.67 | 0.63 | 0.63 | 1.1× | 0.36 |
| `shakespeare` | 877 | 610 | 621 | 1.4× | 52.8 |

Both backends reach the same result on every benchmark. On one thread, `"wasm"` now trains every network but `shakespeare` and `california-housing` about twice as fast as `"js"`; it is 5 to 8 times slower than PyTorch on one thread on them. What `shakespeare` spends most of its step on (attention, normalization) runs on the `"js"` kernels still (phase 5).

### In WSL, the "wasm" backend on 8 threads, 2026-11-30

`2026-11-30-wsl-cpu-wasm-8-threads.json`, from `--devices cpu --steps 30 --runs 1 --frameworks gradweaver --threads 8`: GradWeaver alone, both CPU backends on 8 threads. `"wasm"`'s products and convolutions are jobs that the threads share now (phase 4 of [its plan](../../docs/plans/done/2026-11-30-webassembly-backend.md)); its other ops run on the `"js"` kernels, which share theirs. The 1-thread column is `2026-11-30-wsl-cpu-wasm-conv.json`; PyTorch's are from `2026-11-30-wsl-cpu.json`. Milliseconds per training step.

| Benchmark | `"wasm"`, 1 thread | `"js"`, 8 threads | `"wasm"`, 8 threads | Against `"js"` | PyTorch (1 thread) | PyTorch (10 threads) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 5.45 | 3.82 | 2.97 | 1.3× | 1.10 | 0.67 |
| `mnist-cnn` | 329 | 121 | 66.9 | 1.8× | 58.8 | 17.1 |
| `fashion-mnist` | 5.37 | 3.88 | 3.00 | 1.3× | 0.94 | 0.62 |
| `cifar10` | 92.4 | 50.4 | 35.9 | 1.4× | 12.4 | 5.80 |
| `cifar10-cnn` | 604 | 218 | 115 | 1.9× | 77.3 | 26.2 |
| `cifar100` | 94.1 | 51.6 | 37.0 | 1.4× | 12.2 | 6.19 |
| `california-housing` | 0.63 | 0.69 | 0.54 | 1.3× | 0.36 | 0.73 |
| `shakespeare` | 621 | 236 | 211 | 1.1× | 52.8 | 16.4 |

Both backends reach the same result on every benchmark, as on one thread. On 8 threads, `"wasm"` trains the convolutional networks 4.9 and 5.2 times as fast as on one, `mnist-cnn` in 66.9 ms against PyTorch's 58.8 on one thread. It is 3.9 to 6.2 times slower than PyTorch on its 10 threads on the Dense and convolutional networks, and 13 times on `shakespeare`, whose attention and normalization run on the `"js"` kernels (phase 5); on `california-housing`, where PyTorch's threads cost more than they gain, it is faster.

### In WSL, the "wasm" backend's attention, and element-wise code on the threads, 2026-11-30

`2026-11-30-wsl-cpu-wasm-attention-8-threads.json` and `2026-11-30-wsl-cpu-wasm-attention.json`, from the commands of the two baselines above: attention in WebAssembly, and fused element-wise code shared among the threads (two steps of phase 5 of [the plan](../../docs/plans/done/2026-11-30-webassembly-backend.md)). The machine was busier than for the baselines above: on one thread, `"js"`, whose code did not change, measured up to 27% slower than in them (`mnist` 14.0 ms per step against 11.0), so compare the backends within a file rather than across files. Milliseconds per training step on 8 threads.

| Benchmark | `"js"`, 8 threads | `"wasm"`, before | `"wasm"`, after | Against `"js"` | PyTorch (10 threads) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 3.83 | 2.97 | 2.61 | 1.5× | 0.67 |
| `mnist-cnn` | 125 | 66.9 | 63.0 | 2.0× | 17.1 |
| `fashion-mnist` | 4.19 | 3.00 | 2.54 | 1.6× | 0.62 |
| `cifar10` | 54.2 | 35.9 | 22.0 | 2.5× | 5.80 |
| `cifar10-cnn` | 240 | 115 | 113 | 2.1× | 26.2 |
| `cifar100` | 53.6 | 37.0 | 23.8 | 2.3× | 6.19 |
| `california-housing` | 0.68 | 0.54 | 0.57 | 1.2× | 0.73 |
| `shakespeare` | 175 | 211 | 110 | 1.6× | 16.4 |

Both backends reach the same result on every benchmark. On one thread, `shakespeare` trains in 488 ms per step on `"wasm"` (618 before; 912 on `"js"`). The threads now share the optimizer's update and the other fused element-wise work, which `cifar10` and `cifar100` gain most from (their first layer's weights are 3072 by 512) and `"js"`'s `shakespeare` too (236 to 175 ms). On 8 threads, `"wasm"` is 3.7 to 4.3 times slower than PyTorch on 10 threads on the Dense and convolutional networks, and 6.7 times on `shakespeare`.

### In WSL, the "wasm" backend's normalization, 2026-12-01

`shakespeare` alone, from `--devices cpu --frameworks gradweaver --steps 30 --runs 3` with `--threads 1` and `--threads 8`: normalization (`variance`, `normalize`, `normalizeGrad`) in WebAssembly SIMD (step 3 of phase 5 of [the plan](../../docs/plans/done/2026-11-30-webassembly-backend.md)), against the commit before, measured one after the other in one session. No other benchmark has a normalization layer, so no baseline file was made. The machine was busier than for the baselines above (`"wasm"` before this change: 896 ms per step on one thread, against 488 in `2026-11-30-wsl-cpu-wasm-attention.json`), so compare within the table. Milliseconds per training step.

| Threads | `"js"` | `"wasm"`, before | `"wasm"`, after |
| --- | ---: | ---: | ---: |
| 1 | 1,733 | 896 | 745 |
| 8 | 695 | 364 | 331 |

Every run reaches the same accuracy (26.3%). `"js"` did not change; its two runs differed by 0.2% on one thread and 6% on eight.

### On Windows, the "wasm" backend's pooling and reductions, 2026-12-01

The benchmarks whose datasets are downloaded on Windows (CIFAR-10 and CIFAR-100 are not), from `--devices cpu --frameworks gradweaver --steps 30 --runs 1` with `--threads 1` and `--threads 8`, Node 24.17: pooling and the reductions in WebAssembly SIMD (step 4 of phase 5 of [the plan](../../docs/plans/done/2026-11-30-webassembly-backend.md)), against the commit before (`dc88a98`, its committed bundle), one after the other. No baseline file was made: the machine was busy, and `"js"`, whose code did not change, measured up to 83% slower in the second run on one thread (`fashion-mnist` 22.5 to 41.1 ms) and 2 to 12% slower on eight. Milliseconds per training step.

| Benchmark | `"js"`, 1 thread, before / after | `"wasm"`, 1 thread, before | after | `"js"`, 8 threads, before / after | `"wasm"`, 8 threads, before | after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 33.0 / 21.7 | 11.7 | 13.0 | 12.8 / 13.8 | 6.77 | 6.57 |
| `mnist-cnn` | 1,886 / 2,744 | 841 | 504 | 498 / 533 | 216 | 191 |
| `fashion-mnist` | 22.5 / 41.1 | 12.8 | 16.1 | 12.6 / 14.4 | 6.53 | 6.82 |
| `california-housing` | 1.50 / 2.49 | 1.29 | 1.77 | 2.19 / 2.38 | 1.18 | 1.24 |
| `shakespeare` | 1,772 / 1,873 | 766 | 851 | 681 / 697 | 293 | 313 |

Every run reaches the same result. `mnist-cnn`, the one with max pooling, is the change that stands out from the noise: its max pooling and its gradient took 133 ms of its 1,179 on one thread before, and 10 after (profiled kernel by kernel). Profiled the same way on 8 threads, `shakespeare`'s reductions (its bias gradients and the means of rows) take 10.3 ms of its step instead of 21.4.
