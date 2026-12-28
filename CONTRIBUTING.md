# Contributing

How to build GradWeaver from source, and run its tests and tools.

- **The rules and the map:** [AGENTS.md](AGENTS.md), written for coding agents and as useful to people: how the code is organized, and what it keeps (bit-for-bit results on the CPU, every op in every dtype, the files to update together).
- **How each part is built:** [docs/architecture/](docs/architecture/).
- **The designs**, with what was measured to decide them: [docs/plans/](docs/plans/), the finished ones in [docs/plans/done/](docs/plans/done/).
- **The public API's specification:** [src/index.d.ts](src/index.d.ts) and [src/types/](src/types/).
- **Branches:** new features and fixes go to `dev`. `main` changes only when `dev`, having passed its checks, is merged into it.

## What to install first

Node.js 24 or later and git; optionally Python 3.10 or later, for the comparisons with PyTorch and Keras.

| Platform | Install by hand |
|---|---|
| Windows | `winget install --exact --id OpenJS.NodeJS.LTS` and `winget install --exact --id Git.Git`; optionally `winget install --exact --id Python.Python.3.13`. Then open a new terminal |
| macOS | [Homebrew](https://brew.sh), then `brew install node git`; optionally `brew install python` (macOS's own `python3` is too old) |
| Linux | git, and optionally Python, from the distribution: `sudo apt-get install -y git python3 python3-venv` on Debian and Ubuntu (`npm run dependency -- --check` names the packages elsewhere). Node.js 24 through [nvm](https://github.com/nvm-sh/nvm), `nvm install 24`, since distributions mostly have an older one |
| WSL | As on Linux, inside WSL, with WSL's own Node.js (not Windows'). WSL has no hardware Vulkan: WebGPU in Node.js runs on Mesa's software driver, lavapipe, which `npm run dependency -- --gpu --system` installs |

## Build

```sh
git clone https://github.com/henrikszucs/grad-weaver.git
cd grad-weaver
npm install                     # the dev tools only: rollup, uglify-js, eslint, playwright, webgpu
npm run dependency -- --check   # what this machine has, what it lacks, and which tests it can run
npm run build                   # src/ into dist/ (the library's builds), and the website into dist/website/
```

The built library, `dist/`, is committed, so a fresh clone works without a build. Rebuild it with every change to `src/` or `docs/website/`, and commit it with the change: CI fails where a rebuild differs from it.

## What the tests and tools use

`npm run dependency` checks and gets the rest, on Windows, macOS, Linux and WSL. All of it is optional: a test whose part is missing skips itself. It gets only what is missing, so running it again is cheap. For what needs an administrator (system libraries, a Vulkan driver, Python, Bun, Deno) it prints the command, and `--system` runs it, each command shown first.

```sh
npm run dependency                              # everything: npm packages, Playwright's browsers, Python environments, datasets
npm run dependency -- --check                   # only says what is there and what each test category would skip (--strict: fail on anything missing)
npm run dependency -- --for browser             # what one test category needs (npm test -- --list names them)
npm run dependency -- --system                  # also runs the commands that need root or an installer
npm run dependency -- --browsers                # one part: --tools, --packages, --browsers, --gpu, --python, --datasets, --runtimes
npm run dependency -- --datasets                # the datasets, into datasets/downloads/ (about 370 MB the first time)
npm run dependency -- mnist iris                # only these datasets
npm run dependency -- --python                  # the Python environments with PyTorch and TensorFlow, in .venvs/
npm run dependency -- pytorch                   # only this framework's environment (pytorch, tensorflow)
npm run dependency -- --python --cpu            # their CPU builds, also where there is an NVIDIA GPU (about 900 MB, not 6.5 GB)
npm run dependency -- --python-path python3.12  # the environments made with this Python
```

The datasets are twelve well-known ones (MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, Iris, the Palmer penguins and others), listed with their sources and licenses in [datasets/README.md](datasets/README.md). The tests, the benchmarks and the examples use them; the npm package does not include them.

## Tests

```sh
npm test                                     # the development set: tests/unit/ and tests/conformance/, Node only (about 30 s)
npm test -- --list                           # the test categories: what each holds and needs
npm test unit/layers                         # categories, or folders or files below tests/
npm run test:changed                         # what the changes since the last commit can have touched
npm run test:all                             # every category, after a build: what CI runs
npm run test:wasm                            # every category again, with "wasm" as the CPU backend
node --test tests/unit/ops/kernels.test.js   # one test file (nothing is built)
npm test -- --test-name-pattern="matmul"     # the tests whose names match
npm run lint                                 # the code style; npm run lint -- --fix fixes what it can
```

The tests are sorted by what they need, a folder of `tests/` each ([tests/categories.js](tests/categories.js)). A test whose need is missing skips itself: the GPU tests without a GPU, the browser tests without the browsers, the PyTorch tests without PyTorch, the dataset tests without the datasets. CI sets `GRADWEAVER_STRICT=1`, under which a missing browser or PyTorch fails instead. More: [docs/architecture/testing-and-tools.md](docs/architecture/testing-and-tools.md).

## Other commands

```sh
npm run bench          # training speed of each backend on fixed networks (tests/bench/README.md)
npm run bench:compare  # the same networks in GradWeaver, PyTorch, TensorFlow and TensorFlow.js
npm run features       # rewrites the tables of docs/architecture/backend-features.md: what each backend runs
npm run website        # serves the website (docs/website/) at https://localhost:8443/
npm run uninstall      # removes every file git does not track (node_modules, datasets, .venvs); lists them and asks first
```

## Before a change is merged

- `npm run lint` and `npm test` pass, and `npm run test:all` where a change touches more than the CPU.
- `dist/` is rebuilt and committed with it.
- The code keeps the style: double quotes and four spaces (`npm run lint` checks both), and files of at most 250 lines.
- The documents that go with it are updated: AGENTS.md's [What to update together](AGENTS.md#what-to-update-together).
