// Makes .venvs/, the Python environments for everything that runs in PyTorch or TensorFlow, all of
// it optional: tests/pytorch.test.js (PyTorch and safetensors) and the speed comparison,
// tests/bench/compare.mjs (PyTorch, TensorFlow and NumPy). Each framework has an environment of its
// own, .venvs/pytorch/ and .venvs/tensorflow/: their CUDA builds bring the CUDA libraries of
// different CUDA versions at the same paths (cuDNN, NCCL), so in one environment either would break
// the other. They are found by themselves (python.js), unless GRADWEAVER_PYTHON names another Python.
//
//   npm run python                          makes the environments, and installs what they lack
//   npm run python -- pytorch               only one framework's (pytorch, tensorflow)
//   npm run python -- --cpu                 the CPU builds, also where there is an NVIDIA GPU
//   npm run python -- --python python3.12   makes them with this Python, not python3 or python
//   npm run python -- --check               only says what they have, and what a run would install
//
// Where nvidia-smi finds an NVIDIA GPU, it installs the CUDA builds (PyTorch's, and on Linux and
// WSL TensorFlow's CUDA libraries; about 6.5 GB to download), and otherwise the CPU builds (about
// 900 MB), which are all the tests need. Only what is missing is installed, so a build that is
// there stays, but where there is a GPU, PyTorch's CPU build makes way for its CUDA build. Where a
// framework has no build for the Python, pip says so; --python then makes its environment again.
//
// `npm install` runs it with --install (the "prepare" script of package.json). Then what it
// cannot do (no Python, no connection, no build for this Python) is only a warning, and what
// needs the missing part skips itself. With --install it does nothing in CI, whose workflow runs
// npm run python itself, where GRADWEAVER_PYTHON is set (that Python is used, not .venvs/), and
// before npm pack and npm publish. `npm install --ignore-scripts` skips it.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { venvPython, VENVS } from "./python.js";

const ROOT = path.resolve(import.meta.dirname, "..");
// PyTorch's own indexes of builds, for the CPU and for CUDA 13.0. On macOS, PyPI's build is the one.
const TORCH_INDEX = { "cpu": "https://download.pytorch.org/whl/cpu", "gpu": "https://download.pytorch.org/whl/cu130" };
// Each framework's modules (keras comes with tensorflow), and a script that imports them as the
// tests and the comparison do, and says what it found.
const PARTS = {
    "pytorch": {
        "modules": ["torch", "safetensors", "numpy"],
        "verify": `import importlib.metadata, numpy, safetensors, torch
gpu = torch.cuda.get_device_name(0) if torch.version.cuda and torch.cuda.is_available() else "no GPU it can use"
build = "CUDA %s, %s" % (torch.version.cuda, gpu) if torch.version.cuda else "CPU"
print("PyTorch %s (%s), safetensors %s, NumPy %s" % (torch.__version__, build, importlib.metadata.version("safetensors"), numpy.__version__))`
    },
    "tensorflow": {
        "modules": ["tensorflow", "keras", "numpy"],
        "verify": `import keras, numpy, tensorflow
gpus = tensorflow.config.list_physical_devices("GPU")
build = "CUDA, " + tensorflow.config.experimental.get_device_details(gpus[0]).get("device_name", "a GPU") if gpus else "CPU"
print("TensorFlow %s (%s), Keras %s, NumPy %s" % (tensorflow.__version__, build, keras.__version__, numpy.__version__))`
    }
};
// What an environment holds, by its packages' metadata (nothing is imported): its Python's version,
// which of the modules named after the script are installed ({ module: "package version" }), and
// whether its framework is a CUDA build: torch by its version (+cu130) or its CUDA packages (PyPI's
// Linux build), tensorflow by every package of its "and-cuda" extra being there.
const INSPECT = `import importlib.metadata as metadata, json, re, sys
provided = metadata.packages_distributions()
found = {name: provided[name][0] + " " + metadata.version(provided[name][0]) for name in sys.argv[1:] if name in provided}
def installed(name):
    try:
        return metadata.distribution(name) is not None
    except metadata.PackageNotFoundError:
        return False
def cuda():
    if "torch" in found:
        local = metadata.version("torch").partition("+")[2]
        return local.startswith("cu") if local else any(r.startswith("nvidia-") for r in metadata.requires("torch") or [])
    extra = [re.split(r"[ ;<>=!~(\\[]", r, maxsplit=1)[0] for r in metadata.requires("tensorflow") or [] if re.search(r"extra == .and-cuda.", r)] if "tensorflow" in found else []
    return bool(extra) and all(installed(name) for name in extra)
print(json.dumps({"version": sys.version.split()[0], "found": found, "cuda": cuda()}))`;

const args = process.argv.slice(2);
const options = { "parts": [], "cpu": false, "check": false, "install": false, "python": null };
for (let index = 0; index < args.length; index++) {
    const arg = args[index];
    if (["--cpu", "--check", "--install"].includes(arg)) {
        options[arg.slice(2)] = true;
    } else if (arg === "--python" && args[index + 1]) {
        options.python = args[++index];
    } else if (Object.hasOwn(PARTS, arg)) {
        options.parts.push(arg);
    } else {
        console.error(`Unknown argument ${arg}. The frameworks: ${Object.keys(PARTS).join(", ")}; the options: --cpu, --python <path>, --check.`);
        process.exit(1);
    }
}
const parts = options.parts.length > 0 ? [...new Set(options.parts)] : Object.keys(PARTS);

if (options.install) {
    // npm also runs "prepare" before npm pack and npm publish, and when another project installs
    // GradWeaver from git (then the install was started outside this repository): none needs it.
    const startedIn = path.relative(ROOT, path.resolve(process.env.INIT_CWD ?? ROOT));
    if (["pack", "publish"].includes(process.env.npm_command ?? "") || startedIn.startsWith("..") || path.isAbsolute(startedIn)) {
        process.exit(0);
    }
    if (process.env.CI) {
        console.log("Python environments: left to the workflow in CI (npm run python).");
        process.exit(0);
    }
    if (process.env.GRADWEAVER_PYTHON) {
        console.log(`Python environments: not made, since GRADWEAVER_PYTHON names the Python to use (${process.env.GRADWEAVER_PYTHON}).`);
        process.exit(0);
    }
}

// Ends a run that could not do everything: with --install only a warning, otherwise an error.
function finish(message) {
    if (options.install) {
        console.warn(`Warning: ${message}`);
        process.exit(0);
    }
    console.error(message);
    process.exit(1);
}

// Runs a command without showing its output, which the result holds.
const quiet = (command, commandArgs, env = {}) => spawnSync(command, commandArgs, { "encoding": "utf8", "timeout": 300000, "windowsHide": true, "env": { ...process.env, ...env } });
// What a command that failed said last: Python's error.
const lastLine = (result) => (result.error
    ? (result.error.code === "ENOENT" ? "not found" : result.error.message)
    : (result.stderr.trim().split(/\r?\n/).at(-1) || `exit code ${result.status}`));

// The Python that makes the environments, { python, version }, looked for once.
let base = null;
function basePython() {
    const candidates = options.python ? [options.python] : (process.platform === "win32" ? ["python", "py"] : ["python3", "python"]);
    const problems = [];
    for (const python of base ? [] : candidates) {
        const probe = quiet(python, ["-c", "import sys; print(sys.version_info >= (3, 10), sys.version.split()[0])"]);
        const [recent, version] = probe.status === 0 ? probe.stdout.trim().split(" ") : [];
        if (recent === "True") {
            base = { python, version };
            break;
        }
        problems.push(`${python}: ${probe.status === 0 ? `Python ${version}, older than 3.10` : lastLine(probe)}`);
    }
    return base ?? finish(`No Python 3.10 or newer to make .venvs/ with (${problems.join("; ")}), so the tests and benchmarks that need PyTorch or TensorFlow skip themselves. Install Python 3, then run "npm run python" (or name a Python: npm run python -- --python <path>).`);
}

// What the environment of `part` holds (see INSPECT), or null where it has no Python that runs.
function inspect(part) {
    const python = venvPython(part);
    const probe = existsSync(python) ? quiet(python, ["-c", INSPECT, ...PARTS[part].modules]) : null;
    return probe?.status === 0 ? JSON.parse(probe.stdout) : null;
}

// The name of the machine's NVIDIA GPU, which CUDA builds need, or null.
function nvidiaGpu() {
    const probe = quiet("nvidia-smi", ["--query-gpu=name", "--format=csv,noheader"]);
    return probe.status === 0 && probe.stdout.trim() !== "" ? probe.stdout.trim().split(/\r?\n/)[0] : null;
}

// The pip commands that install what the environment of `part` lacks, where it holds `state`
// (null: nothing yet), as CPU builds or, where `gpu` names a GPU, CUDA builds.
function plan(part, state, gpu) {
    const has = (module) => state !== null && Object.hasOwn(state.found, module);
    const steps = [];
    if (part === "pytorch") {
        const index = process.platform === "darwin" ? [] : ["--index-url", TORCH_INDEX[gpu ? "gpu" : "cpu"]];
        const replace = has("torch") && gpu !== null && !state.cuda;
        if (replace) {
            steps.push(["uninstall", "--yes", "torch"]);
        }
        if (!has("torch") || replace) {
            steps.push(["install", ...index, "torch"]);
        }
        const rest = ["safetensors", "numpy"].filter((module) => !has(module));
        if (rest.length > 0) {
            steps.push(["install", ...rest]);
        }
    } else {
        // TensorFlow has CUDA builds on Linux only, where its extra adds the CUDA libraries.
        const cuda = gpu !== null && process.platform === "linux";
        if (!has("tensorflow") || !has("keras") || (cuda && !state.cuda)) {
            steps.push(["install", cuda ? "tensorflow[and-cuda]" : "tensorflow"]);
        }
    }
    return steps;
}

const gpu = options.cpu ? null : nvidiaGpu();
if (gpu) {
    console.log(`NVIDIA GPU: ${gpu}, so the CUDA builds (npm run python -- --cpu for the CPU builds).`);
}
if (!options.install && process.env.GRADWEAVER_PYTHON) {
    console.log(`Note: GRADWEAVER_PYTHON is set, so the tests use ${process.env.GRADWEAVER_PYTHON}, not .venvs/.`);
}
const planned = parts.map((part) => {
    const state = inspect(part);
    // A checkout that Windows and WSL share may hold the other system's environment, which stays.
    if (state === null && existsSync(path.join(VENVS, part, process.platform === "win32" ? "bin/python" : "Scripts/python.exe"))) {
        finish(`.venvs/${part}/ is the Python environment of another system (a checkout that Windows and WSL share?), which this one cannot use. Delete it to make one here, or set GRADWEAVER_PYTHON.`);
    }
    // An environment is made (again) where it has no Python that runs, or another than --python.
    const maker = state === null || options.python ? basePython() : null;
    const remake = state === null || (maker !== null && maker.version !== state.version);
    return { part, state, maker, remake, "steps": plan(part, remake ? null : state, gpu) };
});

if (options.check) {
    for (const { part, state, maker, remake, steps } of planned) {
        const made = state === null ? "not there" : `Python ${state.version}${state.cuda ? ", CUDA build" : ""}`;
        console.log(`.venvs/${part}/: ${made}${remake ? `; ${maker.python} would make it${state ? " again" : ""} with Python ${maker.version}` : ""}`);
        if (state !== null) {
            console.log(`  has ${PARTS[part].modules.map((module) => state.found[module] ?? `no ${module}`).join(", ")}`);
        }
        console.log(steps.length === 0 ? "  nothing to install" : steps.map((step) => `  to install: pip ${step.join(" ")}`).join("\n"));
    }
    process.exit(planned.some((entry) => entry.steps.length > 0) ? 1 : 0);
}

for (const { part, state, maker, remake, steps } of planned) {
    const folder = path.join(VENVS, part);
    if (remake) {
        console.log(`Making .venvs/${part}/ ${state ? "again " : ""}with ${maker.python} (Python ${maker.version}).`);
        spawnSync(maker.python, ["-m", "venv", ...(existsSync(folder) ? ["--clear"] : []), folder], { "stdio": "inherit", "windowsHide": true });
    }
    for (const step of inspect(part) === null ? [] : steps) {
        console.log(`> .venvs/${part}: pip ${step.join(" ")}`);
        spawnSync(venvPython(part), ["-m", "pip", ...step], { "stdio": "inherit", "windowsHide": true, "env": { ...process.env, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1" } });
    }
}

// Whether each framework imports, as the tests and the comparison will import it.
console.log("Python environments in .venvs/:");
const failed = [];
for (const part of parts) {
    const python = venvPython(part);
    const probe = existsSync(python) ? quiet(python, ["-c", PARTS[part].verify], { "TF_CPP_MIN_LOG_LEVEL": "2", "KERAS_BACKEND": "tensorflow" }) : null;
    console.log(`  ${part}: ${probe?.status === 0 ? probe.stdout.trim() : `not ready (${probe ? lastLine(probe) : "no environment"})`}`);
    if (probe?.status !== 0) {
        failed.push(part);
    }
}
if (failed.length > 0) {
    finish(`Not ready: ${failed.join(", ")}, so what needs ${failed.length === 1 ? "it" : "them"} skips itself. Run "npm run python" to try again. Where pip found no build for this Python, make the environment again with another: npm run python -- ${failed.join(" ")} --python <path>.`);
}
