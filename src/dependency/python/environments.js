// The Python environments of .venvs/, one per framework (pytorch, tensorflow), and what is learned
// about them without changing anything: what each holds, the Python that makes them, the NVIDIA
// GPU that decides CUDA builds, and the pip commands that would install what one lacks (pure).
// Each framework has an environment of its own because their CUDA builds bring CUDA libraries of
// different versions at the same paths (cuDNN, NCCL), which in one environment would break each
// other.

import { existsSync } from "node:fs";
import { quiet } from "../facts.js";
import { venvPython } from "./find.js";

// PyTorch's own indexes of builds, for the CPU and for CUDA 13.0. On macOS, PyPI's build is the one.
// Packages pinned to a version, where the zoo (tests/zoo/) reads classes that their releases change.
const PINNED = { "transformers": "transformers==5.27.1" };
const TORCH_INDEX = { "cpu": "https://download.pytorch.org/whl/cpu", "gpu": "https://download.pytorch.org/whl/cu130" };

/**
 * Each framework: the modules its environment gets (keras comes with tensorflow; torchvision and
 * transformers, whose models the zoo compares with, tests/zoo/), those the tests of
 * tests/reference/ import (`tests`, as they ask findPython() for them), and a script that imports
 * them and says what it found.
 */
export const FRAMEWORKS = {
    "pytorch": {
        "modules": ["torch", "torchvision", "safetensors", "numpy", "transformers"],
        "tests": ["torch", "safetensors"],
        "verify": `import importlib.metadata, numpy, safetensors, torch, torchvision, transformers
gpu = torch.cuda.get_device_name(0) if torch.version.cuda and torch.cuda.is_available() else "no GPU it can use"
build = "CUDA %s, %s" % (torch.version.cuda, gpu) if torch.version.cuda else "CPU"
print("PyTorch %s (%s), torchvision %s, transformers %s, safetensors %s, NumPy %s" % (torch.__version__, build, torchvision.__version__, transformers.__version__, importlib.metadata.version("safetensors"), numpy.__version__))`
    },
    "tensorflow": {
        "modules": ["tensorflow", "keras", "numpy"],
        "tests": ["keras", "tensorflow"],
        "verify": `import keras, numpy, tensorflow
gpus = tensorflow.config.list_physical_devices("GPU")
build = "CUDA, " + tensorflow.config.experimental.get_device_details(gpus[0]).get("device_name", "a GPU") if gpus else "CPU"
print("TensorFlow %s (%s), Keras %s, NumPy %s" % (tensorflow.__version__, build, keras.__version__, numpy.__version__))`
    }
};

/** What the verify script needs in its environment, to keep TensorFlow quiet and on its own backend. */
export const VERIFY_ENV = { "TF_CPP_MIN_LOG_LEVEL": "2", "KERAS_BACKEND": "tensorflow" };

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

// Whether a Python is 3.10 or newer, its version, and whether it has venv with ensurepip (Debian's
// and Ubuntu's python3 lacks it without python3-venv).
const BASE = `import sys
try:
    import venv, ensurepip
    has_venv = True
except ImportError:
    has_venv = False
print(sys.version_info >= (3, 10), sys.version.split()[0], has_venv)`;

/** What the environment of `framework` holds (see INSPECT), or null where it has no Python that runs. */
export function inspect(framework) {
    const python = venvPython(framework);
    const probe = existsSync(python) ? quiet(python, ["-c", INSPECT, ...FRAMEWORKS[framework].modules]) : null;
    return probe?.ok ? JSON.parse(probe.output) : null;
}

/** The name of the machine's NVIDIA GPU, which CUDA builds need, or null. */
export function nvidiaGpu() {
    const probe = quiet("nvidia-smi", ["--query-gpu=name", "--format=csv,noheader"], { "timeout": 20000 });
    return probe.ok && probe.output !== "" ? probe.output.split(/\r?\n/)[0] : null;
}

/** The Pythons tried for making the environments: `chosen` (--python-path), else the system's. */
export const baseCandidates = (chosen) => (chosen ? [chosen] : (process.platform === "win32" ? ["python", "py"] : ["python3", "python"]));

/**
 * The Python that makes the environments: { python, version, problems: [] }, the first of
 * `candidates` that is 3.10 or newer with venv, or { python: null, problems } (what each lacked).
 */
export function basePython(candidates) {
    const problems = [];
    for (const python of candidates) {
        const probe = quiet(python, ["-c", BASE], { "timeout": 30000 });
        const [recent, version, venv] = probe.ok ? probe.output.split(/\s+/) : [];
        if (recent === "True" && venv === "True") {
            return { python, version, problems };
        }
        problems.push(`${python}: ${!probe.ok ? probe.error : (recent !== "True" ? `Python ${version}, older than 3.10` : `Python ${version} without venv`)}`);
    }
    return { "python": null, "version": null, problems };
}

/**
 * The pip commands (argument lists) that install what the environment of `framework` lacks, where
 * it holds `state` (null: nothing yet), as CPU builds or, where `gpu` names a GPU, CUDA builds, on
 * `os` (process.platform).
 */
export function pipSteps(framework, state, gpu, os = process.platform) {
    const has = (module) => state !== null && Object.hasOwn(state.found, module);
    const steps = [];
    if (framework === "pytorch") {
        const index = os === "darwin" ? [] : ["--index-url", TORCH_INDEX[gpu ? "gpu" : "cpu"]];
        const replace = has("torch") && gpu !== null && !state.cuda;
        if (!has("torch") || replace) {
            // A CPU build is replaced in one step, which removes it only once the CUDA build is
            // downloaded: a download that fails leaves the environment as it was.
            steps.push(["install", ...(replace ? ["--force-reinstall"] : []), ...index, "torch", "torchvision"]);
        } else if (!has("torchvision")) {
            // torchvision is built for one torch: the one there is named, or pip would replace it.
            steps.push(["install", ...index, "torchvision", `torch==${state.found.torch.split(" ")[1]}`]);
        }
        const rest = ["safetensors", "numpy", "transformers"].filter((module) => !has(module)).map((module) => PINNED[module] ?? module);
        if (rest.length > 0) {
            steps.push(["install", ...rest]);
        }
    } else {
        // TensorFlow has CUDA builds on Linux only, where its extra adds the CUDA libraries.
        const cuda = gpu !== null && os === "linux";
        if (!has("tensorflow") || !has("keras") || (cuda && !state.cuda)) {
            steps.push(["install", cuda ? "tensorflow[and-cuda]" : "tensorflow"]);
        }
    }
    return steps;
}
