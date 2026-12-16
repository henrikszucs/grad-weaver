// The command line of npm run dependency, read into options without acting on them. Pure: the
// names it knows (datasets, frameworks, test categories) are given, so that it can be tested.

/** The parts, in the order they are checked and got, each with its option and what it covers. */
export const PARTS = {
    "tools": { "option": "--tools", "title": "Node, npm and git" },
    "packages": { "option": "--packages", "title": "npm packages" },
    "browsers": { "option": "--browsers", "title": "Playwright's browsers" },
    "gpu": { "option": "--gpu", "title": "WebGPU, Vulkan and CUDA in Node" },
    "python": { "option": "--python", "title": "Python and .venvs/" },
    "datasets": { "option": "--datasets", "title": "Datasets" },
    "runtimes": { "option": "--runtimes", "title": "Bun and Deno" }
};

// What each need of a test category (tests/categories.js) takes, by part.
const NEEDS = {
    "webgpu": ["packages", "gpu"],
    "vulkan": ["gpu"],
    "cuda": ["gpu"],
    "browsers": ["packages", "browsers"],
    "python:pytorch": ["python"],
    "python:tensorflow": ["python"],
    "datasets": ["datasets"],
    "dist": ["packages"]
};

export const USAGE = `npm run dependency [-- options and names]

Checks and gets what the repository's tests and tools need beyond Node: without options, every
part. It gets what needs no administrator (npm packages, Playwright's browsers, the Python
environments, the datasets) and prints the command for the rest.

  --check              only says what is there, what each test category can run, and what gets the rest
  --strict             anything missing is an error (exit code 1), not only Node and the npm packages
  --system             also runs the commands that need root or an installer (sudo apt-get, brew,
                       winget, Playwright's install-deps), each shown before it runs
  --tools, --packages, --browsers, --gpu, --python, --datasets, --runtimes
                       only these parts (Node, npm and git; npm install; Playwright's browsers; a
                       WebGPU adapter, a Vulkan device and a CUDA device; Python and .venvs/;
                       datasets/downloads/; Bun and Deno)
  --for <category>     only what a test category needs (npm test -- --list names them)
  mnist iris ...       only these datasets
  pytorch tensorflow   only this framework's environment
  --cpu                the CPU builds of PyTorch and TensorFlow, also where there is an NVIDIA GPU
  --python-path <path> makes the environments with this Python`;

/**
 * Reads `args` (the command line after the script), knowing `datasets` and `frameworks` (names)
 * and `categories` (tests/categories.js' CATEGORIES: { name, needs }). Gives { check, strict,
 * system, cpu, pythonPath, help, parts (in PARTS' order), datasets, frameworks (the names given,
 * and those --for needs), for (the categories of --for), named (whether parts were picked) }, or
 * { error } for a command line it cannot read.
 */
export function parseArgs(args, { datasets = [], frameworks = [], categories = [] } = {}) {
    const options = { "check": false, "strict": false, "system": false, "cpu": false, "pythonPath": null, "help": false };
    const chosen = new Set();
    const names = { "datasets": [], "frameworks": [] };
    const forCategories = [];
    const known = categories.map((category) => category.name);
    const flags = Object.fromEntries(Object.entries(PARTS).map(([part, { option }]) => [option, part]));
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (Object.hasOwn(flags, arg)) {
            chosen.add(flags[arg]);
        } else if (datasets.includes(arg)) {
            chosen.add("datasets");
            names.datasets.push(arg);
        } else if (frameworks.includes(arg)) {
            chosen.add("python");
            names.frameworks.push(arg);
        } else if (["--check", "--strict", "--system", "--cpu"].includes(arg)) {
            options[arg.slice(2)] = true;
        } else if (arg === "--help" || arg === "-h") {
            options.help = true;
        } else if (arg === "--python-path" || arg === "--for") {
            const value = args[index + 1];
            if (!value || value.startsWith("--")) {
                return { "error": arg === "--for" ? `--for needs a test category: ${known.join(", ")}.` : "--python-path needs the Python to use: --python-path python3.12, or a path." };
            }
            index++;
            if (arg === "--python-path") {
                options.pythonPath = value;
            } else if (!known.includes(value)) {
                return { "error": `There is no test category "${value}". The categories: ${known.join(", ")}.` };
            } else {
                forCategories.push(value);
            }
        } else {
            return { "error": `Unknown argument ${arg}. The options: ${[...Object.keys(flags), "--for <category>", "--check", "--strict", "--system", "--cpu", "--python-path <path>"].join(", ")}; the datasets: ${datasets.join(", ")}; the frameworks: ${frameworks.join(", ")}.` };
        }
    }
    return { ...options, "for": forCategories, ...pickParts(chosen, forCategories.map((name) => categories.find((category) => category.name === name).needs), names) };
}

// The parts picked by options, names and categories' needs; every part where nothing picks one.
function pickParts(chosen, needsLists, names) {
    const picked = new Set(chosen);
    const frameworks = [...names.frameworks];
    for (const needs of needsLists) {
        picked.add("tools");
        picked.add("packages");
        for (const need of needs) {
            NEEDS[need]?.forEach((part) => picked.add(part));
            if (need.startsWith("python:") && names.frameworks.length === 0) {
                frameworks.push(need.slice("python:".length));
            }
        }
    }
    const named = picked.size > 0;
    const parts = Object.keys(PARTS).filter((part) => !named || picked.has(part));
    return { parts, named, "datasets": names.datasets, "frameworks": [...new Set(frameworks)] };
}
