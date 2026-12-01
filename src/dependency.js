// Gets what the repository needs beyond `npm install`, which brings only the Node tools: the
// datasets (datasets/download.mjs) and the Python environments with PyTorch and TensorFlow
// (tests/python-setup.mjs). Both are optional: what needs a missing one skips itself. It gets only
// what is missing.
//
//   npm run dependency                              both
//   npm run dependency -- --datasets                only the datasets
//   npm run dependency -- --python                  only the Python environments
//   npm run dependency -- mnist iris                only these datasets
//   npm run dependency -- pytorch                   only this framework's environment (pytorch, tensorflow)
//   npm run dependency -- --cpu                     the CPU builds of PyTorch and TensorFlow, also
//                                                   where there is an NVIDIA GPU
//   npm run dependency -- --python-path python3.12  makes the environments with this Python
//   npm run dependency -- --check                   only says what is there, and what a run would get
//
// Naming datasets or frameworks picks their part, as --datasets and --python do. It uses nothing
// from node_modules/.

import { spawnSync } from "node:child_process";
import path from "node:path";
import { DATASETS } from "../datasets/sources.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
// The frameworks of tests/python-setup.mjs, each with an environment of its own.
const FRAMEWORKS = ["pytorch", "tensorflow"];
const PARTS = {
    "datasets": { "title": "Datasets", "script": "datasets/download.mjs", "names": Object.keys(DATASETS) },
    "python": { "title": "Python environments", "script": "tests/python-setup.mjs", "names": FRAMEWORKS }
};

const args = process.argv.slice(2);
const chosen = new Set();
const names = { "datasets": [], "python": [] };
let check = false;
let cpu = false;
let pythonPath = null;
for (let index = 0; index < args.length; index++) {
    const arg = args[index];
    const part = Object.keys(PARTS).find((key) => PARTS[key].names.includes(arg));
    if (arg === "--datasets" || arg === "--python") {
        chosen.add(arg.slice(2));
    } else if (part) {
        chosen.add(part);
        names[part].push(arg);
    } else if (arg === "--check") {
        check = true;
    } else if (arg === "--cpu") {
        cpu = true;
    } else if (arg === "--python-path") {
        if (!args[index + 1] || args[index + 1].startsWith("--")) {
            console.error("--python-path needs the Python to use: --python-path python3.12, or a path.");
            process.exit(1);
        }
        pythonPath = args[++index];
    } else {
        console.error(`Unknown argument ${arg}. The options: --datasets, --python, --cpu, --python-path <path>, --check; the datasets: ${PARTS.datasets.names.join(", ")}; the frameworks: ${FRAMEWORKS.join(", ")}.`);
        process.exit(1);
    }
}
// No part named means every part.
const parts = chosen.size > 0 ? Object.keys(PARTS).filter((part) => chosen.has(part)) : Object.keys(PARTS);
const options = {
    "datasets": [...names.datasets, ...(check ? ["--check"] : [])],
    "python": [...names.python, ...(check ? ["--check"] : []), ...(cpu ? ["--cpu"] : []), ...(pythonPath ? ["--python", pythonPath] : [])]
};

const failed = [];
for (const part of parts) {
    const { title, script } = PARTS[part];
    console.log(`${title}:`);
    const result = spawnSync(process.execPath, [script, ...options[part]], { "cwd": ROOT, "stdio": "inherit", "windowsHide": true });
    if (result.status !== 0) {
        failed.push(title.toLowerCase());
    }
}
if (failed.length > 0) {
    console.error(`Not ready: ${failed.join(" and ")} (see above). What needs ${failed.length === 1 ? "it" : "them"} skips itself.`);
    process.exitCode = 1;
}
