// npm run dependency: checks and gets what the repository's tests and tools need beyond Node, on
// Windows, macOS, Linux and WSL. It says which platform it is on, and for each dependency whether
// it is there (its version, or the GPU adapter's name) and if not, the command that gets it here;
// then, for each test category (tests/categories.js), whether this machine runs it or what it
// skips. Without --check it first gets what needs no administrator (npm install, Playwright's
// browsers, the Python environments of .venvs/, the datasets), and with --system also runs the
// commands that need root or an installer (sudo apt-get, brew, winget), each shown first.
//
//   npm run dependency                              gets every part, then reports
//   npm run dependency -- --check                   only reports (exit code 1 only without Node 24
//                                                   or the npm packages; --strict: anything missing)
//   npm run dependency -- --for browser             only what a test category needs
//   npm run dependency -- --datasets                only the datasets (mnist iris: only these)
//   npm run dependency -- --python                  only Python (pytorch: only this framework's)
//   npm run dependency -- --cpu                     the CPU builds of PyTorch and TensorFlow
//   npm run dependency -- --python-path python3.12  makes the environments with this Python
//   npm run dependency -- --help                    every option (args.js)
//
// It imports nothing from node_modules/, so that it runs before npm install: what needs a package
// to be checked runs in a process of its own (probes.js). It acts only when run, not when loaded.

import path from "node:path";
import { CATEGORIES } from "../../tests/categories.js";
import { DATASETS } from "../../datasets/sources.mjs";
import { parseArgs, USAGE } from "./args.js";
import { checkBrowsers, checkCuda, checkDatasets, checkGpu, checkPackages, checkRuntimes, checkTools, checkVulkan } from "./checks.js";
import { readFacts } from "./facts.js";
import { getPart } from "./get.js";
import { describePlatform, detectPlatform } from "./platform.js";
import { FRAMEWORKS } from "./python/environments.js";
import { pythonStates } from "./python/setup.js";
import { categoryLines, categoryStates, exitCode, needsFrom, stateLines, summaryLines } from "./report.js";

/** The states of one part (report.js), with `options` (args.js) on `platform`. */
export async function checkPart(part, options, platform) {
    switch (part) {
        case "tools": return checkTools(platform);
        case "packages": return checkPackages();
        case "browsers": return checkBrowsers(platform);
        case "gpu": return [...checkGpu(platform), ...checkVulkan(platform), ...checkCuda(platform)];
        case "python": return pythonStates({ "frameworks": options.frameworks.length > 0 ? options.frameworks : Object.keys(FRAMEWORKS), "cpu": options.cpu, "python": options.pythonPath }, platform);
        case "datasets": return checkDatasets(options.datasets, { "hashes": options.check });
        case "runtimes": return checkRuntimes(platform);
        default: throw new Error(`No part ${part}.`);
    }
}

/** Runs npm run dependency with `args`: its exit code. */
export async function main(args) {
    const options = parseArgs(args, { "datasets": Object.keys(DATASETS), "frameworks": Object.keys(FRAMEWORKS), "categories": CATEGORIES });
    if (options.error) {
        console.error(options.error);
        return 1;
    }
    if (options.help) {
        console.log(USAGE);
        return 0;
    }
    const platform = detectPlatform(readFacts());
    console.log(`This machine: ${describePlatform(platform)}`);
    const states = [];
    const failed = [];
    for (const part of options.parts) {
        let ofPart = await checkPart(part, options, platform);
        if (!options.check && ofPart.some((state) => (!state.info && state.there !== true) || state.pending)) {
            const failures = getPart(part, ofPart, options, platform);
            failed.push(...failures);
            // What is there now.
            ofPart = await checkPart(part, options, platform);
        }
        states.push(...ofPart);
    }
    console.log("");
    for (const line of stateLines(states)) {
        console.log(line);
    }
    const categories = CATEGORIES.filter((category) => options.for.length === 0 || options.for.includes(category.name));
    const packages = states.find((state) => state.key === "packages")?.there;
    const lines = categoryLines(categoryStates(categories, needsFrom(states), packages));
    console.log(lines.length > 0 ? `\n${lines.join("\n")}` : "");
    for (const line of summaryLines(states, { failed })) {
        console.log(line);
    }
    // Getting parts picked by name fails where they are still missing, as --strict does.
    return exitCode(states, { "strict": options.strict || (!options.check && options.named), failed });
}

// Acts only when run (npm run dependency), so that a test may load it.
if (import.meta.main ?? path.resolve(process.argv[1] ?? "") === import.meta.filename) {
    process.exitCode = await main(process.argv.slice(2));
}
