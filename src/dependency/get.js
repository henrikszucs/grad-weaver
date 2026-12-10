// Gets what a part lacks: runs the commands plans.js planned that need no administrator ("auto":
// npm install, Playwright's browsers, the Python environments, the datasets) and, with --system,
// those that need root or an installer ("system"), each shown before it runs. "manual" ones are
// never run: the report prints them.

import { spawnSync } from "node:child_process";
import { npmCommand, PLAYWRIGHT_CLI, ROOT } from "./facts.js";
import { planBrowsers } from "./plans.js";
import { setupPython } from "./python/setup.js";

/**
 * What runs for a planned command's argv: `npm` as npmCommand() gives it, `npx playwright` as
 * Node on Playwright's command line, and PATH=$PATH (for sudo) with this PATH. Pure but for npm's.
 */
export function resolveArgv(argv, { node = process.execPath, playwright = PLAYWRIGHT_CLI, path = process.env.PATH, npm = npmCommand() } = {}) {
    if (argv[0] === "npm") {
        return { "argv": [...npm.argv, ...argv.slice(1)], "shell": npm.shell };
    }
    const resolved = [];
    for (let index = 0; index < argv.length; index++) {
        if (argv[index] === "npx" && argv[index + 1] === "playwright") {
            resolved.push(node, playwright);
            index++;
        } else {
            resolved.push(argv[index] === "PATH=$PATH" ? `PATH=${path}` : argv[index]);
        }
    }
    return { "argv": resolved, "shell": false };
}

// Runs a command in the repository, its output shown; the text of a failure, or null.
function run(step) {
    console.log(`> ${step.text}`);
    const { argv, shell } = resolveArgv(step.argv);
    const result = spawnSync(argv[0], argv.slice(1), { "cwd": ROOT, "stdio": "inherit", "windowsHide": true, shell });
    return result.status === 0 ? null : `${step.text} (${result.error ? result.error.message : `exit code ${result.status}`})`;
}

/**
 * Runs the commands of `steps` that may run (auto; system with `system`), once each: the failures.
 * A failed one stops those after it.
 */
export function runSteps(steps, { system = false } = {}) {
    const seen = new Set();
    const failed = [];
    for (const step of steps) {
        const runs = step.argv !== null && (step.how === "auto" || (system && step.how === "system"));
        if (!runs || seen.has(step.text) || failed.length > 0) {
            continue;
        }
        seen.add(step.text);
        const failure = run(step);
        if (failure !== null) {
            failed.push(failure);
        }
    }
    return failed;
}

const lacking = (states) => states.filter((state) => !state.info && state.there !== true);

/**
 * Gets what the states of `part` (checked just before) lack, with `options` (args.js) on
 * `platform`: the failures.
 */
export function getPart(part, states, options, platform) {
    const missing = lacking(states);
    if (part === "browsers") {
        // One command for every browser to download, one for every browser's libraries.
        const download = missing.flatMap((state) => state.missing?.download ?? []);
        const libraries = missing.flatMap((state) => state.missing?.libraries ?? []);
        const steps = missing.some((state) => !state.missing) ? missing.flatMap((state) => state.commands) : planBrowsers(platform, { download, libraries });
        return runSteps(steps, options);
    }
    if (part === "python") {
        const failed = runSteps(missing.filter((state) => state.key === "python").flatMap((state) => state.commands), options);
        return [...failed, ...setupPython({ "frameworks": options.frameworks, "cpu": options.cpu, "python": options.pythonPath })];
    }
    if (part === "datasets") {
        if (missing.length === 0) {
            return [];
        }
        const result = spawnSync(process.execPath, ["datasets/download.mjs", ...options.datasets], { "cwd": ROOT, "stdio": "inherit", "windowsHide": true });
        return result.status === 0 ? [] : ["the datasets (see above)"];
    }
    return runSteps(missing.flatMap((state) => state.commands), options);
}
