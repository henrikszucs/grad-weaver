// What is there, part by part, as the states report.js prints (the Python part's are in
// python/setup.js): Node, npm and git; the npm packages; Playwright's browsers, the WebGPU
// adapter and the Vulkan device (probes.js, in processes of their own); the datasets; Bun and Deno. Each missing
// dependency carries the commands that get it on this platform (plans.js). Nothing here changes
// anything.

import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { DATASETS, USUAL } from "../../datasets/sources.mjs";
import { fileBytes, isDownloaded } from "../../datasets/files.mjs";
import { npmCommand, quiet, ROOT, versionOf } from "./facts.js";
import { planBrowsers, planCuda, planGit, planGpu, planNode, planNpm, planPackages, planRuntime } from "./plans.js";
import { probeBrowsers, probeCuda, probeVulkan, probeWebGpu } from "./probes.js";

const state = (key, part, title, fields) => ({ key, part, title, "required": false, "detail": null, "commands": [], ...fields });

/** The oldest Node major version the repository works with (package.json's engines). */
export const NODE_MAJOR = 24;

/** Node, npm and git. */
export function checkTools(platform) {
    const major = Number(process.versions.node.split(".")[0]);
    const npm = npmCommand();
    const npmVersion = quiet(npm.argv[0], [...npm.argv.slice(1), "--version"], { "shell": npm.shell });
    const git = versionOf("git");
    return [
        state("node", "tools", `Node ${NODE_MAJOR} or newer`, { "required": true, "there": major >= NODE_MAJOR, "detail": `${process.version}${major >= NODE_MAJOR ? "" : ", too old"}`, "commands": planNode(platform) }),
        state("npm", "tools", "npm", { "there": npmVersion.ok, "detail": npmVersion.ok ? npmVersion.output : null, "commands": planNpm() }),
        state("git", "tools", "git", { "there": git !== null, "detail": git?.replace(/^git version /, "") ?? "for npm run uninstall and npm test -- --changed", "commands": planGit(platform) })
    ];
}

/** The version of a package in node_modules/, or null. */
export function packageVersion(name) {
    const file = path.join(ROOT, "node_modules", name, "package.json");
    return existsSync(file) ? JSON.parse(readFileSync(file, "utf8")).version : null;
}

/** The npm packages of package.json (devDependencies). */
export function checkPackages() {
    const { devDependencies } = JSON.parse(readFileSync(path.join(ROOT, "package.json"), "utf8"));
    const versions = Object.keys(devDependencies).map((name) => [name, packageVersion(name)]);
    const missing = versions.filter(([, version]) => version === null).map(([name]) => name);
    return [state("packages", "packages", "node_modules/", {
        "required": true,
        "there": missing.length === 0,
        "detail": missing.length === 0 ? versions.map(([name, version]) => `${name} ${version}`).join(", ") : missing.join(", "),
        "commands": planPackages()
    })];
}

// The states of a part that needs an npm package which is not installed.
const withoutPackage = (keys, part, name) => keys.map(([key, title]) => state(key, part, title, { "there": false, "detail": `needs the npm package ${name}`, "commands": planPackages() }));

const ENGINES = [["chromium", "Chromium"], ["firefox", "Firefox"], ["webkit", "WebKit"]];

/** Playwright's browsers: whether each starts, and what gets those that do not. */
export function checkBrowsers(platform) {
    if (packageVersion("playwright") === null) {
        return withoutPackage(ENGINES, "browsers", "playwright");
    }
    const probe = probeBrowsers();
    return ENGINES.map(([key, title]) => {
        const engine = probe.engines?.[key];
        if (!engine) {
            return state(key, "browsers", title, { "there": false, "detail": probe.error ?? "not checked", "commands": [] });
        }
        const edge = engine.channel === "msedge";
        const missing = engine.downloaded ? { "libraries": [key] } : { "download": [key] };
        return state(key, "browsers", title, {
            "there": engine.there,
            "detail": engine.there
                ? `${edge ? "Microsoft Edge " : ""}${engine.version}${edge ? " (Playwright's Chromium is not there)" : ""}`
                : (engine.downloaded ? `does not start: ${engine.error}` : "not downloaded"),
            "commands": planBrowsers(platform, missing),
            missing
        });
    });
}

/** A WebGPU adapter for the webgpu package, which the library's backend opens a device on. */
export function checkGpu(platform) {
    if (packageVersion("webgpu") === null) {
        return withoutPackage([["gpu", "WebGPU adapter"]], "gpu", "webgpu");
    }
    const probe = probeWebGpu();
    const opened = probe.device !== null && probe.device !== undefined;
    const why = probe.refused ? `${probe.adapter} refused: ${probe.refused}` : (probe.error ?? (probe.adapter ? null : "no adapter"));
    return [state("gpu", "gpu", "WebGPU adapter", {
        "there": opened,
        "detail": opened ? `${probe.description ?? probe.adapter}${probe.software ? ", software (on the CPU)" : ""}` : why,
        // A device that the probe refuses calculates wrongly: nothing to install changes that.
        "commands": probe.refused ? [] : planGpu(platform),
        "software": Boolean(probe.software),
        // Its name in a word or two: "llvmpipe" of "llvmpipe: Mesa 25.0.7 (LLVM 19.1.7)".
        "adapter": probe.description?.split(":")[0] || probe.adapter || null
    })];
}

/**
 * A GPU that the library's "vulkan" backend opens a device on: it needs Node 26.9 or later
 * (node:ffi), a Vulkan loader, and a GPU of Vulkan 1.3, or on Linux Mesa's lavapipe.
 */
export function checkVulkan(platform) {
    const probe = probeVulkan();
    const opened = typeof probe.device === "string";
    const why = probe.refused ? `refused: ${probe.refused}` : (probe.missing ?? probe.error ?? "not checked");
    const commands = /node:ffi|Node.js/.test(why) || probe.refused ? [] : planGpu(platform, "vulkan");
    return [state("vulkan", "gpu", "Vulkan device", {
        "there": opened,
        "detail": opened ? `${probe.device}${probe.software ? ", software (on the CPU)" : ""}` : why,
        commands,
        "software": Boolean(probe.software),
        "adapter": opened ? probe.device.split(" (")[0] : null
    })];
}

/**
 * A GPU that the library's "cuda" backend opens a device on: it needs Node 26.9 or later
 * (node:ffi) and NVIDIA's driver of CUDA 13. A newer driver is suggested only where one of an
 * older CUDA is there: without an NVIDIA GPU, there is nothing to install.
 */
export function checkCuda(platform) {
    const probe = probeCuda();
    const opened = typeof probe.device === "string";
    const why = probe.refused ? `refused: ${probe.refused}` : (probe.missing ?? probe.error ?? "not checked");
    const commands = /CUDA 12 drivers|is of CUDA/.test(why) ? planCuda(platform) : [];
    return [state("cuda", "gpu", "CUDA device", { "there": opened, "detail": opened ? probe.device : why, commands })];
}

// A size for people: 6 KB, 4.2 MB, 162 MB.
const sizeText = (bytes) => (bytes < 1048576 ? `${Math.ceil(bytes / 1024)} KB` : `${(bytes / 1048576).toFixed(bytes < 10485760 ? 1 : 0)} MB`);

/** The datasets (`names`, or all but those downloaded only on request): which are downloaded, and with `hashes`, which are intact. */
export async function checkDatasets(names, { hashes = false } = {}) {
    const chosen = names.length > 0 ? names : USUAL;
    const there = [];
    const damaged = [];
    for (const name of chosen) {
        if (!(await isDownloaded(name))) {
            continue;
        }
        there.push(name);
        try {
            for (const file of hashes ? DATASETS[name].files : []) {
                await fileBytes(name, file.name, { "download": false });
            }
        } catch {
            damaged.push(name);
        }
    }
    const missing = chosen.filter((name) => !there.includes(name));
    const bytes = missing.flatMap((name) => DATASETS[name].files).reduce((sum, file) => sum + file.bytes, 0);
    const intact = there.length - damaged.length;
    const fixes = damaged.length > 0 ? [{ "text": `delete datasets/downloads/${damaged.length === 1 ? damaged[0] : `{${damaged.join(",")}}`}/, then npm run dependency -- ${damaged.join(" ")}`, "argv": null, "how": "manual", "note": "damaged" }] : [];
    return [state("datasets", "datasets", "datasets/downloads/", {
        "there": intact === chosen.length ? true : (intact === 0 ? false : "partly"),
        "detail": `${there.length} of ${chosen.length} downloaded${hashes && there.length > 0 ? `, ${damaged.length === 0 ? "intact" : `damaged: ${damaged.join(", ")}`}` : ""}${missing.length > 0 && missing.length < chosen.length ? `; missing: ${missing.join(", ")}` : ""}`,
        "commands": [...fixes, ...(missing.length > 0 ? [{ "text": `npm run dependency -- ${names.length > 0 ? missing.join(" ") : "--datasets"}`, "argv": null, "how": "auto", "note": sizeText(bytes) }] : [])]
    })];
}

/** Bun and Deno, which the platform examples run on. */
export function checkRuntimes(platform) {
    return [["bun", "Bun"], ["deno", "Deno"]].map(([key, title]) => {
        const version = versionOf(key);
        return state(key, "runtimes", title, { "there": version !== null, "detail": version?.replace(/^deno /, "") ?? "for the platform examples", "commands": planRuntime(platform, key) });
    });
}
