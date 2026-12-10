// Reads the facts about this machine that platform.js turns into a platform, and runs commands
// quietly to learn what is there (versions). Nothing here changes anything.

import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { LOOKED_FOR } from "./platform.js";

/** The repository's folder. */
export const ROOT = path.resolve(import.meta.dirname, "..", "..");

const readText = (file) => {
    try {
        return readFileSync(file, "utf8");
    } catch {
        return null;
    }
};

/** Whether `name` is a command on PATH (with Windows' extensions: winget.exe, npm.cmd). */
export function onPath(name, env = process.env) {
    const extensions = process.platform === "win32" ? ["", ...(env.PATHEXT ?? ".EXE;.CMD;.BAT").split(";")] : [""];
    const folders = (env.PATH ?? env.Path ?? "").split(path.delimiter).filter(Boolean);
    return folders.some((folder) => extensions.some((extension) => existsSync(path.join(folder, name + extension))));
}

// Whether winget runs: on Windows it is an app execution alias, which a look at the file may miss.
const wingetRuns = () => quiet("winget", ["--version"], { "timeout": 20000 }).ok;

/** The facts of this machine, as detectPlatform() takes them. */
export function readFacts() {
    return {
        "platform": process.platform,
        "release": os.release(),
        "arch": process.arch,
        "osRelease": process.platform === "linux" ? (readText("/etc/os-release") ?? readText("/usr/lib/os-release")) : null,
        "wslInterop": process.platform === "linux" && existsSync("/proc/sys/fs/binfmt_misc/WSLInterop"),
        "env": { "WSL_DISTRO_NAME": process.env.WSL_DISTRO_NAME, "WSL_INTEROP": process.env.WSL_INTEROP },
        "commands": LOOKED_FOR.filter((name) => onPath(name) || (name === "winget" && process.platform === "win32" && wingetRuns())),
        "uid": process.getuid?.() ?? null
    };
}

/**
 * Runs a command without showing anything: { ok, output (stdout, trimmed), error (its last line
 * of stderr, or why it did not run) }. On Windows, a .cmd shim needs `shell`.
 */
export function quiet(command, args = [], { timeout = 60000, env = {}, shell = false } = {}) {
    const result = spawnSync(command, args, { "encoding": "utf8", timeout, "windowsHide": true, shell, "cwd": ROOT, "env": { ...process.env, ...env } });
    const ok = !result.error && result.status === 0;
    const error = result.error
        ? (result.error.code === "ENOENT" ? "not found" : result.error.message)
        : ((result.stderr ?? "").trim().split(/\r?\n/).at(-1) || `exit code ${result.status}`);
    return { ok, "output": (result.stdout ?? "").trim(), "error": ok ? null : error };
}

/** The first line of a command's output where it runs (`bun --version`), else null. */
export function versionOf(command, args = ["--version"]) {
    const result = quiet(command, args, { "timeout": 20000 });
    return result.ok ? result.output.split(/\r?\n/)[0] : null;
}

/**
 * npm, to run: [command, ...args before npm's own], and whether it needs a shell. The npm that
 * runs this tool where npm started it (npm_execpath), else the npm beside Node, else "npm".
 */
export function npmCommand() {
    const own = process.env.npm_execpath;
    if (own && /npm-cli\.c?js$/.test(own) && existsSync(own)) {
        return { "argv": [process.execPath, own], "shell": false };
    }
    const beside = path.join(path.dirname(process.execPath), "node_modules", "npm", "bin", "npm-cli.js");
    if (existsSync(beside)) {
        return { "argv": [process.execPath, beside], "shell": false };
    }
    return { "argv": [process.platform === "win32" ? "npm.cmd" : "npm"], "shell": process.platform === "win32" };
}

/** Playwright's command line in node_modules/, which `npx playwright` runs. */
export const PLAYWRIGHT_CLI = path.join(ROOT, "node_modules", "playwright", "cli.js");
