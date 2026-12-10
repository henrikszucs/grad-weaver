// What tests/run.js reads of the repository: the test files of each category, which files of
// tests/ import which (for --changed), and the paths changed since HEAD (git). Imports nothing
// from node_modules/.

import { spawnSync } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";

export const ROOT = path.resolve(import.meta.dirname, "..", "..");
const TESTS = path.join(ROOT, "tests");

// A relative specifier of a module or a page: import, export ... from, import(), new URL(..., import.meta.url), src="...".
const SPECIFIER = /(?:\bfrom\s*|\bimport\s*\(\s*|\bimport\s+|new URL\(\s*|\bsrc=)"(\.{1,2}\/[^"]*)"/g;

// The files under a folder of tests/, as paths below tests/ with forward slashes, sorted.
function filesUnder(folder, keep) {
    let entries;
    try {
        entries = readdirSync(path.join(TESTS, folder), { "recursive": true, "withFileTypes": true });
    } catch {
        return [];
    }
    return entries
        .filter((entry) => entry.isFile() && keep(entry.name))
        .map((entry) => path.relative(TESTS, path.join(entry.parentPath, entry.name)).split(path.sep).join("/"))
        .sort();
}

/** The test files of the categories, in their order: paths below tests/. */
export function listTestFiles(categories) {
    return categories.flatMap((category) => filesUnder(category.name, (name) => name.endsWith(".test.js")));
}

/**
 * Which files of tests/ import which: a Map from a path (from the repository's top) to the Set of
 * the paths that import it directly. The benchmarks are left out: no test imports them.
 */
export function importersOf() {
    const importers = new Map();
    const sources = filesUnder("", (name) => /\.(js|mjs|cjs|html)$/.test(name)).filter((file) => !file.startsWith("bench/"));
    for (const file of sources) {
        const text = readFileSync(path.join(TESTS, file), "utf8");
        for (const [, specifier] of text.matchAll(SPECIFIER)) {
            const target = path.posix.normalize(path.posix.join("tests", path.posix.dirname(file), specifier));
            if (!importers.has(target)) {
                importers.set(target, new Set());
            }
            importers.get(target).add(`tests/${file}`);
        }
    }
    return importers;
}

// The lines git prints, or an error that says what failed.
function git(...args) {
    const result = spawnSync("git", args, { "cwd": ROOT, "encoding": "utf8", "windowsHide": true });
    if (result.status !== 0) {
        throw new Error(`git ${args.join(" ")} failed${result.error ? `: ${result.error.message}` : `:\n${result.stderr}`}`);
    }
    return result.stdout.split("\n").map((line) => line.trim()).filter((line) => line.length > 0);
}

/** The paths changed since HEAD, staged or not, and the untracked ones: from the repository's top. */
export function changedPaths() {
    return [...new Set([...git("diff", "--name-only", "HEAD"), ...git("ls-files", "--others", "--exclude-standard")])].sort();
}
