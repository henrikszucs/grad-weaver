// What `npm test -- --changed` runs, as a pure function of the changed paths: a test file runs
// itself; another file of tests/ runs the tests that import it, at any remove (or, where nothing
// imports it, as a page or a worker's module, the tests of its folder); any other path runs what
// the entry of COVERS (tests/categories.js) with the longest prefix says, and a path of src/ that
// no entry knows runs the development set. Each changed prefix gets a line that says why.

import { categoryOf } from "./plan.js";

// The test files (paths below tests/) a target of COVERS names: a category, a folder or a file.
export function filesOfTarget(target, files) {
    return files.filter((file) => file === target || file.startsWith(`${target}/`));
}

// The entry of `covers` whose prefix is the longest that `path` starts with, or null.
export function coverOf(path, covers) {
    let best = null;
    for (const entry of covers) {
        if (path.startsWith(entry.prefix) && (best === null || entry.prefix.length > best.prefix.length)) {
            best = entry;
        }
    }
    return best;
}

// Every path that imports `path`, at any remove, and `path` itself (`importers`: a path to the Set
// of paths that import it directly; paths from the repository's top, with forward slashes).
function reachedFrom(path, importers) {
    const reached = new Set([path]);
    const queue = [path];
    while (queue.length > 0) {
        for (const importer of importers.get(queue.shift()) ?? []) {
            if (!reached.has(importer)) {
                reached.add(importer);
                queue.push(importer);
            }
        }
    }
    return reached;
}

// The tests of the nearest folder above `path` (below tests/) that holds tests within its category.
function testsAround(path, files, categories) {
    const category = categoryOf(path, categories);
    if (!category) {
        return [];
    }
    for (let folder = path.slice(0, path.lastIndexOf("/")); folder.length >= category.name.length; folder = folder.slice(0, Math.max(0, folder.lastIndexOf("/")))) {
        const inside = filesOfTarget(folder, files);
        if (inside.length > 0) {
            return inside;
        }
    }
    return [];
}

/**
 * The test files (paths below tests/) that the changed paths (from the repository's top) can have
 * touched, and the lines that say why: { files: Set, lines: [string] }. `exists(path)` says
 * whether a changed path is still there (a deleted test runs nothing).
 */
export function changedPicks(changed, { files, categories, covers, importers, exists }) {
    const picked = new Set();
    const development = files.filter((file) => categoryOf(file, categories)?.default);
    const reasons = new Map();
    const note = (key, targets, why) => {
        const reason = reasons.get(key) ?? { "paths": 0, targets, why };
        reason.paths += 1;
        reasons.set(key, reason);
    };
    for (const path of changed) {
        const entry = coverOf(path, covers);
        if (path.endsWith(".md")) {
            note("*.md", [], "documents");
        } else if (path.startsWith("tests/") && !entry) {
            const test = path.slice("tests/".length);
            if (files.includes(test)) {
                picked.add(test);
                note(path, [test], "itself");
            } else if (!exists(path)) {
                note(path, [], "deleted");
            } else {
                const found = new Set();
                for (const reached of reachedFrom(path, importers)) {
                    const below = reached.slice("tests/".length);
                    const around = files.includes(below) ? [below] : testsAround(below, files, categories);
                    around.forEach((file) => found.add(file));
                }
                const targets = found.size > 0 ? [...found] : development;
                targets.forEach((file) => picked.add(file));
                note(path, found.size > 0 ? targets : ["the development set"], found.size > 0 ? "the tests that import it, or of its folder" : "nothing that runs imports it");
            }
        } else if (entry) {
            for (const target of entry.run) {
                filesOfTarget(target, files).forEach((file) => picked.add(file));
            }
            note(entry.prefix, entry.run, entry.note ?? null);
        } else if (path.startsWith("src/")) {
            development.forEach((file) => picked.add(file));
            note(path, ["the development set"], "no entry of COVERS in tests/categories.js knows it");
        } else {
            note(path, [], "no tests cover it");
        }
    }
    const lines = [...reasons].map(([key, { paths, targets, why }]) => {
        const what = targets.length === 0 ? "nothing" : shorten(targets, categories);
        return `    ${key}${paths > 1 ? ` (${paths} paths)` : ""}: ${what}${why ? ` (${why})` : ""}`;
    });
    return { "files": picked, lines };
}

// Targets for a line: test files counted by folder where there are many.
function shorten(targets, categories) {
    if (targets.length <= 4) {
        return targets.join(", ");
    }
    const folders = new Map();
    for (const target of targets) {
        const folder = target.includes("/") ? target.slice(0, target.lastIndexOf("/")) : (categoryOf(target, categories)?.name ?? target);
        folders.set(folder, (folders.get(folder) ?? 0) + 1);
    }
    return [...folders].map(([folder, count]) => `${folder} (${count})`).join(", ");
}
