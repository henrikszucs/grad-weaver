// What tests/run.js does, as pure functions: its arguments read into options, and the options into
// a plan (the test files to run, whether to build first, what is left out and why), from the list
// of test files and the categories of tests/categories.js, and into the arguments of each run of
// node --test (testArguments()). No file system, no processes: the
// runner's test (unit/tools/runner.test.js) calls these with lists of its own.

// The runner's own options; any other that starts with --test goes to node --test, and so does
// everything after a "--".
const FLAGS = { "--changed": "changed", "--all": "all", "--wasm": "wasm", "--list": "list", "--no-build": "noBuild", "--help": "help", "-h": "help" };

// The options of node --test that take no value; the others of the form --test-... do, given as
// --name=value or as the next argument.
const BOOLEAN_TEST_OPTIONS = new Set(["--test-only", "--test-force-exit", "--test-update-snapshots"]);

export const USAGE = `Usage: npm test [-- options] [categories, folders or files below tests/]

    npm test                       the development set (needs only Node; nothing is built)
    npm test unit gpu              these categories
    npm test unit/layers           a folder or a file below tests/
    npm test -- --changed          what the changes since HEAD (and untracked files) can have touched
    npm test -- --all              every category, building first: what CI runs
    npm test -- --wasm             the picked categories with "wasm" as the CPU backend
    npm test -- --list             the categories: what each holds, needs, and how many files
    npm test -- --no-build         no build, even where a category tests dist/

Options of node --test (--test-name-pattern=..., --test-only, --test-reporter=...) go through.`;

/**
 * Reads the runner's arguments: { names, changed, all, wasm, list, noBuild, help, passThrough }.
 * Throws on an option that is neither the runner's nor node --test's.
 */
export function parseArguments(args) {
    const options = { "names": [], "changed": false, "all": false, "wasm": false, "list": false, "noBuild": false, "help": false, "passThrough": [] };
    for (let index = 0; index < args.length; index += 1) {
        const arg = args[index];
        if (arg === "--") {
            options.passThrough.push(...args.slice(index + 1));
            break;
        }
        if (Object.hasOwn(FLAGS, arg)) {
            options[FLAGS[arg]] = true;
        } else if (arg.startsWith("--test") || arg.startsWith("--experimental-test")) {
            options.passThrough.push(arg);
            const takesValue = arg.startsWith("--test-") && !arg.includes("=") && !BOOLEAN_TEST_OPTIONS.has(arg);
            if (takesValue && index + 1 < args.length) {
                index += 1;
                options.passThrough.push(args[index]);
            }
        } else if (arg.startsWith("-")) {
            throw new Error(`unknown option ${arg}: the runner takes ${Object.keys(FLAGS).filter((flag) => flag.startsWith("--")).join(", ")}, and node --test's options (--test-...)`);
        } else {
            options.names.push(arg);
        }
    }
    return options;
}

// A name as a path below tests/: forward slashes, without "tests/" in front or a slash behind.
function pathOfName(name) {
    return name.replaceAll("\\", "/").replace(/^(\.\/)?tests\//, "").replace(/^\.\//, "").replace(/\/+$/, "");
}

export const categoryOf = (file, categories) => categories.find((category) => file.startsWith(`${category.name}/`));

/**
 * The test files (paths below tests/) that `names` pick: a category, a folder or a file each.
 * Throws for a name that picks none, with the list of categories.
 */
export function filesOfNames(names, files, categories) {
    const picked = new Set();
    for (const name of names) {
        const target = pathOfName(name);
        const matching = files.filter((file) => file === target || file.startsWith(`${target}/`));
        if (matching.length === 0) {
            throw new Error(`"${name}" names no tests below tests/; the categories: ${categories.map((category) => category.name).join(", ")} (npm test -- --list)`);
        }
        matching.forEach((file) => picked.add(file));
    }
    return picked;
}

/**
 * The plan: { files, build, leftOut, wasmLeftOut }. `files` are paths below tests/ in the order of
 * the categories; `changedFiles` is what --changed picked (a Set, or null). `leftOut` names the
 * categories of which nothing runs; `wasmLeftOut` the categories (or files) --wasm left out.
 */
export function planRun(options, files, categories, changedFiles = null) {
    const picked = new Set();
    if (options.all) {
        files.forEach((file) => picked.add(file));
    }
    filesOfNames(options.names, files, categories).forEach((file) => picked.add(file));
    changedFiles?.forEach((file) => picked.add(file));
    if (!options.all && options.names.length === 0 && !options.changed) {
        for (const file of files) {
            if (categoryOf(file, categories)?.default) {
                picked.add(file);
            }
        }
    }
    const wasmLeftOut = [];
    if (options.wasm) {
        for (const file of [...picked]) {
            const category = categoryOf(file, categories);
            const wasm = category?.wasm ?? true;
            if (wasm === true || (Array.isArray(wasm) && wasm.includes(file.slice(category.name.length + 1)))) {
                continue;
            }
            picked.delete(file);
            const what = wasm === false ? category.name : `${category.name} but ${wasm.join(", ")}`;
            if (!wasmLeftOut.includes(what)) {
                wasmLeftOut.push(what);
            }
        }
    }
    const ordered = files.filter((file) => picked.has(file));
    const ran = new Set(ordered.map((file) => categoryOf(file, categories)?.name));
    const build = !options.noBuild && !options.wasm && categories.some((category) => category.build && ran.has(category.name));
    const leftOut = categories.filter((category) => !ran.has(category.name) && !wasmLeftOut.some((what) => what.split(" ")[0] === category.name));
    return { "files": ordered, build, leftOut, wasmLeftOut };
}

/**
 * The runs of node --test that `files` (a plan's) take, in order: the files of every category
 * whose files run side by side as node --test runs them, then those of each category that limits
 * how many of its files run at once (its `concurrency`: the zoo's, whose files each use the GPU
 * and many threads), a run each with that limit. Each { files, concurrency }, null for no limit.
 */
export function runsOf(files, categories) {
    const free = files.filter((file) => !categoryOf(file, categories)?.concurrency);
    const limited = categories.filter((category) => category.concurrency)
        .map((category) => ({ "files": files.filter((file) => categoryOf(file, categories) === category), "concurrency": category.concurrency }))
        .filter((run) => run.files.length > 0);
    return [...(free.length > 0 ? [{ "files": free, "concurrency": null }] : []), ...limited];
}

// Each test may take this long (browsers, Python and the GPU take minutes); --test-timeout=... overrides it.
const TIMEOUT = "--test-timeout=600000";

/**
 * The arguments of node --test for `run` (one of runsOf()'s), before its files: "wasm" the CPU
 * backend with --wasm; each test within TIMEOUT, unless `options` give a limit; each file's process
 * ended once its tests have (--test-force-exit), since a test past its limit is left waiting, and
 * what it opened (a server, a browser) would keep its process, and the run, waiting for ever; the
 * run's limit of files at once; then the options of node --test given, so that they win.
 */
export function testArguments(options, run) {
    const limit = options.passThrough.some((arg) => arg.startsWith("--test-timeout")) ? [] : [TIMEOUT];
    const concurrency = run.concurrency === null ? [] : [`--test-concurrency=${run.concurrency}`];
    return [...(options.wasm ? ["--import", "./tests/helpers/on-wasm.js"] : []), "--test", ...limit, "--test-force-exit", ...concurrency, ...options.passThrough];
}

/** The lines that say what ran (`counts`: files per category) and what was left out, and how to run it. */
export function summaryLines(plan, categories, seconds) {
    const counts = new Map();
    for (const file of plan.files) {
        const name = categoryOf(file, categories)?.name ?? file;
        counts.set(name, (counts.get(name) ?? 0) + 1);
    }
    const ran = [...counts].map(([name, count]) => `${name} (${count} file${count === 1 ? "" : "s"})`).join(", ");
    const lines = [`Ran ${ran || "nothing"} in ${seconds.toFixed(1)} s${plan.build ? ", after building dist/" : ""}.`];
    if (plan.wasmLeftOut.length > 0) {
        lines.push(`Left out with --wasm, since the CPU backend changes nothing there: ${plan.wasmLeftOut.join("; ")}.`);
    }
    if (plan.leftOut.length > 0) {
        lines.push("Left out (npm test <category> runs one; npm run test:all runs every category):");
        for (const category of plan.leftOut) {
            lines.push(`    ${category.name.padEnd(12)}needs ${category.requires}`);
        }
    }
    return lines;
}
