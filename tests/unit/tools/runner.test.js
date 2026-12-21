// The test runner's choosing (tests/run.js, through tests/runner/): its arguments read into a plan,
// and changed paths into the tests they can have touched, on lists made up here; and that the
// categories and the table of tests/categories.js name tests that exist. No test runs here.

import assert from "node:assert/strict";
import { test } from "node:test";
import { CATEGORIES, COVERS } from "../../categories.js";
import { changedPicks, filesOfTarget } from "../../runner/changed.js";
import { parseArguments, planRun, runsOf, summaryLines, testArguments } from "../../runner/plan.js";
import { listTestFiles } from "../../runner/repository.js";

const FILES = [
    "unit/core/dtype.test.js", "unit/layers/layers.test.js", "unit/layers/layers-conv.test.js", "unit/backends/webgl.test.js",
    "unit/tools/dataset-readers.test.js", "conformance/conformance.test.js", "gpu/webgpu-kernels.test.js", "vulkan/vulkan-device.test.js", "cuda/cuda-device.test.js",
    "browser/browser.test.js", "browser/browser-webgl.test.js", "browser/browser-webgpu.test.js",
    "reference/keras-conv.test.js", "zoo/resnet18.test.js", "datasets/datasets.test.js", "package/dist.test.js",
    "website/website.test.js", "website/website-demos.test.js"
];
const DEVELOPMENT = FILES.filter((file) => file.startsWith("unit/") || file.startsWith("conformance/"));
const plan = (args, changed = null) => planRun(parseArguments(args), FILES, CATEGORIES, changed);

test("the arguments: names, the runner's options, and node --test's, which go through", () => {
    assert.deepEqual(parseArguments([]), { "names": [], "changed": false, "all": false, "wasm": false, "list": false, "noBuild": false, "help": false, "passThrough": [] });
    const options = parseArguments(["unit", "--wasm", "--test-name-pattern", "matmul", "gpu", "--test-only", "--no-build"]);
    assert.deepEqual(options.names, ["unit", "gpu"]);
    assert.deepEqual(options.passThrough, ["--test-name-pattern", "matmul", "--test-only"]);
    assert.ok(options.wasm && options.noBuild && !options.all);
    assert.deepEqual(parseArguments(["--test-reporter=dot", "--", "--whatever", "x"]).passThrough, ["--test-reporter=dot", "--whatever", "x"]);
    assert.throws(() => parseArguments(["--chnaged"]), /unknown option --chnaged: the runner takes --changed, --all/);
});

test("npm test runs the development set, without a build, and says what it left out", () => {
    const { files, build, leftOut } = plan([]);
    assert.deepEqual(files, DEVELOPMENT);
    assert.equal(build, false);
    assert.deepEqual(leftOut.map((category) => category.name), ["gpu", "vulkan", "cuda", "browser", "reference", "zoo", "datasets", "package", "website"]);
    const lines = summaryLines(plan([]), CATEGORIES, 12.34);
    assert.equal(lines[0], "Ran unit (5 files), conformance (1 file) in 12.3 s.");
    assert.ok(lines.some((line) => /^ {4}gpu +needs a WebGPU adapter/.test(line)), lines.join("\n"));
});

test("names pick categories, folders and files below tests/, in the categories' order, and build where one tests dist/", () => {
    assert.deepEqual(plan(["unit/layers"]).files, ["unit/layers/layers.test.js", "unit/layers/layers-conv.test.js"]);
    assert.deepEqual(plan(["tests/unit/layers/", "conformance"]).files, plan(["conformance", "unit\\layers"]).files);
    assert.deepEqual(plan(["unit/core/dtype.test.js"]).files, ["unit/core/dtype.test.js"]);
    assert.equal(plan(["gpu"]).build, false);
    assert.equal(plan(["package"]).build, true);
    assert.equal(plan(["package", "--no-build"]).build, false);
    assert.throws(() => plan(["units"]), /"units" names no tests below tests\/; the categories: unit, conformance, gpu, vulkan, cuda, browser, reference, zoo, datasets, package, website/);
    assert.throws(() => plan(["helpers"]), /names no tests/);
});

test("--all runs every category after a build; --wasm leaves out what the CPU backend does not change, and never builds", () => {
    const all = plan(["--all"]);
    assert.deepEqual(all.files, FILES);
    assert.ok(all.build);
    const wasm = plan(["--all", "--wasm"]);
    assert.equal(wasm.build, false);
    assert.deepEqual(wasm.files.filter((file) => !FILES.slice(0, 7).includes(file)), ["reference/keras-conv.test.js", "datasets/datasets.test.js", "website/website-demos.test.js"]);
    assert.deepEqual(wasm.wasmLeftOut, ["vulkan", "cuda", "browser", "zoo", "package", "website but website-demos.test.js"]);
    assert.deepEqual(wasm.leftOut, []);
    assert.deepEqual(plan(["--wasm"]).files, DEVELOPMENT);
});

// The picks of --changed for made-up changes, with made-up imports among the files of tests/.
const IMPORTERS = new Map([
    ["tests/helpers/layer-models.js", new Set(["tests/unit/layers/layers-conv.test.js", "tests/reference/keras-conv.test.js"])],
    ["tests/cases/webgl/index.js", new Set(["tests/browser/pages/run-webgl-cases.js"])],
    ["tests/helpers/strict.js", new Set(["tests/helpers/python.js"])],
    ["tests/helpers/python.js", new Set(["tests/reference/keras-conv.test.js", "tests/bench/shared/references.mjs"])]
]);
const picks = (changed, exists = () => true) => changedPicks(changed, { "files": FILES, "categories": CATEGORIES, "covers": COVERS, "importers": IMPORTERS, exists });

test("--changed: a source file runs what the table says, a path of src/ it does not know the development set, a document nothing", () => {
    const layers = picks(["src/layers/conv.js", "src/layers/dense.js"]);
    assert.deepEqual([...layers.files].sort(), ["reference/keras-conv.test.js", "unit/layers/layers-conv.test.js", "unit/layers/layers.test.js", "zoo/resnet18.test.js"]);
    assert.deepEqual(layers.lines, ["    src/layers/ (2 paths): unit (3), reference (1), zoo (1)"]);
    assert.deepEqual([...picks(["src/backend/webgl/device/index.js"]).files].sort(), ["browser/browser-webgl.test.js", "unit/backends/webgl.test.js"]);
    assert.deepEqual([...picks(["src/somewhere-new/index.js"]).files].sort(), [...DEVELOPMENT].sort());
    const documents = picks(["README.md", "docs/plans/a.md", "examples/x/y.mjs", "LICENSE"]);
    assert.equal(documents.files.size, 0);
    assert.deepEqual(documents.lines, ["    *.md (2 paths): nothing (documents)", "    examples/: nothing (examples: CI runs those that train in seconds)", "    LICENSE: nothing (no tests cover it)"]);
});

test("--changed: a test runs itself, a helper what imports it at any remove, a page its folder's tests, and a deleted test nothing", () => {
    assert.deepEqual([...picks(["tests/unit/core/dtype.test.js"]).files], ["unit/core/dtype.test.js"]);
    assert.deepEqual([...picks(["tests/helpers/strict.js"]).files], ["reference/keras-conv.test.js"]);
    assert.deepEqual([...picks(["tests/helpers/layer-models.js"]).files].sort(), ["reference/keras-conv.test.js", "unit/layers/layers-conv.test.js"]);
    assert.deepEqual([...picks(["tests/cases/webgl/index.js"]).files].sort(), ["browser/browser-webgl.test.js", "browser/browser-webgpu.test.js", "browser/browser.test.js"]);
    assert.deepEqual([...picks(["tests/helpers/on-wasm.js"]).files].sort(), [...DEVELOPMENT].sort());
    assert.equal(picks(["tests/unit/gone.test.js"], () => false).files.size, 0);
    assert.equal(picks(["tests/bench/training/train.mjs"]).files.size, 0);
});

test("every category has tests, and every target of the table names tests that exist", () => {
    const files = listTestFiles(CATEGORIES);
    for (const category of CATEGORIES) {
        assert.ok(filesOfTarget(category.name, files).length > 0, `tests/${category.name}/ has tests`);
        for (const file of Array.isArray(category.wasm) ? category.wasm : []) {
            assert.ok(files.includes(`${category.name}/${file}`), `${category.name}/${file} exists`);
        }
    }
    for (const entry of COVERS) {
        for (const target of entry.run) {
            assert.ok(filesOfTarget(target, files).length > 0, `${entry.prefix}: ${target} names tests`);
        }
    }
});

test("runsOf: the files of a category that limits how many run at once (the zoo's) take a run of their own, after the others", () => {
    const zoo = FILES.filter((file) => file.startsWith("zoo/"));
    const runs = runsOf(["unit/tools/runner.test.js", ...zoo, "conformance/conformance.test.js"], CATEGORIES);
    assert.deepEqual(runs, [
        { "files": ["unit/tools/runner.test.js", "conformance/conformance.test.js"], "concurrency": null },
        { "files": zoo, "concurrency": 2 }
    ]);
    assert.deepEqual(runsOf(["unit/tools/runner.test.js"], CATEGORIES), [{ "files": ["unit/tools/runner.test.js"], "concurrency": null }]);
    assert.deepEqual(runsOf(zoo.slice(0, 1), CATEGORIES), [{ "files": zoo.slice(0, 1), "concurrency": 2 }]);
});

test("testArguments: each test within ten minutes unless given a limit, each file's process ended with its tests, the run's limit of files, then node --test's options", () => {
    assert.deepEqual(testArguments(parseArguments([]), { "files": [], "concurrency": null }), ["--test", "--test-timeout=600000", "--test-force-exit"]);
    assert.deepEqual(testArguments(parseArguments(["--wasm", "--test-timeout=1000", "--test-only"]), { "files": [], "concurrency": 2 }),
        ["--import", "./tests/helpers/on-wasm.js", "--test", "--test-force-exit", "--test-concurrency=2", "--test-timeout=1000", "--test-only"]);
});
