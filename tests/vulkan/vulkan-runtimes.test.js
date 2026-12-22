// The Vulkan cases in Deno and Bun, whose FFIs the "vulkan" backend reaches Vulkan with as it does
// with Node's (src/backend/gpu/ffi.js): each runtime runs the groups of cases of the device,
// tensors, the compiler, element-wise work, products, and a submit's end told by the GPU's word,
// which the host reads from memory the runtime maps (tests/vulkan/vulkan-runtime.mjs), and every
// case passes, or skips for a limit of the device. Skipped where Vulkan has no device here, as the
// category's other files; where a runtime is not installed, skipped, but failed in a strict run
// (CI installs both before it runs this category).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { test } from "node:test";
import vulkan from "../../src/backend/vulkan/index.js";
import { skipOrFail } from "../helpers/strict.js";

const ROOT = path.resolve(import.meta.dirname, "../..");
const SCRIPT = "tests/vulkan/vulkan-runtime.mjs";
const GROUPS = ["device", "tensors", "compiler", "elementwise", "products", "ends"];
const RUNTIMES = { "deno": ["run", "--allow-all", SCRIPT], "bun": [SCRIPT] };

const skip = (await vulkan.isAvailable()) ? false : "no Vulkan device here";
for (const [runtime, args] of Object.entries(RUNTIMES)) {
    test(`the Vulkan cases run in ${runtime} as in Node`, { skip, "timeout": 600_000 }, (context) => {
        if (spawnSync(runtime, ["--version"], { "encoding": "utf8" }).status !== 0) {
            skipOrFail(context, `${runtime} is not installed`);
            return;
        }
        const result = spawnSync(runtime, [...args, ...GROUPS], { "cwd": ROOT, "encoding": "utf8", "maxBuffer": 64 * 2 ** 20 });
        const lines = result.stdout.trim().split("\n");
        let summary;
        try {
            summary = JSON.parse(lines.at(-1));
        } catch {
            assert.fail(`${runtime} ended without its summary (status ${result.status}):\n${result.stdout}\n${result.stderr}`);
        }
        assert.equal(summary.missing, null, `${runtime} reaches no Vulkan device: ${summary.missing}`);
        assert.equal(summary.fail, 0, lines.filter((line) => !line.startsWith("pass") && !line.startsWith("skip")).join("\n"));
        assert.ok(summary.pass >= 20, `${summary.pass} cases passed in ${runtime}`);
    });
}
