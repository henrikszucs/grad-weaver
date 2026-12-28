// The README's programs, run as a user runs them: each block of JavaScript in README.md that
// imports "gradweaver" (the others are parts of a program), run from the repository's top, where
// that name is the package itself and its exports give dist/gradweaver.mjs; and what each prints,
// beside what its comment says: "// about 0.25" within 0.05, "// [7, 10, 15, 22]" exactly.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";
import { requireOnStrict } from "../helpers/strict.js";

const ROOT = resolve(import.meta.dirname, "..", "..");
const problem = existsSync(resolve(ROOT, "dist", "gradweaver.mjs")) ? null : "dist/ is missing; run \"npm run build\"";
const skip = problem ?? false;
requireOnStrict("dist/ is built", problem);

const readme = readFileSync(resolve(ROOT, "README.md"), "utf8").replaceAll("\r\n", "\n");
const programs = [...readme.matchAll(/```js\n([\s\S]*?)```/g)]
    .map((match) => match[1])
    .filter((code) => code.startsWith("import gw from \"gradweaver\";"));

/** The numbers of a printed typed array or of a comment's list (those between its brackets), or of the text. */
function numbersIn(text) {
    const inside = text.match(/\[([^\]]*)\]/)?.[1] ?? text;
    return (inside.match(/-?\d+(?:\.\d+)?(?:e-?\d+)?/g) ?? []).map(Number);
}

test("the README has programs to run", () => {
    assert.ok(programs.length >= 2, `${programs.length} programs`);
});

for (const [index, code] of programs.entries()) {
    const comment = code.match(/console\.log\(.*\);\s*\/\/ (.*)$/m)?.[1];
    test(`the README's program ${index + 1} runs, and prints ${comment ?? "without failing"}`, { skip }, () => {
        const run = spawnSync(process.execPath, ["--input-type=module", "--eval", code], { "cwd": ROOT, "encoding": "utf8", "timeout": 120_000 });
        assert.equal(run.status, 0, `${run.stdout}\n${run.stderr}`);
        if (comment === undefined) {
            return;
        }
        const printed = numbersIn(run.stdout);
        const said = numbersIn(comment);
        const why = `printed ${run.stdout.trim()}, where the README says ${comment}`;
        if (comment.startsWith("about ")) {
            assert.equal(printed.length, said.length, why);
            printed.forEach((value, i) => assert.ok(Math.abs(value - said[i]) <= 0.05, why));
        } else {
            assert.deepEqual(printed, said, why);
        }
    });
}
