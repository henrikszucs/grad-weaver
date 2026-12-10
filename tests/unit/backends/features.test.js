// The backend feature list (src/features/): that the generated tables of
// docs/architecture/backend-features.md are what the registries say now, and that the website's
// Ops pages (docs/website/pages/docs/ops/) agree with them: every op has its row, a composite op
// its mark, and a backend that runs an op another way than the others its label.

import assert from "node:assert/strict";
import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { test } from "node:test";
import { DOCUMENT, gaps, opRows, withTables } from "../../../src/features/index.js";

const PAGES = path.resolve(import.meta.dirname, "../../../docs/website/pages/docs/ops");

// What the pages show that is no op of the registry: a method of the op builder.
const NO_OPS = ["split"];
// Labels the pages have beyond gaps(), each with its reason.
const MORE_LABELS = [
    // randomNormal is lowered everywhere; on "webgl" its randomUniform runs on the host.
    "randomNormal webgl host"
];

// The rows of the Ops pages: { op, composite, labels: ["webgl host", ...] }.
async function pageRows() {
    const rows = [];
    for (const file of (await readdir(PAGES)).filter((name) => name.endsWith(".html"))) {
        const html = await readFile(path.join(PAGES, file), "utf8");
        for (const [row] of html.matchAll(/<tr><td><code>[\s\S]*?<\/tr>/g)) {
            const op = /^<tr><td><code>([A-Za-z0-9]+)/.exec(row)[1];
            const labels = [...row.matchAll(/<span class="backend (parts|host)">([a-z0-9]+) · /g)].map(([, kind, backend]) => `${backend} ${kind}`);
            rows.push({ op, file, "composite": row.includes("<span class=\"op-kind\">composite</span>"), labels });
        }
    }
    return rows;
}

test("the generated tables of backend-features.md are up to date (npm run features)", async () => {
    const text = (await readFile(DOCUMENT, "utf8")).replaceAll("\r\n", "\n");
    assert.equal(withTables(text), text, "docs/architecture/backend-features.md is stale: run npm run features");
});

test("the website's Ops pages have a row for every op, and mark the composite ones", async () => {
    const rows = await pageRows();
    const ops = opRows();
    for (const { op, composite } of ops) {
        const found = rows.filter((row) => row.op === op);
        assert.equal(found.length, 1, `${op} has ${found.length} rows on the Ops pages, not one`);
        assert.equal(found[0].composite, composite, `${op} on ${found[0].file}: its "composite" mark`);
    }
    const known = new Set([...ops.map(({ op }) => op), ...NO_OPS]);
    assert.deepEqual(rows.filter((row) => !known.has(row.op)).map((row) => row.op), [], "rows of the Ops pages that are no op");
});

test("the website's Ops pages label each backend that runs an op as its parts or on the host", async () => {
    const shown = (await pageRows()).flatMap((row) => row.labels.map((label) => `${row.op} ${label}`));
    const expected = [...gaps().map(({ op, backend, kind }) => `${op} ${backend} ${kind}`), ...MORE_LABELS];
    assert.deepEqual(shown.toSorted(), expected.toSorted());
});
