// The programs of the website's pages (docs/website/pages/), mostly the lessons': a block marked
// to run (<pre><code class="language-js" data-run>) is a whole program, and the block after it
// (<pre class="output"><code>) is what it prints. Each runs as it is, with "gradweaver" taken
// from src/, and must print exactly that: the page shows only what the library does today. The
// programs seed their data, and the CPU gives the same numbers on every run, so the output is
// exact.

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative, resolve, sep } from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";
import { promisify } from "node:util";

const ROOT = resolve(import.meta.dirname, "..", "..");
const PAGES = join(ROOT, "docs", "website", "pages");
const LIBRARY = pathToFileURL(join(ROOT, "src", "index.js")).href;
const run = promisify(execFile);

const unescape = (html) => html.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, "\"").replace(/&#39;/g, "'").replace(/&amp;/g, "&");
// As the page shows a block: without the line break after <code> and before </code>.
const trim = (text) => text.replace(/^\n/, "").replace(/\n$/, "");

/** A page's programs: { code, output, line }, output null where no block follows. */
function programsOf(html) {
    const pattern = /<pre><code class="language-js" data-run>([\s\S]*?)<\/code><\/pre>(\s*<pre class="output"><code>([\s\S]*?)<\/code><\/pre>)?/g;
    return [...html.matchAll(pattern)].map((match) => ({
        "code": trim(unescape(match[1])),
        "output": match[2] === undefined ? null : trim(unescape(match[3])),
        "line": html.slice(0, match.index).split("\n").length
    }));
}

const pages = readdirSync(PAGES, { "recursive": true, "withFileTypes": true })
    .filter((entry) => entry.isFile() && entry.name.endsWith(".html"))
    .map((entry) => relative(PAGES, join(entry.parentPath, entry.name)).split(sep).join("/"))
    .sort();

test("a block marked to run is a JavaScript program, followed by its output", () => {
    for (const page of pages) {
        const html = readFileSync(join(PAGES, page), "utf8");
        assert.equal((html.match(/data-run/g) ?? []).length, programsOf(html).length, `${page}: data-run only on <pre><code class="language-js" data-run>`);
        for (const { output, line } of programsOf(html)) {
            assert.notEqual(output, null, `${page}:${line}: the program's output follows it`);
        }
    }
});

for (const page of pages) {
    const programs = programsOf(readFileSync(join(PAGES, page), "utf8"));
    if (programs.length === 0) {
        continue;
    }
    test(`the programs of ${page} print what the page shows`, { "concurrency": true }, async (context) => {
        const folder = mkdtempSync(join(tmpdir(), "gradweaver-page-"));
        context.after(() => rmSync(folder, { "recursive": true, "force": true }));
        await Promise.all(programs.map(({ code, output, line }) => context.test(`line ${line}`, async () => {
            const file = join(folder, `line-${line}.mjs`);
            writeFileSync(file, code.replaceAll("from \"gradweaver\"", `from "${LIBRARY}"`));
            const { stdout } = await run(process.execPath, [file], { "cwd": folder, "timeout": 300_000, "maxBuffer": 1 << 24 });
            assert.equal(trim(stdout), output);
        })));
    });
}
