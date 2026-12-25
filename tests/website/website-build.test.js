// The website's build (src/build/website.js), in dist/website/ after npm run build: that it holds
// what the site serves, that its service worker saves its files, that its modules import only
// files it has and its pages keep their code as written; and the minifiers (src/build/minify.js) on
// their own. The built site in a browser of each engine is in tests/browser/browser-website.test.js.
// Run alone ("node --test tests/website/website-build.test.js"), nothing is built: it tests
// dist/website/ as it is, or skips.

import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join, posix, relative, resolve, sep } from "node:path";
import { test } from "node:test";
import { minifyCss, minifyHtml } from "../../src/build/minify.js";

const ROOT = resolve(import.meta.dirname, "..", "..");
const SITE = join(ROOT, "docs", "website");
const BUILT = join(ROOT, "dist", "website");
const built = existsSync(join(BUILT, "index.html")) && existsSync(join(BUILT, "sw.js"));
const skip = built ? false : "dist/website/ is missing; run \"npm run build\"";

// The files under a folder, by their paths from it with forward slashes.
function filesUnder(root, folder = "") {
    const start = join(root, folder);
    if (!existsSync(start)) {
        return [];
    }
    return readdirSync(start, { "recursive": true, "withFileTypes": true })
        .filter((entry) => entry.isFile())
        .map((entry) => relative(root, join(entry.parentPath, entry.name)).split(sep).join("/"));
}

const readBuilt = (name) => readFileSync(join(BUILT, ...name.split("/")), "utf8");

test("the minifiers keep strings, code and what white space shows", () => {
    // A comment may hold a quote; a string may hold what looks like a comment, and its spaces stay.
    const css = "/* the site's own */\na  >  b , c :hover {\n    color: red ;\n    content: \"a /* b */  c\";\n}\n";
    assert.equal(minifyCss(css), "a>b,c :hover{color:red;content:\"a /* b */  c\"}\n");
    assert.equal(minifyCss("@media (max-width: 600px) and (hover: none) {\n    .x { gap: 0 }\n}\n"),
        "@media (max-width:600px) and (hover:none){.x{gap:0}}\n");
    // A line break stays where the indentation was (white space as it was); <pre> keeps all of its own.
    const html = "<div>\n    <!-- a note -->\n    <p>Two <b>words</b>\n        here</p>\n    <pre><code>if (a) {\n\n    b(); // <!-- x -->\n}</code></pre>\n</div>\n";
    assert.equal(minifyHtml(html), "<div>\n<p>Two <b>words</b>\nhere</p>\n<pre><code>if (a) {\n\n    b(); // <!-- x -->\n}</code></pre>\n</div>\n");
});

test("the build holds every page, picture and data file of the site, and the library", { skip }, () => {
    const have = new Set(filesUnder(BUILT));
    for (const folder of ["pages", "icons", "demos"]) {
        for (const name of filesUnder(SITE, folder).filter((each) => !each.endsWith(".md"))) {
            assert.ok(have.has(name), `${name} is in dist/website/`);
        }
    }
    for (const name of ["index.html", "sw.js", "manifest.webmanifest", "css/style.css", "js/app.js"]) {
        assert.ok(have.has(name), `${name} is in dist/website/`);
    }
    assert.ok(![...have].some((name) => name.endsWith(".md")), "no README is in dist/website/");
    assert.equal(readBuilt("lib/gradweaver.mjs"), readFileSync(join(SITE, "lib", "gradweaver.mjs"), "utf8"), "the library is the site's copy");
});

test("the built service worker saves files the build has, and every page, script and stylesheet of it", { skip }, () => {
    const list = /PRECACHE=(\[[^\]]*\])/.exec(readBuilt("sw.js"));
    assert.ok(list, "the built sw.js has a PRECACHE array");
    const precache = JSON.parse(list[1]);
    for (const name of precache) {
        assert.ok(existsSync(join(BUILT, name === "./" ? "index.html" : name)), `${name}, in PRECACHE, is in dist/website/`);
    }
    for (const folder of ["pages", "js", "css", "icons"]) {
        for (const name of filesUnder(BUILT, folder)) {
            assert.ok(precache.includes(name), `${name} is in the built PRECACHE`);
        }
    }
    const index = readBuilt("index.html");
    assert.deepEqual([...index.matchAll(/href="(css\/[^"]+)"/g)].map((match) => match[1]), ["css/style.css"], "index.html links the one stylesheet");
});

test("the built modules import only files the build has", { skip }, () => {
    for (const name of filesUnder(BUILT, "js")) {
        const code = readBuilt(name);
        const imports = [...code.matchAll(/(?:\bfrom|\bimport\(?)\s*"(\.[^"]+)"/g)].map((match) => match[1]);
        for (const path of imports) {
            const target = posix.join(posix.dirname(name), path);
            assert.ok(existsSync(join(BUILT, ...target.split("/"))), `${name} imports ${path}, which is in dist/website/`);
        }
        if (name === "js/app.js") {
            assert.ok(imports.length > 0, "js/app.js imports the demos' chunks");
        }
    }
});

test("the built pages keep their code and output as written", { skip }, () => {
    const blocks = (html) => html.match(/<pre\b[\s\S]*?<\/pre>/g) ?? [];
    for (const name of filesUnder(SITE, "pages")) {
        assert.deepEqual(blocks(readBuilt(name)), blocks(readFileSync(join(SITE, ...name.split("/")), "utf8")), name);
    }
});

// Fixed bugs of the minifiers, on text no page holds yet: a comment that named a kept element began
// one, and the page up to the next comment's end went with it; a no-break space at a line's end was
// trimmed as indentation; and "/*" in a url() without quotes began a comment.
test("the minifiers keep the text beside a comment that names <pre>, a no-break space at a line's end, and a url() that holds /*", () => {
    assert.equal(minifyHtml("<!-- programs stand in <pre> -->\n<p>one</p>\n<pre>code</pre>\n    <p>kept</p>\n<!-- later -->\n<p>two</p>\n"), "<p>one</p>\n<pre>code</pre>\n<p>kept</p>\n<p>two</p>\n");
    assert.equal(minifyHtml("<p>10\u00a0\n    km</p>\n"), "<p>10\u00a0\nkm</p>\n");
    assert.equal(minifyHtml("<script>\n    a <!-- b\n</script>\n"), "<script>\n    a <!-- b\n</script>\n");
    assert.equal(minifyCss("a { background: url(img/*.png); color: red; } /* c */ b { color: blue; }"), "a{background:url(img/*.png);color:red}b{color:blue}\n");
});
