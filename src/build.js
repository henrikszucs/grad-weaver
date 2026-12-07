// Bundles src/index.js with Rollup, then minifies each bundle with UglifyJS.
// Output: dist/gradweaver.mjs (ES module) and dist/gradweaver.cjs (CommonJS),
// each with a source map that points back to the original sources; and a copy of the ES module
// for the website's demos (docs/website/lib/gradweaver.mjs), which a static host serves alone.
//
// The build is the same on every platform: the sources are read with LF line ends whatever the
// checkout has (git on Windows may check them out with CRLF), since the maps embed them. And
// dist/ is replaced only once both bundles are made, so a build that fails leaves it as it was.

import fs from "node:fs/promises";
import path from "node:path";
import { rollup } from "rollup";
// UglifyJS is a CommonJS package, so it is imported as a whole.
import UglifyJS from "uglify-js";

const ROOT = path.resolve(import.meta.dirname, "..");
const ENTRY = path.join(ROOT, "src", "index.js");
const DIST = path.join(ROOT, "dist");
const WEBSITE_LIB = path.join(ROOT, "docs", "website", "lib");

// Functions are inlined only where they have no variables of their own (`inline: 2`, not 3).
// Inlining one with variables into a loop declares them with `var` in the loop and resets them
// first (`x = void 0`), and WebKit's optimizing compiler (FTL) gets such a variable wrong where
// its mangled name is also a top-level `let` of the bundle: the "js" products, whose 4 by 4 block
// was inlined, gave NaN in WebKit after a few steps (tests/dist.test.js checks for the pattern).
const COMPRESS = { "inline": 2 };

const TARGETS = [
    // `module: true` lets UglifyJS treat the input as an ES module (implies strict mode and top-level scope).
    { file: "gradweaver.mjs", format: "es", uglify: { module: true, compress: COMPRESS } },
    // CommonJS keeps Rollup's "use strict" directive; Node wraps the file in a function, so top-level names are local.
    { file: "gradweaver.cjs", format: "cjs", uglify: { module: false, toplevel: true, compress: COMPRESS } }
];

// Reads every module with LF line ends: what Rollup bundles, and what the maps embed as the
// sources' contents, is then the same for a checkout with CRLF (tests/dist.test.js checks the maps).
const lineEnds = {
    "name": "lf-line-ends",
    "load": async (id) => (await fs.readFile(id, "utf8")).replace(/\r\n?/g, "\n")
};

// One target's bundle, minified: { file, code, map }, both texts.
async function minified(bundle, target) {
    const { output: [chunk] } = await bundle.generate({
        // Nothing is written by Rollup; `file` only makes source map paths relative to dist/.
        "file": path.join(DIST, target.file),
        "format": target.format,
        // The entry has a default export and named ones. In CommonJS the named ones are the
        // properties of what require() returns, and the default is its "default" property.
        "exports": "named",
        "sourcemap": true
    });
    const result = UglifyJS.minify({ [target.file]: chunk.code }, {
        ...target.uglify,
        "sourceMap": {
            "content": chunk.map.toString(),
            "filename": target.file,
            "includeSources": true,
            "url": `${target.file}.map`
        }
    });
    if (result.error) {
        throw result.error;
    }
    for (const warning of result.warnings || []) {
        console.warn(`uglify-js: ${warning}`);
    }
    return { "file": target.file, "code": result.code, "map": result.map };
}

async function build() {
    const bundle = await rollup({
        "input": ENTRY,
        "plugins": [lineEnds],
        "onLog": (level, log) => console.warn(`rollup ${level}: ${log.message}`)
    });
    const results = [];
    try {
        for (const target of TARGETS) {
            results.push(await minified(bundle, target));
        }
    } finally {
        await bundle.close();
    }
    // Only now, with every bundle made, is the old dist/ removed.
    await fs.rm(DIST, { "recursive": true, "force": true });
    await fs.mkdir(DIST, { "recursive": true });
    for (const { file, code, map } of results) {
        await fs.writeFile(path.join(DIST, file), code);
        await fs.writeFile(path.join(DIST, `${file}.map`), map);
        console.log(`dist/${file} (${Buffer.byteLength(code)} bytes)`);
    }
    // The website's copy, without the line that names the source map, which the site leaves out.
    const { code } = results.find((each) => each.file === "gradweaver.mjs");
    await fs.mkdir(WEBSITE_LIB, { "recursive": true });
    await fs.writeFile(path.join(WEBSITE_LIB, "gradweaver.mjs"), websiteCopy(code));
    console.log("docs/website/lib/gradweaver.mjs");
}

/** The ES module as the website serves it: without its last line, `//# sourceMappingURL=...`. */
function websiteCopy(code) {
    return code.replace(/\n\/\/# sourceMappingURL=\S+\s*$/, "\n");
}

build().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
