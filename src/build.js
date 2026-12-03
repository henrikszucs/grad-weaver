// Bundles src/index.js with Rollup, then minifies each bundle with UglifyJS.
// Output: dist/gradweaver.mjs (ES module) and dist/gradweaver.cjs (CommonJS),
// each with a source map that points back to the original sources.

import fs from "node:fs/promises";
import path from "node:path";
import { rollup } from "rollup";
// UglifyJS is a CommonJS package, so it is imported as a whole.
import UglifyJS from "uglify-js";

const ROOT = path.resolve(import.meta.dirname, "..");
const ENTRY = path.join(ROOT, "src", "index.js");
const DIST = path.join(ROOT, "dist");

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

async function build() {
    const bundle = await rollup({
        "input": ENTRY,
        "onLog": (level, log) => console.warn(`rollup ${level}: ${log.message}`)
    });

    try {
        await fs.rm(DIST, { "recursive": true, "force": true });
        await fs.mkdir(DIST, { "recursive": true });

        for (const target of TARGETS) {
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

            await fs.writeFile(path.join(DIST, target.file), result.code);
            await fs.writeFile(path.join(DIST, `${target.file}.map`), result.map);
            console.log(`dist/${target.file} (${Buffer.byteLength(result.code)} bytes)`);
        }
    } finally {
        await bundle.close();
    }
}

build().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
