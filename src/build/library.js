// The library's build: bundles src/index.js with Rollup, then minifies each bundle with UglifyJS,
// into dist/gradweaver.mjs (ES module), dist/gradweaver.cjs (CommonJS) and dist/gradweaver.browser.mjs
// (ES module for browsers: without the desktop backends, "cuda" and "vulkan", whose stand-ins it
// holds in their place), each with a source map that points back to the original sources; and the
// website's copy of the browser bundle, without the line that names its map. index.js writes them.
//
// The build is the same on every platform: the sources are read with LF line ends whatever the
// checkout has (git on Windows may check them out with CRLF), since the maps embed them.

import fs from "node:fs/promises";
import path from "node:path";
import { rollup } from "rollup";
// UglifyJS is a CommonJS package, so it is imported as a whole.
import UglifyJS from "uglify-js";

const ROOT = path.resolve(import.meta.dirname, "..", "..");
export const ENTRY = path.join(ROOT, "src", "index.js");
const DIST = path.join(ROOT, "dist");
// The desktop backends' module, and the stand-ins the browser bundle holds in its place.
const DESKTOP = "src/backend/desktop.js";
const STAND_INS = path.join(ROOT, "src", "backend", "desktop-stand-ins.js");

// Functions are inlined only where they have no variables of their own (`inline: 2`, not 3).
// Inlining one with variables into a loop declares them with `var` in the loop and resets them
// first (`x = void 0`), and WebKit's optimizing compiler (FTL) gets such a variable wrong where
// its mangled name is also a top-level `let` of the bundle: the "js" products, whose 4 by 4 block
// was inlined, gave NaN in WebKit after a few steps (tests/package/dist.test.js checks for the pattern).
// The website's scripts are minified with the same options (website.js).
export const COMPRESS = { "inline": 2 };

export const TARGETS = [
    // `module: true` lets UglifyJS treat the input as an ES module (implies strict mode and top-level scope).
    { file: "gradweaver.mjs", format: "es", uglify: { module: true, compress: COMPRESS } },
    // CommonJS keeps Rollup's "use strict" directive; Node wraps the file in a function, so top-level names are local.
    { file: "gradweaver.cjs", format: "cjs", uglify: { module: false, toplevel: true, compress: COMPRESS } },
    // For browsers (`browser`: bundled with desktopStandIns): the ES module without "cuda" and "vulkan".
    { file: "gradweaver.browser.mjs", format: "es", browser: true, uglify: { module: true, compress: COMPRESS } }
];

// Reads every module with LF line ends: what Rollup bundles, and what the maps embed as the
// sources' contents, is then the same for a checkout with CRLF (tests/package/dist.test.js checks the maps).
export const lineEnds = {
    "name": "lf-line-ends",
    "load": async (id) => (await fs.readFile(id, "utf8")).replace(/\r\n?/g, "\n")
};

// A file's path relative to the repository's root, with "/" between folders, whatever the case of
// a drive letter on Windows (path.relative() compares them without it).
const inRepository = (file) => path.relative(ROOT, file).split(path.sep).join("/");

/**
 * The browser bundle's plugin: where a relative import resolves to the desktop backends' module
 * (src/backend/desktop.js), it gives their stand-ins (src/backend/desktop-stand-ins.js), so that
 * nothing of "cuda" and "vulkan" is bundled, and the map names the file that is.
 */
export const desktopStandIns = {
    "name": "desktop-stand-ins",
    "resolveId": (source, importer) => (importer !== undefined && source.startsWith(".") && inRepository(path.resolve(path.dirname(importer), source)) === DESKTOP ? STAND_INS : null)
};

/**
 * Rollup's output options of a target ({ file, format }): what both bundles are generated with
 * (tests/unit/tools/build.test.js bundles with them too).
 */
export function outputOf(target) {
    return {
        // Nothing is written by Rollup; `file` only makes source map paths relative to dist/.
        "file": path.join(DIST, target.file),
        "format": target.format,
        // The entry has a default export and named ones. In CommonJS the named ones are the
        // properties of what require() returns, and the default is its "default" property.
        "exports": "named",
        "sourcemap": true,
        // The codecs of src/formats/ are imported dynamically (src/formats/load.js), so that they can
        // become a bundle of their own; until then they stay inside this one.
        "inlineDynamicImports": true
    };
}

// One target's bundle, minified: { file, code, map }, both texts.
async function minified(bundle, target) {
    const { output: [chunk] } = await bundle.generate(outputOf(target));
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

// The entry bundled with `plugins`, minified for each of `targets`: [{ file, code, map }].
async function bundled(plugins, targets) {
    const bundle = await rollup({
        "input": ENTRY,
        "plugins": [...plugins, lineEnds],
        "onLog": (level, log) => console.warn(`rollup ${level}: ${log.message}`)
    });
    const results = [];
    try {
        for (const target of targets) {
            results.push(await minified(bundle, target));
        }
    } finally {
        await bundle.close();
    }
    return results;
}

/** Every bundle, minified: [{ file, code, map }], to be written into dist/. */
export async function buildLibrary() {
    return [
        ...await bundled([], TARGETS.filter((target) => !target.browser)),
        ...await bundled([desktopStandIns], TARGETS.filter((target) => target.browser))
    ];
}

/** The browser bundle as the website serves it: without its last line, `//# sourceMappingURL=...`. */
export function websiteCopy(results) {
    const { code } = results.find((each) => each.file === "gradweaver.browser.mjs");
    return code.replace(/\n\/\/# sourceMappingURL=\S+\s*$/, "\n");
}
