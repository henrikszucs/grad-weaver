// The website's build, for dist/website/: docs/website/ as a static host serves it, smaller.
// - The site's modules: js/app.js and what it imports, bundled by Rollup into js/app.js and a
//   chunk for each module loaded on demand (a demo), minified by UglifyJS. Every chunk is in js/,
//   so an import of a file outside it (the library, a vendored package) is written as the path
//   from js/ and left to the browser.
// - Its stylesheets: one, css/style.css, in the order index.html links them, minified; index.html
//   links it in their place.
// - index.html and the pages, without comments and indentation (minify.js), and index.html's
//   own script minified; the manifest as compact JSON; the service worker with PRECACHE listing the build's files, minified.
// - Copied: the icons, the demos' data and weights, and of the vendored packages what the site
//   loads (PRECACHE's files, what their stylesheets name) and their licenses. The library is the
//   build's own copy. Left out: the READMEs, the packages' other files.
// Text files are read with LF line ends, so that the build is the same from any checkout.

import fs from "node:fs/promises";
import path from "node:path";
import { rollup } from "rollup";
import UglifyJS from "uglify-js";
import { COMPRESS, lineEnds } from "./library.js";
import { minifyCss, minifyHtml } from "./minify.js";

const SITE = path.resolve(import.meta.dirname, "..", "..", "docs", "website");
const STYLESHEET = "css/style.css";

// The files of the site that are text; the others (pictures, fonts, data) are copied as bytes.
const TEXT = /\.(css|html|js|json|mjs|svg|txt|webmanifest)$|(^|\/)LICENSE$/;

// A file of the site, named by its path there with forward slashes.
const fileOf = (name) => path.join(SITE, ...name.split("/"));
const read = async (name) => (await fs.readFile(fileOf(name), "utf8")).replace(/\r\n?/g, "\n");
const copied = (name) => (TEXT.test(name) ? read(name) : fs.readFile(fileOf(name)));

// The files under a folder of the site, by name, sorted.
async function filesUnder(folder) {
    const entries = await fs.readdir(fileOf(folder), { "recursive": true, "withFileTypes": true });
    return entries.filter((entry) => entry.isFile())
        .map((entry) => path.relative(SITE, path.join(entry.parentPath, entry.name)).split(path.sep).join("/"))
        .sort();
}

// An import of a file outside js/ stays an import, of the path from js/, where every chunk is.
const outsideScripts = {
    "name": "site-files",
    "resolveId": (source, importer) => {
        if (!importer || !source.startsWith(".")) {
            return null;
        }
        const name = path.relative(SITE, path.resolve(path.dirname(importer), source)).split(path.sep).join("/");
        return name.startsWith("js/") ? null : { "id": `../${name}`, "external": true };
    }
};

function minified(name, code, options) {
    const result = UglifyJS.minify({ [name]: code }, { ...options, "compress": COMPRESS });
    if (result.error) {
        throw result.error;
    }
    for (const warning of result.warnings || []) {
        console.warn(`uglify-js: ${name}: ${warning}`);
    }
    return `${result.code}\n`;
}

// The site's modules, bundled and minified: [name, code] for each chunk.
async function scripts() {
    const bundle = await rollup({
        // The code playground's worker is a module of its own, which its page starts by address.
        "input": [fileOf("js/app.js"), fileOf("js/tools/playground-worker.js")],
        "plugins": [lineEnds, outsideScripts],
        "onLog": (level, log) => console.warn(`rollup ${level}: ${log.message}`)
    });
    try {
        const { output } = await bundle.generate({ "format": "es", "entryFileNames": "js/[name].js", "chunkFileNames": "js/[name].js" });
        return output.map((chunk) => [chunk.fileName, minified(chunk.fileName, chunk.code, { "module": true })]);
    } finally {
        await bundle.close();
    }
}

// The site's stylesheets as one, and index.html linking it in their place.
async function stylesheet(index) {
    const link = / *<link rel="stylesheet" href="(css\/[^"]+)">\n/g;
    const linked = [...index.matchAll(link)].map((match) => match[1]);
    const unlinked = (await filesUnder("css")).filter((name) => !linked.includes(name));
    if (unlinked.length > 0) {
        throw new Error(`index.html links no ${unlinked.join(", ")}`);
    }
    const css = (await Promise.all(linked.map(read))).map(minifyCss).join("");
    let first = true;
    const html = index.replace(link, (match) => {
        const kept = first ? match.replace(/href="[^"]+"/, `href="${STYLESHEET}"`) : "";
        first = false;
        return kept;
    });
    return { css, html };
}

// The vendored files the site loads: PRECACHE's, the files their stylesheets name by a path of
// their own (beercss's icon fonts and shapes), and each package's license.
async function vendored(precache) {
    const names = new Set(precache.filter((name) => name.startsWith("vendor/")));
    for (const name of [...names].filter((each) => each.endsWith(".css"))) {
        for (const [, url] of (await read(name)).matchAll(/url\(\s*["']?([^"')]+?)["']?\s*\)/g)) {
            if (!/^(data:|[a-z]+:\/\/|\/\/|#)/.test(url)) {
                names.add(path.posix.join(path.posix.dirname(name), url));
            }
        }
    }
    for (const name of [...names]) {
        names.add(`${name.split("/").slice(0, 2).join("/")}/LICENSE`);
    }
    return [...names].sort();
}

// The service worker, with PRECACHE listing the build's files in place of the sources'.
function worker(source, precache, built) {
    const list = [];
    for (const name of precache) {
        const kind = name.startsWith("js/") ? "js/" : name.startsWith("css/") ? "css/" : null;
        if (kind === null) {
            list.push(name);
        } else if (!list.some((each) => each.startsWith(kind))) {
            list.push(...built.filter((each) => each.startsWith(kind)));
        }
    }
    const code = source.replace(/const PRECACHE = \[[^\]]*\];/, `const PRECACHE = ${JSON.stringify(list)};`);
    if (code === source) {
        throw new Error("sw.js holds no PRECACHE array");
    }
    return minified("sw.js", code, { "module": false });
}

/** The website, built: a Map from each file's path in dist/website/ to its text or bytes. */
export async function buildWebsite(library) {
    const source = await read("sw.js");
    const precache = JSON.parse(/const PRECACHE = (\[[^\]]*\]);/.exec(source)?.[1] ?? "null");
    if (!Array.isArray(precache)) {
        throw new Error("sw.js holds no PRECACHE array");
    }
    const files = new Map();
    for (const [name, code] of await scripts()) {
        files.set(name, code);
    }
    const { css, html } = await stylesheet(await read("index.html"));
    files.set(STYLESHEET, css);
    // index.html's own script (the appearance, set before anything is drawn), minified.
    const inline = html.replace(/<script>([\s\S]*?)<\/script>/g, (_, code) => `<script>${minified("index.html", code, { "module": false }).trim()}</script>`);
    files.set("index.html", minifyHtml(inline));
    for (const name of await filesUnder("pages")) {
        files.set(name, minifyHtml(await read(name)));
    }
    files.set("manifest.webmanifest", `${JSON.stringify(JSON.parse(await read("manifest.webmanifest")))}\n`);
    const assets = [...await filesUnder("icons"), ...await filesUnder("demos"), ...await vendored(precache)];
    for (const name of assets.filter((each) => !each.endsWith(".md"))) {
        files.set(name, await copied(name));
    }
    files.set("lib/gradweaver.mjs", library);
    files.set("sw.js", worker(source, precache, [...files.keys()].sort()));
    return files;
}
