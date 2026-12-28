// npm run build: the library (library.js) into dist/: gradweaver.mjs, gradweaver.cjs,
// gradweaver.browser.mjs and their maps; the website (website.js) into dist/website/; and the
// website's copy of the library (the browser bundle), docs/website/lib/gradweaver.mjs, which the
// site's sources load when served as they are.
//
// Everything is made first and written last: dist/ is replaced only once the library and the
// website are both built, so a build that fails leaves it as it was.

import fs from "node:fs/promises";
import path from "node:path";
import { buildLibrary, websiteCopy } from "./library.js";
import { buildWebsite } from "./website.js";

const ROOT = path.resolve(import.meta.dirname, "..", "..");
const DIST = path.join(ROOT, "dist");
const WEBSITE = path.join(DIST, "website");
const WEBSITE_LIB = path.join(ROOT, "docs", "website", "lib");

async function build() {
    const library = await buildLibrary();
    const copy = websiteCopy(library);
    const website = await buildWebsite(copy);

    await fs.rm(DIST, { "recursive": true, "force": true });
    await fs.mkdir(DIST, { "recursive": true });
    for (const { file, code, map } of library) {
        await fs.writeFile(path.join(DIST, file), code);
        await fs.writeFile(path.join(DIST, `${file}.map`), map);
        console.log(`dist/${file} (${Buffer.byteLength(code)} bytes)`);
    }
    let bytes = 0;
    for (const [name, content] of website) {
        const file = path.join(WEBSITE, ...name.split("/"));
        await fs.mkdir(path.dirname(file), { "recursive": true });
        await fs.writeFile(file, content);
        bytes += Buffer.byteLength(content);
    }
    console.log(`dist/website/ (${website.size} files, ${bytes} bytes)`);
    await fs.mkdir(WEBSITE_LIB, { "recursive": true });
    await fs.writeFile(path.join(WEBSITE_LIB, "gradweaver.mjs"), copy);
    console.log("docs/website/lib/gradweaver.mjs");
}

build().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
