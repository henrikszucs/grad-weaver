// A small web server for the browser examples. Browsers run module scripts and workers only
// from pages served over HTTP, and WebGPU only in a secure context, which localhost is.
//
// Run it:  npm run build && node examples/getting-started/06-platforms/serve.mjs
//          then open one of the addresses it prints.
//
// It serves this repository's dist/ and examples/ folders, to this computer only. Any other
// static server works too, if it serves the repository's root folder.

import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, normalize, sep } from "node:path";

const ROOT = normalize(join(import.meta.dirname, "..", "..", ".."));
const PORT = Number(process.env.PORT ?? 8080);
// The folders it serves files from, and nothing outside them.
const SERVED = ["dist", "examples"].map((folder) => join(ROOT, folder) + sep);
const TYPES = {
    ".html": "text/html; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".map": "application/json; charset=utf-8"
};
const PAGES = ["browser-webgpu", "browser-webgl", "browser-worker"];

function send(response, status, text, headers = {}) {
    response.writeHead(status, { "Content-Type": "text/plain; charset=utf-8", ...headers });
    response.end(text);
}

const server = createServer(async (request, response) => {
    let path;
    try {
        path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
    } catch {
        send(response, 400, "Bad request");
        return;
    }
    // Browsers ask for an icon; answering "none" keeps a 404 out of the console.
    if (path === "/favicon.ico") {
        response.writeHead(204);
        response.end();
        return;
    }
    // Checked after the path is resolved, so that ".." (or "..\" on Windows) cannot leave them.
    const file = normalize(join(ROOT, path));
    if (!SERVED.some((folder) => file.startsWith(folder))) {
        send(response, 404, "Not found");
        return;
    }
    try {
        const info = await stat(file);
        if (info.isDirectory()) {
            // A folder is its index.html. Its address must end with "/", or the page's
            // relative links ("main.mjs") would point one folder too high.
            if (!path.endsWith("/")) {
                send(response, 301, "Moved", { "Location": `${path}/` });
                return;
            }
            await stat(join(file, "index.html"));
            response.writeHead(200, { "Content-Type": TYPES[".html"], "Cache-Control": "no-store" });
            createReadStream(join(file, "index.html")).pipe(response);
            return;
        }
        response.writeHead(200, { "Content-Type": TYPES[extname(file)] ?? "application/octet-stream", "Cache-Control": "no-store" });
        createReadStream(file).pipe(response);
    } catch {
        send(response, 404, "Not found");
    }
});

server.listen(PORT, "127.0.0.1", () => {
    console.log("The browser examples:");
    for (const page of PAGES) {
        console.log(`  http://localhost:${PORT}/examples/getting-started/06-platforms/${page}/`);
    }
    console.log("Stop the server with Ctrl+C.");
});
