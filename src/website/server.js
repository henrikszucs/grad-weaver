// The website's test server: serves the files of one folder (docs/website/) over HTTPS, or HTTP,
// as a static host would, so that the site can be tried as it will be deployed: its service
// worker, its manifest, offline use. npm run website (src/serve.js) starts it.
//
// Every response says "no-cache", so a browser asks again each time and an edited file shows at
// once; Last-Modified lets it get a 304 for one that has not changed. Nothing outside the folder
// is served, and neither is a file or folder whose name starts with a dot.

import { createReadStream } from "node:fs";
import { realpath, stat } from "node:fs/promises";
import { createServer as createHttpServer } from "node:http";
import { createServer as createHttpsServer } from "node:https";
import { extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { pipeline } from "node:stream";

const TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".webmanifest": "application/manifest+json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".wasm": "application/wasm"
};

// Headers of every response.
const COMMON = {
    "Cache-Control": "no-cache",
    "X-Content-Type-Options": "nosniff"
};

function send(response, status, text, headers = {}) {
    response.writeHead(status, { ...COMMON, "Content-Type": "text/plain; charset=utf-8", ...headers });
    response.end(text);
}

// The file a URL path names in `root`, or null where it would leave it or names a hidden entry.
// The path is decoded first, so that "%2e%2e" is ".." too.
export function fileOf(root, urlPath) {
    let path;
    try {
        path = decodeURIComponent(urlPath);
    } catch {
        return null;
    }
    if (path.includes("\0") || path.split(/[\\/]/).some((part) => part.startsWith("."))) {
        return null;
    }
    const file = resolve(root, `.${path.startsWith("/") ? "" : "/"}${path}`);
    return file === root || file.startsWith(root + sep) ? file : null;
}

// True where the file the system opens for `file` is in `root` under names that start with no dot:
// a Windows short name ("GIT~1" for ".git") or a link opens a file of another name.
async function isShown(root, file) {
    const [base, real] = await Promise.all([realpath(root), realpath(file)]);
    const within = relative(base, real);
    return !isAbsolute(within) && !within.split(sep).some((part) => part === ".." || part.startsWith("."));
}

async function serveFile(request, response, file, info) {
    const modified = new Date(Math.floor(info.mtimeMs / 1000) * 1000);
    const since = Date.parse(request.headers["if-modified-since"] ?? "");
    if (!Number.isNaN(since) && modified.getTime() <= since) {
        response.writeHead(304, { ...COMMON, "Last-Modified": modified.toUTCString() });
        response.end();
        return;
    }
    response.writeHead(200, {
        ...COMMON,
        "Content-Type": TYPES[extname(file).toLowerCase()] ?? "application/octet-stream",
        "Content-Length": info.size,
        "Last-Modified": modified.toUTCString()
    });
    if (request.method === "HEAD") {
        response.end();
        return;
    }
    // Closes the file too when the browser hangs up in the middle of it (pipe() leaves it open), and
    // the connection when the file cannot be read.
    pipeline(createReadStream(file), response, () => {});
}

/**
 * The request handler for the folder `root`. `log`, if given, gets one line per request.
 */
export function websiteHandler(root, { log = null } = {}) {
    const base = resolve(root);
    return async (request, response) => {
        let url;
        try {
            url = new URL(request.url ?? "/", "http://localhost");
        } catch {
            // "//" and the like, which name no address.
            send(response, 400, "Bad request");
            return;
        }
        response.on("finish", () => log?.(`${response.statusCode} ${request.method} ${url.pathname}`));
        if (request.method !== "GET" && request.method !== "HEAD") {
            send(response, 405, "Method not allowed", { "Allow": "GET, HEAD" });
            return;
        }
        const file = fileOf(base, url.pathname);
        if (file === null) {
            send(response, 404, "Not found");
            return;
        }
        try {
            const info = await stat(file);
            if (!(await isShown(base, file))) {
                send(response, 404, "Not found");
                return;
            }
            if (info.isDirectory()) {
                // A folder is its index.html, at an address that ends with "/": the page's
                // relative links would point one folder too high otherwise.
                if (!url.pathname.endsWith("/")) {
                    send(response, 301, "Moved", { "Location": `${url.pathname}/${url.search}` });
                    return;
                }
                const index = join(file, "index.html");
                await serveFile(request, response, index, await stat(index));
                return;
            }
            await serveFile(request, response, file, info);
        } catch {
            send(response, 404, "Not found");
        }
    };
}

/**
 * A server for the folder `root`: HTTPS with `tls` ({ key, cert }, PEM), plain HTTP without it.
 * It is not listening yet.
 */
export function createWebsiteServer({ root, tls = null, log = null }) {
    const handler = websiteHandler(root, { log });
    return tls === null ? createHttpServer(handler) : createHttpsServer({ "key": tls.key, "cert": tls.cert }, handler);
}
