// The website (docs/website/) and its test server (npm run website: src/serve.js, src/website/):
// the self-signed certificate, the static server and its limits, and that the service worker
// keeps every file the site needs offline.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { X509Certificate, createPublicKey } from "node:crypto";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { request as httpsRequest } from "node:https";
import { join, relative, resolve, sep } from "node:path";
import { test } from "node:test";
import { CERTIFICATE_NAME, createWebsiteServer, fileOf, selfSignedCertificate, thumbprint, trustCommand } from "../src/website/index.js";

const ROOT = resolve(import.meta.dirname, "..");
const SITE = join(ROOT, "docs", "website");

function listen(server) {
    return new Promise((done) => server.listen(0, "127.0.0.1", () => done(server.address().port)));
}

// One HTTPS request that trusts `cert`: { status, headers, body }. `path` is sent as it is.
function fetchTls(port, cert, path, { method = "GET", headers = {} } = {}) {
    return new Promise((done, fail) => {
        const req = httpsRequest({ "host": "127.0.0.1", "servername": "localhost", port, path, method, headers, "ca": cert }, (response) => {
            const chunks = [];
            response.on("data", (chunk) => chunks.push(chunk));
            response.on("end", () => done({ "status": response.statusCode, "headers": response.headers, "body": Buffer.concat(chunks).toString("utf8") }));
        });
        req.on("error", fail);
        req.end();
    });
}

test("the self-signed certificate names its hosts, signs itself, and is valid for a year", () => {
    const now = new Date("2026-12-06T12:00:00Z");
    const { key, cert } = selfSignedCertificate({ "hosts": ["localhost", "127.0.0.1", "::1", "192.168.1.20", "devbox"], now });
    const x509 = new X509Certificate(cert);
    assert.equal(x509.subject, `CN=${CERTIFICATE_NAME}`);
    assert.equal(x509.issuer, x509.subject);
    // A positive serial of 16 bytes, minimal in DER: no leading zero byte, none needed.
    assert.match(x509.serialNumber, /^[4-7][0-9A-F]{31}$/);
    assert.equal(x509.subjectAltName, "DNS:localhost, IP Address:127.0.0.1, IP Address:0:0:0:0:0:0:0:1, IP Address:192.168.1.20, DNS:devbox");
    assert.ok(x509.verify(createPublicKey(key)));
    assert.equal(x509.ca, false);
    assert.deepEqual(x509.keyUsage, ["1.3.6.1.5.5.7.3.1"]);
    assert.equal(x509.checkHost("devbox"), "devbox");
    assert.equal(x509.checkIP("::1"), "::1");
    assert.equal(Date.parse(x509.validFrom), Date.parse("2026-12-05T12:00:00Z"));
    assert.equal(Date.parse(x509.validTo), Date.parse("2027-12-06T12:00:00Z"));
    // Two certificates never share a serial number or a key.
    const other = new X509Certificate(selfSignedCertificate({ now }).cert);
    assert.notEqual(other.serialNumber, x509.serialNumber);
    assert.notEqual(other.publicKey.export({ "type": "spki", "format": "der" }).toString("hex"), x509.publicKey.export({ "type": "spki", "format": "der" }).toString("hex"));
});

test("trusting the certificate: Windows' certutil on Windows and in WSL, the commands to run elsewhere", () => {
    const { cert } = selfSignedCertificate();
    const print = thumbprint(cert);
    assert.match(print, /^[0-9a-f]{40}$/);
    assert.equal(print, new X509Certificate(cert).fingerprint.replace(/:/g, "").toLowerCase());
    const file = "/home/me/grad-weaver/node_modules/.cache/gradweaver-website/cert.pem";
    const windowsPath = "\\\\wsl.localhost\\Debian\\home\\me\\cert.pem";
    assert.deepEqual(trustCommand("trust", { file, "platform": "linux", "wsl": true, windowsPath }),
        { "command": "certutil.exe", "args": ["-user", "-addstore", "Root", windowsPath] });
    assert.deepEqual(trustCommand("untrust", { print, "platform": "linux", "wsl": true }),
        { "command": "certutil.exe", "args": ["-user", "-delstore", "Root", print] });
    assert.deepEqual(trustCommand("trust", { "file": "C:\\site\\cert.pem", "platform": "win32", "wsl": false }),
        { "command": "certutil", "args": ["-user", "-addstore", "Root", "C:\\site\\cert.pem"] });
    const mac = trustCommand("trust", { file, "platform": "darwin", "wsl": false });
    assert.match(mac.manual[0], /^security add-trusted-cert .*cert\.pem"$/);
    assert.match(trustCommand("untrust", { print, "platform": "darwin", "wsl": false }).manual[0], new RegExp(`-Z ${print} `));
    const linux = trustCommand("trust", { file, "platform": "linux", "wsl": false });
    assert.ok(linux.manual.some((line) => line.includes("nssdb") && line.includes(file)));
});

test("a certificate valid past 2049 uses GeneralizedTime, which parses to the same instant", () => {
    const { cert } = selfSignedCertificate({ "now": new Date("2049-06-01T00:00:00Z"), "days": 365 });
    assert.equal(Date.parse(new X509Certificate(cert).validTo), Date.parse("2050-06-01T00:00:00Z"));
});

test("fileOf keeps a request inside the site's folder and away from hidden files", () => {
    const root = resolve("/srv/site");
    assert.equal(fileOf(root, "/"), root);
    assert.equal(fileOf(root, "/js/app.js"), join(root, "js", "app.js"));
    assert.equal(fileOf(root, "/a%20b.html"), join(root, "a b.html"));
    for (const path of ["/../secret", "/%2e%2e/secret", "/js/..%2f..%2fsecret", "/js\\..\\..\\secret", "/.git/config", "/a/.env", "/%00", "/%E0%A4%A"]) {
        assert.equal(fileOf(root, path), null, path);
    }
});

test("the test server serves the site over HTTPS, with the types and answers a static host gives", async () => {
    const tls = selfSignedCertificate();
    const server = createWebsiteServer({ "root": SITE, tls });
    const port = await listen(server);
    try {
        const home = await fetchTls(port, tls.cert, "/");
        assert.equal(home.status, 200);
        assert.equal(home.headers["content-type"], "text/html; charset=utf-8");
        assert.equal(home.headers["cache-control"], "no-cache");
        assert.match(home.body, /<link rel="manifest" href="manifest.webmanifest">/);

        const types = {
            "/manifest.webmanifest": "application/manifest+json; charset=utf-8",
            "/sw.js": "text/javascript; charset=utf-8",
            "/css/site.css": "text/css; charset=utf-8",
            "/icons/icon.svg": "image/svg+xml",
            "/vendor/beercss/material-symbols-outlined.woff2": "font/woff2"
        };
        for (const [path, type] of Object.entries(types)) {
            const response = await fetchTls(port, tls.cert, path, { "method": "HEAD" });
            assert.equal(response.status, 200, path);
            assert.equal(response.headers["content-type"], type, path);
            assert.equal(response.body, "", path);
        }

        // A file changed since the date the browser has is sent again; one that is not, is not.
        const since = (date) => ({ "headers": { "If-Modified-Since": date } });
        assert.equal((await fetchTls(port, tls.cert, "/js/app.js", since("Thu, 01 Jan 1970 00:00:00 GMT"))).status, 200);
        assert.equal((await fetchTls(port, tls.cert, "/js/app.js", since(new Date().toUTCString()))).status, 304);

        const folder = await fetchTls(port, tls.cert, "/pages?x=1");
        assert.equal(folder.status, 301);
        assert.equal(folder.headers.location, "/pages/?x=1");
        // A folder without index.html is not listed.
        assert.equal((await fetchTls(port, tls.cert, "/pages/")).status, 404);

        for (const path of ["/%2e%2e/package.json", "/..%2fpackage.json", "/nowhere.html", "/.hidden"]) {
            assert.equal((await fetchTls(port, tls.cert, path)).status, 404, path);
        }
        assert.equal((await fetchTls(port, tls.cert, "/", { "method": "POST" })).status, 405);
    } finally {
        server.close();
    }
});

test("npm run website explains its options, and refuses ones it does not have", () => {
    const run = (...args) => spawnSync(process.execPath, [join(ROOT, "src", "serve.js"), ...args], { "encoding": "utf8", "windowsHide": true, "timeout": 30000 });
    const help = run("--help");
    assert.equal(help.status, 0);
    assert.match(help.stderr, /Usage: npm run website/);
    // Refused before anything is done: --trust here would open Windows' dialog.
    const refused = [["--bogus"], ["--port", "70000"], ["--cert", "c.pem"], ["--port"], ["--trust", "--untrust"], ["--trust", "--http"], ["--untrust", "--cert", "c.pem", "--key", "k.pem"]];
    for (const args of refused) {
        const result = run(...args);
        assert.equal(result.status, 1, args.join(" "));
        assert.match(result.stderr, /Usage: npm run website/, args.join(" "));
    }
});

// The service worker's PRECACHE, read from sw.js as the JSON array it is written as.
function precache() {
    const source = readFileSync(join(SITE, "sw.js"), "utf8");
    const list = /const PRECACHE = (\[[^\]]*\]);/.exec(source);
    assert.ok(list, "sw.js has a PRECACHE array");
    return JSON.parse(list[1]);
}

function filesUnder(folder) {
    return readdirSync(join(SITE, folder), { "recursive": true, "withFileTypes": true })
        .filter((entry) => entry.isFile())
        .map((entry) => relative(SITE, join(entry.parentPath, entry.name)).split(sep).join("/"));
}

test("the service worker keeps every file of the site for offline use, and only files that exist", () => {
    const listed = precache();
    assert.equal(new Set(listed).size, listed.length, "no file is listed twice");
    for (const path of listed.filter((each) => each !== "./")) {
        assert.ok(existsSync(join(SITE, path)), `${path} exists`);
    }
    for (const path of ["pages", "js", "css", "icons"].flatMap(filesUnder)) {
        assert.ok(listed.includes(path), `${path} is in sw.js's PRECACHE`);
    }
    // What index.html loads from vendor/, and the font its stylesheet uses for every icon.
    const page = readFileSync(join(SITE, "index.html"), "utf8");
    for (const [, path] of page.matchAll(/(?:href|src)="(vendor\/[^"]+)"/g)) {
        assert.ok(listed.includes(path), `${path} is in sw.js's PRECACHE`);
    }
    assert.ok(listed.includes("vendor/beercss/material-symbols-outlined.woff2"));
    const manifest = JSON.parse(readFileSync(join(SITE, "manifest.webmanifest"), "utf8"));
    for (const icon of manifest.icons) {
        assert.ok(listed.includes(icon.src), `${icon.src} is in sw.js's PRECACHE`);
    }
});

test("every page of the documentation's navigation has its file, and every file a place in it", async () => {
    const { DOC_PAGES } = await import("../docs/website/js/routes.js");
    const files = new Set(filesUnder("pages/docs"));
    const paths = DOC_PAGES.map((page) => page.path);
    const read = (path) => readFileSync(join(SITE, "pages", "docs", `${path}.html`), "utf8");
    const idsOf = (html) => [...html.matchAll(/ id="([^"]+)"/g)].map((match) => match[1]);
    assert.equal(new Set(paths).size, paths.length);
    assert.deepEqual([...files].sort(), paths.map((path) => `pages/docs/${path}.html`).sort());
    // A subpage's address is its page's and its slug, as a section's is its page's and its id:
    // no slug may be an id of its page.
    for (const page of DOC_PAGES.filter((each) => each.parent !== null)) {
        assert.ok(!idsOf(read(page.parent.path)).includes(page.path.split("/").pop()), `${page.path} is not a section of ${page.parent.path}`);
    }
    // Each page starts with its title, which the router puts the sections' menu after, and its
    // sections have ids for their addresses (#/docs/<page>/<section>), each used once. A link
    // names a page, a subpage, or a section of either.
    for (const path of paths) {
        const html = read(path);
        assert.match(html, /^<h1[ >]/, path);
        const ids = idsOf(html);
        assert.equal(new Set(ids).size, ids.length, `${path}: ids are unique`);
        for (const [, address] of html.matchAll(/href="#\/docs\/([\w/-]+)"/g)) {
            const parts = address.split("/");
            const target = [parts.slice(0, 2).join("/"), parts[0]].find((each) => paths.includes(each) && parts.length - each.split("/").length <= 1);
            assert.ok(target !== undefined, `${path} links to ${address}`);
            const section = parts[target.split("/").length];
            if (section !== undefined) {
                assert.ok(idsOf(read(target)).includes(section), `${path} links to ${address}`);
            }
        }
    }
});

test("every demo is in a group of the Demos navigation, and #/demos/<name> names one thing", async () => {
    const { DEMO_GROUPS, DEMOS, demosOf } = await import("../docs/website/js/demos/index.js");
    const groups = DEMO_GROUPS.map((group) => group.slug);
    const slugs = DEMOS.map((demo) => demo.slug);
    assert.equal(new Set(groups).size, groups.length);
    assert.equal(new Set(slugs).size, slugs.length);
    for (const demo of DEMOS) {
        assert.ok(demo.groups.length > 0, `${demo.slug} is in a group`);
        assert.deepEqual(demo.groups.filter((group) => !groups.includes(group)), [], `${demo.slug} names groups that exist`);
    }
    assert.deepEqual(demosOf("classification").map((demo) => demo.slug), DEMOS.filter((demo) => demo.groups.includes("classification")).map((demo) => demo.slug));
    // The address of a demo, else a section of the Demos page: a group's (pages.js makes them)
    // or one of the page's own.
    const ids = [...readFileSync(join(SITE, "pages", "demos.html"), "utf8").matchAll(/ id="([^"]+)"/g)].map((match) => match[1]);
    for (const slug of slugs) {
        assert.ok(!groups.includes(slug) && !ids.includes(slug), `#/demos/${slug} is only the demo's`);
    }
    assert.deepEqual(ids.filter((id) => groups.includes(id)), [], "a group's section is not one of the page's own");
});
