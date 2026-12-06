// Serves the website (docs/website/) for trying it out: over HTTPS, as it will be deployed, with
// a self-signed certificate that it makes the first time and keeps in node_modules/.cache/.
//
//   npm run website                          https://localhost:8443/
//   npm run website -- --port 9000           another port
//   npm run website -- --host 0.0.0.0        reachable from other machines (a phone, say); the
//                                            certificate then names this machine's addresses too
//   npm run website -- --http                plain HTTP (http://localhost is a secure context too)
//   npm run website -- --cert c.pem --key k.pem   a certificate of one's own (mkcert makes trusted ones)
//   npm run website -- --root <folder>       another folder
//   npm run website -- --quiet               no line per request
//
// It uses nothing from node_modules/.

import { X509Certificate } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { hostname, networkInterfaces } from "node:os";
import path from "node:path";
import { createWebsiteServer, selfSignedCertificate } from "./website/index.js";

const ROOT = path.resolve(import.meta.dirname, "..");
const CACHE = path.join(ROOT, "node_modules", ".cache", "gradweaver-website");
const USAGE = "Usage: npm run website -- [--port <n>] [--host <address>] [--http] [--cert <file> --key <file>] [--root <folder>] [--quiet]";

function parse(args) {
    const options = { "port": null, "host": "127.0.0.1", "http": false, "cert": null, "key": null, "root": path.join(ROOT, "docs", "website"), "quiet": false };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        const value = () => {
            if (index + 1 >= args.length) {
                throw new Error(`${arg} needs a value`);
            }
            return args[++index];
        };
        if (arg === "--port") {
            options.port = Number(value());
            if (!Number.isInteger(options.port) || options.port < 0 || options.port > 65535) {
                throw new Error("--port needs a number from 0 to 65535");
            }
        } else if (arg === "--host" || arg === "--cert" || arg === "--key") {
            options[arg.slice(2)] = value();
        } else if (arg === "--root") {
            options.root = path.resolve(value());
        } else if (arg === "--http" || arg === "--quiet") {
            options[arg.slice(2)] = true;
        } else {
            throw new Error(arg === "--help" || arg === "-h" ? "" : `unknown option ${arg}`);
        }
    }
    if ((options.cert === null) !== (options.key === null)) {
        throw new Error("--cert and --key go together");
    }
    options.port ??= options.http ? 8080 : 8443;
    return options;
}

// The names and addresses the server is reached by: this machine's own, and its network
// addresses when it listens on more than the loopback.
function hostsOf(listen) {
    const hosts = ["localhost", "127.0.0.1", "::1"];
    if (!hosts.includes(listen)) {
        hosts.push(hostname());
        for (const address of Object.values(networkInterfaces()).flat()) {
            if (!address.internal && address.family === "IPv4") {
                hosts.push(address.address);
            }
        }
        if (listen !== "0.0.0.0" && listen !== "::") {
            hosts.push(listen);
        }
    }
    return [...new Set(hosts)];
}

// The kept certificate if it names every host and is valid for a week more, else a new one.
async function certificateFor(hosts) {
    const files = { "key": path.join(CACHE, "key.pem"), "cert": path.join(CACHE, "cert.pem") };
    try {
        const tls = { "key": await readFile(files.key, "utf8"), "cert": await readFile(files.cert, "utf8") };
        const x509 = new X509Certificate(tls.cert);
        const names = hosts.every((host) => (host.includes(":") || /^\d+\.\d+\.\d+\.\d+$/.test(host) ? x509.checkIP(host) : x509.checkHost(host)) !== undefined);
        if (names && Date.parse(x509.validTo) > Date.now() + 7 * 24 * 3600 * 1000) {
            return { tls, "file": files.cert, "made": false };
        }
    } catch {
        // None yet, or unreadable: make one.
    }
    const tls = selfSignedCertificate({ hosts });
    await mkdir(CACHE, { "recursive": true });
    await writeFile(files.key, tls.key, { "mode": 0o600 });
    await writeFile(files.cert, tls.cert);
    return { tls, "file": files.cert, "made": true };
}

let options;
try {
    options = parse(process.argv.slice(2));
} catch (error) {
    console.error(error.message ? `${error.message}\n${USAGE}` : USAGE);
    process.exit(error.message ? 1 : 0);
}

let tls = null;
let notes = [];
if (options.cert !== null) {
    tls = { "key": await readFile(options.key, "utf8"), "cert": await readFile(options.cert, "utf8") };
} else if (!options.http) {
    const certificate = await certificateFor(hostsOf(options.host));
    tls = certificate.tls;
    const relative = path.relative(ROOT, certificate.file);
    notes = [
        `The certificate is self-signed (${relative}${certificate.made ? ", made now" : ""}): the browser warns before it shows the site.`,
        "Browsers register no service worker on a certificate they do not trust. To try the offline app, trust",
        "that file in the browser or the system, give one of your own with --cert and --key (mkcert makes",
        "trusted ones), or serve plain HTTP with --http: http://localhost is a secure context too."
    ];
}

const server = createWebsiteServer({ "root": options.root, tls, "log": options.quiet ? null : (line) => console.log(line) });
server.on("error", (error) => {
    console.error(error.code === "EADDRINUSE" ? `Port ${options.port} is in use: choose another with --port.` : error.message);
    process.exit(1);
});
server.listen(options.port, options.host, () => {
    const scheme = tls === null ? "http" : "https";
    const port = server.address().port;
    const shown = options.host === "127.0.0.1" || options.host === "::1" ? ["localhost"] : hostsOf(options.host).filter((host) => !host.includes(":"));
    console.log(`The website, from ${path.relative(ROOT, options.root) || "."}:`);
    for (const host of shown) {
        console.log(`  ${scheme}://${host}:${port}/`);
    }
    for (const note of notes) {
        console.log(note);
    }
    console.log("Stop the server with Ctrl+C.");
});

process.on("SIGINT", () => {
    server.close();
    server.closeAllConnections?.();
    process.exit(0);
});
