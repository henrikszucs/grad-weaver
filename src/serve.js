// Serves the website (docs/website/) for trying it out: over HTTPS, as it will be deployed, with
// a self-signed certificate that it makes the first time and keeps in node_modules/.cache/.
//
//   npm run website                          https://localhost:8443/
//   npm run website -- --trust               makes this machine's browsers trust that certificate,
//                                            which the offline app needs (on Windows and in WSL:
//                                            Windows' store, after a dialog; elsewhere it says how)
//   npm run website -- --untrust             takes that back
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
import { CERTIFICATE_NAME, canChangeTrust, changeTrust, createWebsiteServer, namesEvery, selfSignedCertificate, thumbprint } from "./website/index.js";

const ROOT = path.resolve(import.meta.dirname, "..");
const CACHE = path.join(ROOT, "node_modules", ".cache", "gradweaver-website");
// The SHA-1 thumbprints of the certificates that --trust made trusted, one a line.
const TRUSTED = path.join(CACHE, "trusted.txt");
const USAGE = "Usage: npm run website -- [--port <n>] [--host <address>] [--http] [--cert <file> --key <file>] [--root <folder>] [--quiet] [--trust | --untrust]";

function parse(args) {
    const options = { "port": null, "host": "127.0.0.1", "http": false, "cert": null, "key": null, "root": path.join(ROOT, "docs", "website"), "quiet": false, "trust": false, "untrust": false };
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
        } else if (["--http", "--quiet", "--trust", "--untrust"].includes(arg)) {
            options[arg.slice(2)] = true;
        } else {
            throw new Error(arg === "--help" || arg === "-h" ? "" : `unknown option ${arg}`);
        }
    }
    if ((options.cert === null) !== (options.key === null)) {
        throw new Error("--cert and --key go together");
    }
    if (options.trust && options.untrust) {
        throw new Error("--trust and --untrust do not go together");
    }
    if ((options.trust || options.untrust) && (options.http || options.cert !== null)) {
        throw new Error("--trust and --untrust are for the server's own certificate: not with --http, --cert or --key");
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

// The kept certificate if it is this version's (its name), names every host and is valid for a
// week more, else a new one.
async function certificateFor(hosts) {
    const files = { "key": path.join(CACHE, "key.pem"), "cert": path.join(CACHE, "cert.pem") };
    try {
        const tls = { "key": await readFile(files.key, "utf8"), "cert": await readFile(files.cert, "utf8") };
        const x509 = new X509Certificate(tls.cert);
        if (x509.subject === `CN=${CERTIFICATE_NAME}` && namesEvery(tls.cert, hosts) && Date.parse(x509.validTo) > Date.now() + 7 * 24 * 3600 * 1000) {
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

async function trustedPrints() {
    try {
        return (await readFile(TRUSTED, "utf8")).split(/\s+/).filter(Boolean);
    } catch {
        return [];
    }
}

const log = (line) => console.log(line);
const lines = (prints) => prints.map((print) => `${print}\n`).join("");

// --trust: the exit code.
async function trust(options) {
    const hosts = hostsOf(options.host);
    const certificate = await certificateFor(hosts);
    const print = thumbprint(certificate.tls.cert);
    log(`The certificate "${CERTIFICATE_NAME}" (${path.relative(ROOT, certificate.file)}, SHA-1 ${print}), for ${hosts.join(", ")} only.`);
    if (canChangeTrust()) {
        log("Windows asks before it trusts it: answer Yes in its dialog.");
    }
    const result = changeTrust("trust", { "file": certificate.file }, log);
    if (result === "done") {
        await writeFile(TRUSTED, lines([...new Set([...await trustedPrints(), print])]));
        log("Trusted: Chrome, Edge and Firefox open the site without a warning (restart one that still warns).");
        log(certificate.made ? "The certificate is new: restart npm run website if it is running." : "npm run website -- --untrust takes it back.");
    }
    return result === "failed" ? 1 : 0;
}

// --untrust: the exit code. On Windows and in WSL it takes back what --trust did; elsewhere it
// says how to take back the current certificate.
async function untrust() {
    const recorded = await trustedPrints();
    if (!canChangeTrust()) {
        const cert = await readFile(path.join(CACHE, "cert.pem"), "utf8").catch(() => null);
        if (cert !== null) {
            changeTrust("untrust", { "print": thumbprint(cert) }, log);
        }
        return 0;
    }
    if (recorded.length === 0) {
        // The record is in node_modules/, which npm ci and npm run uninstall remove: a certificate
        // trusted before that is still in the store, and found by its name.
        log(`No certificate is recorded as trusted with --trust: nothing to take back. One trusted before node_modules/ was removed is still in the user's root store, under the name "${CERTIFICATE_NAME}"${process.platform === "win32" ? `: certutil -user -delstore Root "${CERTIFICATE_NAME}" removes it` : ""}.`);
        return 0;
    }
    const left = recorded.filter((print) => changeTrust("untrust", { print }, log) !== "done");
    await writeFile(TRUSTED, lines(left));
    return left.length === 0 ? 0 : 1;
}

let options;
try {
    options = parse(process.argv.slice(2));
} catch (error) {
    console.error(error.message ? `${error.message}\n${USAGE}` : USAGE);
    process.exit(error.message ? 1 : 0);
}
if (options.trust || options.untrust) {
    process.exit(options.trust ? await trust(options) : await untrust());
}

let tls = null;
let notes = [];
if (options.cert !== null) {
    tls = { "key": await readFile(options.key, "utf8"), "cert": await readFile(options.cert, "utf8") };
} else if (!options.http) {
    const certificate = await certificateFor(hostsOf(options.host));
    tls = certificate.tls;
    const relative = path.relative(ROOT, certificate.file);
    const trusted = await trustedPrints();
    if (trusted.includes(thumbprint(tls.cert))) {
        notes = [`The certificate (${relative}) is trusted on this machine (--trust; --untrust takes that back).`];
    } else {
        notes = [
            `The certificate is self-signed (${relative}${certificate.made ? ", made now" : ""}): a browser that does not trust it warns`,
            "before it shows the site, and registers no service worker. To try the offline app, trust it with",
            "npm run website -- --trust, give one of your own with --cert and --key (mkcert makes trusted ones),",
            "or serve plain HTTP with --http: http://localhost is a secure context too."
        ];
        if (trusted.length > 0) {
            notes.push("An earlier certificate is still trusted: --untrust takes it back.");
        }
    }
}

const server = createWebsiteServer({ "root": options.root, tls, "log": options.quiet ? null : log });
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
