// The downloaded files of the datasets: where they are, whether they are there, and how they
// are downloaded. Every file is checked against the SHA-256 hash in sources.mjs before it is
// saved and every time it is read, so a broken or changed file is never used.

import { createHash } from "node:crypto";
import { mkdir, readFile, rename, stat, writeFile } from "node:fs/promises";
import { completeChain, missesIssuer } from "./issuers.mjs";
import { DATASETS } from "./sources.mjs";

// The folder the files are saved in, one folder per dataset. Git ignores it.
export const DOWNLOADS = new URL("downloads/", import.meta.url);

// Files at least this large are downloaded in PARTS pieces at once: some servers limit the
// speed of each connection (the one CIFAR comes from, to about 100 KB/s).
const LARGE = 4 * 1024 * 1024;
const PARTS = 8;
// Attempts per piece before a download address is given up.
const ATTEMPTS = 3;

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");

export function datasetOf(name) {
    const dataset = DATASETS[name];
    if (!dataset) {
        throw new Error(`There is no dataset "${name}". The datasets: ${Object.keys(DATASETS).join(", ")}.`);
    }
    return dataset;
}

export function fileOf(name, fileName) {
    const file = datasetOf(name).files.find((candidate) => candidate.name === fileName);
    if (!file) {
        throw new Error(`The dataset "${name}" has no file "${fileName}".`);
    }
    return file;
}

export const urlOf = (name, fileName) => new URL(`${name}/${fileName}`, DOWNLOADS);

// Whether every file of a dataset is there with the right size. Quick: the hashes are checked
// when the files are read.
export async function isDownloaded(name) {
    for (const file of datasetOf(name).files) {
        try {
            if ((await stat(urlOf(name, file.name))).size !== file.bytes) {
                return false;
            }
        } catch {
            return false;
        }
    }
    return true;
}

// Downloads one address into memory. `progress(bytes)` is told how many bytes have arrived.
async function fetchBytes(url, file, progress) {
    if (file.bytes >= LARGE) {
        // Asks for the first byte only, to learn whether the server sends pieces of the file,
        // and where it really is after redirects.
        const probe = await fetch(url, { "headers": { "Range": "bytes=0-0" } });
        await probe.body?.cancel();
        if (probe.status === 206) {
            return fetchPieces(probe.url, file, progress);
        }
    }
    const bytes = new Uint8Array(file.bytes);
    await fetchRange(url, bytes, 0, file.bytes, { "ranged": false, progress });
    return bytes;
}

// Downloads the file in PARTS pieces at once, into one array. If one piece fails, the others
// are stopped.
async function fetchPieces(url, file, progress) {
    const bytes = new Uint8Array(file.bytes);
    const size = Math.ceil(file.bytes / PARTS);
    const pieces = Array.from({ "length": PARTS }, (_, index) => [index * size, Math.min(file.bytes, (index + 1) * size)]);
    const stop = new AbortController();
    try {
        await Promise.all(pieces.map(([start, end]) => fetchRange(url, bytes, start, end, { "ranged": true, progress, "signal": stop.signal })));
    } catch (error) {
        stop.abort();
        throw error;
    }
    return bytes;
}

/**
 * Fills bytes[start, end) from the address, asking for a range or for the whole file. A
 * connection that breaks is opened again where it stopped, up to ATTEMPTS times.
 * @param {string} url
 * @param {Uint8Array} bytes
 * @param {number} start
 * @param {number} end
 * @param {{ ranged: boolean, progress: (count: number) => void, signal?: AbortSignal }} options
 */
async function fetchRange(url, bytes, start, end, { ranged, progress, signal }) {
    let offset = start;
    for (let attempt = 1; ; attempt++) {
        try {
            const range = ranged || offset > start ? `bytes=${offset}-${end - 1}` : null;
            const response = await fetch(url, { "headers": range ? { "Range": range } : undefined, signal });
            if (!response.ok || !response.body || (range && response.status !== 206)) {
                throw new Error(`the server answered ${response.status}`);
            }
            const reader = response.body.getReader();
            for (;;) {
                const { done, value } = await reader.read();
                if (done) {
                    break;
                }
                if (offset + value.length > end) {
                    throw new Error("the file is larger than it should be");
                }
                bytes.set(value, offset);
                offset += value.length;
                progress(value.length);
            }
            if (offset !== end) {
                throw new Error("the connection ended early");
            }
            return;
        } catch (error) {
            if (attempt >= ATTEMPTS || signal?.aborted || (error instanceof Error && error.message.includes("larger"))) {
                throw error;
            }
        }
    }
}

// A file size for people: 4 KB, 1.6 MB, 25 MB.
const sizeText = (bytes) => (bytes < 1048576 ? `${Math.ceil(bytes / 1024)} KB` : `${(bytes / 1048576).toFixed(bytes < 10485760 ? 1 : 0)} MB`);

// Downloads one address, and checks the file against its hash.
async function checkedBytes(url, file, log) {
    log(`Downloading ${url} (${sizeText(file.bytes)})`);
    let received = 0;
    let reported = 0;
    const progress = (count) => {
        received += count;
        if (file.bytes >= LARGE && received - reported >= file.bytes / 10) {
            reported = received;
            log(`  ${Math.floor(received / file.bytes * 100)}%`);
        }
    };
    const bytes = await fetchBytes(url, file, progress);
    if (sha256(bytes) !== file.sha256) {
        throw new Error("the file is not the expected one (its SHA-256 differs)");
    }
    return bytes;
}

// The checked bytes of one address. Where its server leaves the issuer of its certificate out
// of its chain, that issuer is fetched from the address the certificate names (issuers.mjs),
// and the address tried again.
async function addressBytes(url, file, log) {
    try {
        return await checkedBytes(url, file, log);
    } catch (error) {
        if (!missesIssuer(error) || !(await completeChain(url).catch(() => false))) {
            throw error;
        }
        log("  its server leaves out the issuer of its certificate: fetched from the address the certificate names");
        return checkedBytes(url, file, log);
    }
}

/**
 * Downloads one file of a dataset, checks it and saves it. Tries the addresses in order.
 * `log` gets a line for each step (a tenth of a large file, a failed address, ...).
 */
export async function downloadFile(name, fileName, log = console.log) {
    const file = fileOf(name, fileName);
    const errors = [];
    for (const url of file.urls) {
        try {
            const bytes = await addressBytes(url, file, log);
            await mkdir(new URL(`${name}/`, DOWNLOADS), { "recursive": true });
            // Saved under another name first, so that an interrupted write leaves no file that
            // looks complete.
            const partial = urlOf(name, `${fileName}.partial`);
            await writeFile(partial, bytes);
            await rename(partial, urlOf(name, fileName));
            return bytes;
        } catch (error) {
            const reason = error instanceof Error ? error.message : String(error);
            errors.push(`${url}: ${reason}`);
            log(`  failed: ${reason}`);
        }
    }
    throw new Error(`Could not download ${fileName} of the dataset "${name}":\n  ${errors.join("\n  ")}`);
}

/**
 * The bytes of a file of a dataset, checked against its hash. A file that is missing or not
 * the expected one is downloaded when `download` is true (the default); otherwise this rejects
 * with an error that says how to get it.
 */
export async function fileBytes(name, fileName, { download = true } = {}) {
    const file = fileOf(name, fileName);
    try {
        // The bytes where readFile() put them, not a copy: a file of weights is hundreds of MB.
        const read = await readFile(urlOf(name, fileName));
        const bytes = new Uint8Array(read.buffer, read.byteOffset, read.byteLength);
        if (bytes.length === file.bytes && sha256(bytes) === file.sha256) {
            return bytes;
        }
    } catch {
        // Not downloaded yet.
    }
    if (!download) {
        throw new Error(`The dataset "${name}" is not downloaded. Run "npm run dependency -- ${name}" (or "npm run dependency -- --datasets" for all).`);
    }
    return downloadFile(name, fileName);
}
