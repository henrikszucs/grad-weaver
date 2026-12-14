// Downloads the datasets into datasets/downloads/. It runs as part of `npm run dependency`
// (src/dependency/), which passes on its options:
//
//   npm run dependency -- --datasets           every dataset that is missing (but gpt2, the
//                                              weights of 548 MB, which come only when named)
//   npm run dependency -- mnist iris           only these
//   npm run dependency -- --datasets --check   checks the hash of every downloaded file instead
//
// `npm install` does not run it: the datasets are downloaded only when asked for. The tests that
// need a missing dataset are skipped, and the examples' loaders download what they use.

import { DATASETS, USUAL } from "./sources.mjs";
import { downloadFile, fileBytes, isDownloaded, urlOf } from "./files.mjs";
import { stat } from "node:fs/promises";

const args = process.argv.slice(2);
const check = args.includes("--check");
const names = args.filter((arg) => !arg.startsWith("--"));
for (const name of names) {
    if (!DATASETS[name]) {
        console.error(`There is no dataset "${name}". The datasets: ${Object.keys(DATASETS).join(", ")}.`);
        process.exit(1);
    }
}

// A size for people: 6 KB, 4.2 MB, 162 MB.
const sizeText = (bytes) => (bytes < 1048576 ? `${Math.ceil(bytes / 1024)} KB` : `${(bytes / 1048576).toFixed(bytes < 10485760 ? 1 : 0)} MB`);
const chosen = names.length > 0 ? names : USUAL;
const failed = [];

if (check) {
    for (const name of chosen) {
        if (!(await isDownloaded(name))) {
            console.log(`  ${name}: not downloaded`);
            continue;
        }
        try {
            for (const file of DATASETS[name].files) {
                await fileBytes(name, file.name, { "download": false });
            }
            console.log(`  ${name}: intact`);
        } catch {
            console.log(`  ${name}: damaged`);
            failed.push(name);
        }
    }
} else {
    // The files that are not there with their full size, by dataset.
    const missing = new Map();
    for (const name of chosen) {
        for (const file of DATASETS[name].files) {
            const present = await stat(urlOf(name, file.name)).then((info) => info.size === file.bytes, () => false);
            if (!present) {
                missing.set(name, [...(missing.get(name) ?? []), file]);
            }
        }
    }
    const size = [...missing.values()].flat().reduce((sum, file) => sum + file.bytes, 0);
    if (missing.size > 0) {
        console.log(`Downloading ${missing.size} dataset${missing.size === 1 ? "" : "s"} (${sizeText(size)}) into datasets/downloads/: ${[...missing.keys()].join(", ")}`);
    }
    for (const [name, files] of missing) {
        try {
            for (const file of files) {
                await downloadFile(name, file.name, (line) => console.log(`  ${line}`));
            }
        } catch (error) {
            console.warn(error instanceof Error ? error.message : String(error));
            failed.push(name);
        }
    }
    const ready = chosen.length - failed.length;
    console.log(`Datasets: ${ready} of ${chosen.length} ready in datasets/downloads/.`);
}

if (failed.length > 0) {
    const message = check
        ? `Damaged: ${failed.join(", ")}. Delete their folders in datasets/downloads/ and run "npm run dependency -- ${failed.join(" ")}".`
        : `Not downloaded: ${failed.join(", ")}. Run "npm run dependency -- --datasets" to try again.`;
    console.error(message);
    process.exitCode = 1;
}
