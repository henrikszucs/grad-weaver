// Downloads the datasets into datasets/downloads/.
//
//   npm run datasets                       every dataset that is missing
//   node datasets/download.mjs mnist iris  only these
//   node datasets/download.mjs --check     checks the hash of every downloaded file instead
//
// `npm install` runs it with --install (the "prepare" script of package.json). Then a failed
// download is only a warning, so that installing works without a connection; the tests that
// need a missing dataset are skipped. `npm install --ignore-scripts` skips the downloads.

import { DATASETS } from "./sources.mjs";
import { downloadFile, fileBytes, isDownloaded, urlOf } from "./files.mjs";
import { stat } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
const install = args.includes("--install");
const check = args.includes("--check");
const names = args.filter((arg) => !arg.startsWith("--"));
for (const name of names) {
    if (!DATASETS[name]) {
        console.error(`There is no dataset "${name}". The datasets: ${Object.keys(DATASETS).join(", ")}.`);
        process.exit(1);
    }
}

// npm also runs "prepare" before `npm pack` and `npm publish`, and when another project installs
// GradWeaver from git (then the install was started outside this repository). None of them
// needs the datasets.
const repository = fileURLToPath(new URL("..", import.meta.url));
const startedIn = path.relative(repository, path.resolve(process.env.INIT_CWD ?? repository));
const startedOutside = startedIn.startsWith("..") || path.isAbsolute(startedIn);
if (install && (["pack", "publish"].includes(process.env.npm_command ?? "") || startedOutside)) {
    process.exit(0);
}

// A size for people: 6 KB, 4.2 MB, 162 MB.
const sizeText = (bytes) => (bytes < 1048576 ? `${Math.ceil(bytes / 1024)} KB` : `${(bytes / 1048576).toFixed(bytes < 10485760 ? 1 : 0)} MB`);
const chosen = names.length > 0 ? names : Object.keys(DATASETS);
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
        ? `Damaged: ${failed.join(", ")}. Delete their folders in datasets/downloads/ and run "npm run datasets".`
        : `Not downloaded: ${failed.join(", ")}. Run "npm run datasets" to try again.`;
    if (install) {
        console.warn(`Warning: ${message}`);
    } else {
        console.error(message);
        process.exitCode = 1;
    }
}
