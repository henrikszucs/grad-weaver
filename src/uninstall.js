// Removes every file that is not committed to git, so that the repository is as a fresh clone
// left it: node_modules/, package-lock.json, the downloaded datasets, the Python environments
// (.venvs/), and files of your own that git does not track yet. Committed files stay, also when
// they have changes, and so does a folder that is a git repository of its own, also one inside
// an untracked folder (what else that folder holds is removed).
//
//   npm run uninstall                  lists what it would remove, then asks
//   npm run uninstall -- --yes         removes it without asking
//   npm run uninstall -- --dry-run     only lists it
//
// It works only in this repository's git checkout, since only git knows what is committed.
// `npm install` brings the tools back, `npm run dependency` the datasets and the Python
// environments. It uses nothing from node_modules/, which it removes.

import { execFileSync } from "node:child_process";
import { lstat, readdir, rm } from "node:fs/promises";
import path from "node:path";
import readline from "node:readline/promises";

const ROOT = path.resolve(import.meta.dirname, "..");
const OPTIONS = ["--yes", "-y", "--dry-run"];

const args = process.argv.slice(2);
for (const arg of args) {
    if (!OPTIONS.includes(arg)) {
        console.error(`Unknown option ${arg}. The options: --yes, --dry-run.`);
        process.exit(1);
    }
}
const yes = args.includes("--yes") || args.includes("-y");
const dryRun = args.includes("--dry-run");

function git(...gitArgs) {
    return execFileSync("git", gitArgs, { "cwd": ROOT, "encoding": "utf8", "stdio": ["ignore", "pipe", "pipe"] });
}

// Only git knows what is committed, and only if this folder is the top of its own checkout
// (not, say, a copy inside another repository).
let top;
try {
    top = git("rev-parse", "--show-toplevel").trim();
} catch {
    console.error("This is not a git checkout, or git is not installed, so it is unknown which files are committed. Nothing was removed.");
    process.exit(1);
}
if (path.relative(ROOT, path.resolve(top)) !== "") {
    console.error(`The git checkout here starts at ${top}, not at ${ROOT}. Nothing was removed.`);
    process.exit(1);
}

// The paths git does not track. A folder that holds nothing tracked is one entry, ending in "/".
const untracked = (...options) => git("ls-files", "--others", "--directory", "-z", ...options).split("\0").filter((entry) => entry !== "");
const ignoredFound = untracked("--ignored", "--exclude-standard");
const othersFound = untracked("--exclude-standard");
// An untracked folder can hold an ignored one (a new folder with its own node_modules/): the
// folder is listed, and what is in it is not listed again.
const all = [...ignoredFound, ...othersFound];
const inAnother = (entry) => all.some((other) => other !== entry && other.endsWith("/") && entry.startsWith(other));
const ignored = ignoredFound.filter((entry) => !inAnother(entry));
const others = othersFound.filter((entry) => !inAnother(entry));

// What to remove of an untracked path, and its size: { size, remove: [{ entry, size }], kept,
// unread }. What cannot be looked at (`unread`) is left where it is, and so is the folder around
// it as one entry: it could hold a repository.
// A folder with a .git of its own is another repository, which git here does not look into: it
// is kept, wherever it is inside an untracked folder, and then the folder around it is not
// removed as one entry but by what else it holds. Links are counted, not followed (the path is
// looked at without the "/" that git ends a folder with, which would follow a link to a folder).
const unreadOf = (entry, error) => `${entry}: ${error instanceof Error ? error.message : String(error)}`;

async function survey(relative) {
    const target = path.join(ROOT, relative);
    const info = await lstat(target);
    if (!info.isDirectory()) {
        return { "size": info.size, "remove": [{ "entry": relative, "size": info.size }], "kept": [], "unread": [] };
    }
    if (await lstat(path.join(target, ".git")).then(() => true, () => false)) {
        return { "size": 0, "remove": [], "kept": [`${relative}/`], "unread": [] };
    }
    const inside = { "size": 0, "remove": [], "kept": [], "unread": [] };
    for (const name of await readdir(target)) {
        const part = await survey(`${relative}/${name}`).catch((error) => ({ "size": 0, "remove": [], "kept": [], "unread": [unreadOf(`${relative}/${name}`, error)] }));
        inside.size += part.size;
        inside.remove.push(...part.remove);
        inside.kept.push(...part.kept);
        inside.unread.push(...part.unread);
    }
    return inside.kept.length + inside.unread.length > 0 ? inside : { ...inside, "remove": [{ "entry": `${relative}/`, "size": inside.size }] };
}

const sizeText = (bytes) => {
    if (bytes < 1024 * 1024) {
        return `${Math.ceil(bytes / 1024)} KB`;
    }
    return bytes < 1024 ** 3 ? `${(bytes / 1024 ** 2).toFixed(1)} MB` : `${(bytes / 1024 ** 3).toFixed(2)} GB`;
};

const kept = [];
const unread = [];
const groups = [["Ignored by git:", ignored], ["Not ignored by git, so perhaps files of your own:", others]];
const remove = [];
let total = 0;
for (const [title, entries] of groups) {
    const listed = [];
    for (const entry of entries) {
        // A path that cannot be looked at is not removed: what it holds is not known.
        const found = await survey(entry.endsWith("/") ? entry.slice(0, -1) : entry).catch((error) => ({ "remove": [], "kept": [], "unread": [unreadOf(entry, error)] }));
        kept.push(...found.kept);
        unread.push(...found.unread);
        for (const part of found.remove) {
            listed.push(`  ${part.entry.padEnd(40)} ${sizeText(part.size)}`);
            remove.push(part.entry);
            total += part.size;
        }
    }
    if (listed.length > 0) {
        console.log(`${title}\n${listed.join("\n")}`);
    }
}
for (const entry of kept) {
    console.log(`Kept: ${entry} is a git repository of its own.`);
}
if (unread.length > 0) {
    console.error(`Left where it is, since it cannot be looked at:\n${unread.map((entry) => `  ${entry}`).join("\n")}`);
    process.exitCode = 1;
}
if (remove.length === 0) {
    console.log(unread.length > 0 ? "Nothing else to remove." : "Nothing to remove: every file here is committed.");
    process.exit(process.exitCode ?? 0);
}
// "this" or "these 6".
const what = remove.length === 1 ? "this" : `these ${remove.length}`;
if (dryRun) {
    console.log(`${what[0].toUpperCase()}${what.slice(1)} would be removed (${sizeText(total)}).`);
    process.exit(process.exitCode ?? 0);
}

if (!yes) {
    if (!process.stdin.isTTY) {
        console.error("Run it with --yes to remove without being asked. Nothing was removed.");
        process.exit(1);
    }
    const prompt = readline.createInterface({ "input": process.stdin, "output": process.stdout });
    const answer = await prompt.question(`Remove ${what} (${sizeText(total)})? [y/N] `);
    prompt.close();
    if (!/^y(es)?$/i.test(answer.trim())) {
        console.log("Nothing was removed.");
        process.exit(0);
    }
}

const failed = [];
for (const entry of remove) {
    try {
        // Retried a few times: on Windows a file can be locked for a moment (by an editor, say).
        await rm(path.join(ROOT, entry), { "recursive": true, "force": true, "maxRetries": 3 });
    } catch (error) {
        failed.push(`  ${entry}: ${error instanceof Error ? error.message : String(error)}`);
    }
}
if (failed.length > 0) {
    console.error(`Could not remove everything:\n${failed.join("\n")}`);
    process.exitCode = 1;
} else {
    console.log(`Removed ${remove.length} (${sizeText(total)}). "npm install" brings the tools back, "npm run dependency" the datasets and the Python environments.`);
}
