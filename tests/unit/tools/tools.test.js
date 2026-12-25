// The repository's tools that remove files. `npm run uninstall` (src/uninstall.js) acts on the
// repository its file is in, so it is never run here as it is: each test makes a git repository
// of its own in the system's temporary folder, copies the tool into it, and runs the copy there.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";

const TOOL = path.resolve(import.meta.dirname, "..", "..", "..", "src", "uninstall.js");
const hasGit = spawnSync("git", ["--version"], { "windowsHide": true }).status === 0;
const skip = hasGit ? false : "git is not installed";

// Writes a file with its folders; `relative` uses "/".
function write(root, relative, text = "x") {
    const file = path.join(root, relative);
    mkdirSync(path.dirname(file), { "recursive": true });
    writeFileSync(file, text);
}

// A repository with the tool in src/, a tracked file and an ignore rule, all committed:
// { root, outside (a folder next to it), git(...), run(...options) -> { status, output } }.
function scratchRepository() {
    // The real path: git names the checkout by it, and the tool compares (macOS's temporary
    // folder is a link, Windows's may be a short name).
    const base = realpathSync.native(mkdtempSync(path.join(tmpdir(), "gradweaver-tools-")));
    const root = path.join(base, "repository");
    const outside = path.join(base, "outside");
    const git = (cwd, ...args) => {
        const result = spawnSync("git", ["-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "core.autocrlf=false", ...args], { cwd, "encoding": "utf8", "windowsHide": true });
        assert.equal(result.status, 0, `git ${args.join(" ")}: ${result.stderr}`);
    };
    mkdirSync(path.join(root, "src"), { "recursive": true });
    copyFileSync(TOOL, path.join(root, "src", "uninstall.js"));
    write(root, "package.json", "{ \"type\": \"module\" }\n");
    write(root, ".gitignore", "node_modules/\n");
    write(root, "tracked.txt", "tracked");
    write(outside, "keep.txt", "outside the repository");
    git(root, "init", "--quiet");
    git(root, "add", "--all");
    git(root, "commit", "--quiet", "--message", "start");
    const run = (...options) => {
        const result = spawnSync(process.execPath, ["src/uninstall.js", ...options], { "cwd": root, "encoding": "utf8", "stdio": ["ignore", "pipe", "pipe"], "windowsHide": true });
        return { "status": result.status, "output": `${result.stdout}${result.stderr}` };
    };
    return { base, root, outside, git, run };
}

// What the tests leave untracked: an ignored folder, files of the user's own (a name with a
// space), a repository at the top, and repositories inside untracked folders, with files around them.
function fill({ root, git }) {
    write(root, "node_modules/tool/index.js");
    write(root, "my notes/a file.txt");
    write(root, "top-repository/work.txt");
    git(path.join(root, "top-repository"), "init", "--quiet");
    write(root, "scratch/beside.txt");
    write(root, "scratch/deep/beside.txt");
    write(root, "scratch/deep/nested repository/work.txt");
    git(path.join(root, "scratch/deep/nested repository"), "init", "--quiet");
    write(root, "scratch/other/file.txt");
}

const there = (root, relative) => existsSync(path.join(root, relative));
// True where this user can list a folder.
const readable = (folder) => {
    try {
        readdirSync(folder);
        return true;
    } catch {
        return false;
    }
};

test("npm run uninstall: --dry-run and a run without a terminal or --yes remove nothing", { skip }, () => {
    const repository = scratchRepository();
    try {
        fill(repository);
        const listed = repository.run("--dry-run");
        assert.equal(listed.status, 0, listed.output);
        assert.match(listed.output, /node_modules\//);
        assert.match(listed.output, /my notes\//);
        assert.match(listed.output, /would be removed/);
        const asked = repository.run();
        assert.equal(asked.status, 1, asked.output);
        assert.match(asked.output, /Nothing was removed/);
        const unknown = repository.run("--force");
        assert.equal(unknown.status, 1, unknown.output);
        for (const relative of ["node_modules/tool/index.js", "my notes/a file.txt", "scratch/beside.txt", "scratch/other/file.txt", "top-repository/work.txt"]) {
            assert.ok(there(repository.root, relative), `${relative} is still there`);
        }
    } finally {
        rmSync(repository.base, { "recursive": true, "force": true });
    }
});

// Fixed: only a repository at the top of an untracked entry was kept; one deeper inside an
// untracked folder was removed with the folder, which git lists as one entry.
test("npm run uninstall --yes removes what git does not track, and keeps a git repository wherever it is nested", { skip }, () => {
    const repository = scratchRepository();
    try {
        fill(repository);
        const { status, output } = repository.run("--yes");
        assert.equal(status, 0, output);
        for (const relative of ["node_modules", "my notes", "scratch/beside.txt", "scratch/deep/beside.txt", "scratch/other"]) {
            assert.ok(!there(repository.root, relative), `${relative} is removed`);
        }
        for (const relative of ["tracked.txt", "src/uninstall.js", "top-repository/work.txt", "top-repository/.git", "scratch/deep/nested repository/work.txt", "scratch/deep/nested repository/.git"]) {
            assert.ok(there(repository.root, relative), `${relative} is kept`);
        }
        assert.match(output, /Kept: top-repository\/ is a git repository of its own/);
        assert.match(output, /Kept: scratch\/deep\/nested repository\/ is a git repository of its own/);
        // Listed by what is removed around the repository, not as the whole folder.
        assert.match(output, /scratch\/beside\.txt/);
        assert.match(output, /scratch\/other\//);
        assert.doesNotMatch(output, /^ {2}scratch\/ /m);
    } finally {
        rmSync(repository.base, { "recursive": true, "force": true });
    }
});

test("npm run uninstall removes a link out of the repository, not what it points to, and does not count it", { skip }, (context) => {
    const repository = scratchRepository();
    try {
        // Larger than everything else, so that following the link shows in the size.
        write(repository.outside, "large.bin", "x".repeat(3 * 1024 * 1024));
        try {
            // A junction on Windows (which needs no rights), a symbolic link elsewhere.
            symlinkSync(repository.outside, path.join(repository.root, "link-out"), "junction");
            mkdirSync(path.join(repository.root, "folder"));
            symlinkSync(repository.outside, path.join(repository.root, "folder", "inner-link"), "junction");
        } catch (error) {
            context.skip(`links cannot be made here (${error.message})`);
            return;
        }
        const listed = repository.run("--dry-run");
        assert.equal(listed.status, 0, listed.output);
        assert.match(listed.output, /link-out/);
        assert.doesNotMatch(listed.output, /MB/, "the link's target is not counted");
        const { status, output } = repository.run("--yes");
        assert.equal(status, 0, output);
        assert.ok(!there(repository.root, "link-out") && !there(repository.root, "folder"), "the links are removed");
        assert.ok(there(repository.outside, "keep.txt") && there(repository.outside, "large.bin"), "what they point to stays");
    } finally {
        rmSync(repository.base, { "recursive": true, "force": true });
    }
});

test("npm run uninstall refuses where its folder is not the top of a git checkout", { skip }, () => {
    const repository = scratchRepository();
    try {
        // A copy of the tool in a folder inside the checkout: its own folder is not the top.
        write(repository.root, "copy/untracked.txt");
        mkdirSync(path.join(repository.root, "copy", "src"), { "recursive": true });
        copyFileSync(TOOL, path.join(repository.root, "copy", "src", "uninstall.js"));
        write(repository.root, "copy/package.json", "{ \"type\": \"module\" }\n");
        const result = spawnSync(process.execPath, ["src/uninstall.js", "--yes"], { "cwd": path.join(repository.root, "copy"), "encoding": "utf8", "windowsHide": true });
        assert.equal(result.status, 1, result.stdout);
        assert.match(result.stderr, /Nothing was removed/);
        assert.ok(there(repository.root, "copy/untracked.txt"));
    } finally {
        rmSync(repository.base, { "recursive": true, "force": true });
    }
});

// Fixed: a folder of which a part could not be looked at was removed as one entry, the
// repositories inside it too.
test("npm run uninstall leaves what it cannot look at, and still keeps the repository beside it", { skip }, (context) => {
    const repository = scratchRepository();
    const locked = path.join(repository.root, "work", "locked");
    // Nobody may list the folder: by its access list on Windows, by its mode elsewhere.
    const lock = (on) => (process.platform === "win32"
        ? spawnSync("icacls", [locked, on ? "/deny" : "/remove:d", on ? "*S-1-1-0:(RD)" : "*S-1-1-0"], { "windowsHide": true }).status === 0
        : (chmodSync(locked, on ? 0o000 : 0o755), true));
    try {
        write(repository.root, "work/beside.txt");
        write(repository.root, "work/locked/file.txt");
        write(repository.root, "work/nested/work.txt");
        repository.git(path.join(repository.root, "work/nested"), "init", "--quiet");
        if (!lock(true) || readable(locked)) {
            context.skip("this user can list a folder whatever its permissions say");
            return;
        }
        const { status, output } = repository.run("--yes");
        assert.equal(status, 1, output);
        assert.match(output, /Left where it is, since it cannot be looked at:\n {2}work\/locked/);
        assert.match(output, /Kept: work\/nested\/ is a git repository of its own/);
        assert.ok(there(repository.root, "work/nested/work.txt") && there(repository.root, "work/nested/.git"));
        assert.ok(!there(repository.root, "work/beside.txt"));
    } finally {
        lock(false);
        rmSync(repository.base, { "recursive": true, "force": true });
    }
});
