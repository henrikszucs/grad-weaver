// The writers of src/formats/ against Python's own readers: an archive of writeZip() opens in
// Python's zipfile, every entry's CRC-32 checked and its data as written, and a pickle of
// writePickle() loads in Python's pickle as the value it was written of. (What Python writes, the
// readers of src/formats/ read in tests/unit/formats/.) Skipped where no Python is found, also
// under GRADWEAVER_STRICT, since only Python's standard library is needed and CI's comes with
// PyTorch's environment.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { PickleCall, PickleGlobal, PickleTuple, writePickle, writeZip } from "../../src/formats/index.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["zipfile", "pickle"], "pytorch");
const skip = problem ?? false;

// Opens the archive and loads the pickle, and prints what they hold as JSON.
const SCRIPT = `import json, pickle, sys, zipfile
folder = sys.argv[1]
with zipfile.ZipFile(folder + "/archive.zip") as zf:
    bad = zf.testzip()
    entries = {info.filename: list(zf.read(info.filename)) for info in zf.infolist()}
    offsets = [info.header_offset for info in zf.infolist()]
value = pickle.loads(open(folder + "/value.pkl", "rb").read())
print(json.dumps({"bad": bad, "entries": entries, "offsets": offsets, "value": [list(value.items()), type(value).__name__]}))
`;

test("Python's zipfile and pickle read what the writers write", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-formats-"));
    try {
        const entries = [
            { "name": "archive/data.pkl", "bytes": Uint8Array.of(1, 2, 3) },
            { "name": "archive/data/0", "bytes": new Uint8Array(300).map((_, index) => index % 256) },
            { "name": "archive/naïve", "bytes": new Uint8Array(0) }
        ];
        const chunks = [];
        for await (const chunk of writeZip(entries)) {
            chunks.push(chunk);
        }
        writeFileSync(join(folder, "archive.zip"), new Uint8Array(chunks.flatMap((chunk) => [...chunk])));
        const value = new PickleCall(new PickleGlobal("collections", "OrderedDict"), []);
        value.entries.push(["weight", new PickleTuple([1, -2, 2 ** 40, 0.25, "naïve", true, null])], ["bias", [1.5, [2, 3]]], ["big", 2n ** 80n]);
        writeFileSync(join(folder, "value.pkl"), writePickle(value));
        writeFileSync(join(folder, "read.py"), SCRIPT);

        const run = spawnSync(PYTHON, [join(folder, "read.py"), folder], { "encoding": "utf8", "timeout": 60000 });
        assert.equal(run.status, 0, run.stderr);
        const read = JSON.parse(run.stdout);
        assert.equal(read.bad, null, "every CRC-32 as Python computes it");
        assert.deepEqual(Object.keys(read.entries), entries.map(({ name }) => name));
        entries.forEach(({ name, bytes }) => assert.deepEqual(read.entries[name], [...bytes], name));
        assert.deepEqual(read.value, [[["weight", [1, -2, 2 ** 40, 0.25, "naïve", true, null]], ["bias", [1.5, [2, 3]]], ["big", 1208925819614629174706176]], "OrderedDict"]);
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
