// Samples of Oxford-IIIT Pets for the zoo's U-Net, decoded and resized by Python (python/pets.py,
// with the zoo's Python: Pillow comes with torchvision), since GradWeaver decodes neither JPEG nor
// PNG, and read back as modelTest()'s batches: images channels last, normalized; and as targets
// each pixel's class (pet 0, background 1, border 2) and the same one-hot, for the Dice loss.

import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { urlOf } from "../../../datasets/files.mjs";
import { PYTORCH } from "./pytorch.js";

const SCRIPT = fileURLToPath(new URL("../python/pets.py", import.meta.url));
const ARRAYS = { "float32": Float32Array, "int32": Int32Array };

/** The classes of a trimap. */
export const CLASSES = 3;

// A file's values, little-endian, as a typed array of `dtype`.
function valuesOf(file, dtype) {
    const bytes = readFileSync(file);
    const values = new ARRAYS[dtype](bytes.byteLength / ARRAYS[dtype].BYTES_PER_ELEMENT);
    new Uint8Array(values.buffer).set(bytes);
    return values;
}

// Classes { values, shape } one-hot: [...shape, CLASSES] of 0 and 1.
function oneHot({ values, shape }) {
    const result = new Float32Array(values.length * CLASSES);
    values.forEach((value, index) => {
        result[index * CLASSES + value] = 1;
    });
    return { "values": result, "shape": [...shape, CLASSES] };
}

/**
 * Batches of Oxford-IIIT Pets at `size` x `size`, of `parts`: { part: { list ("trainval" or
 * "test"), from, to } }, the list's images from to to. Gives { part: { x, y: [classes, oneHot] } }.
 */
export function petsBatches(size, parts) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-pets-"));
    try {
        writeFileSync(join(folder, "spec.json"), JSON.stringify({ parts }));
        const archives = ["images.tar.gz", "annotations.tar.gz"].map((name) => fileURLToPath(urlOf("oxford-pets", name)));
        const env = { ...process.env, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8" };
        const run = spawnSync(PYTORCH.python, [SCRIPT, ...archives, folder, String(size), join(folder, "spec.json")], { "encoding": "utf8", "timeout": 600000, "windowsHide": true, env });
        if (run.status !== 0) {
            throw new Error(`Decoding Oxford-IIIT Pets failed (${run.error?.message ?? `status ${run.status}`}):\n${run.stderr}`);
        }
        const shapes = JSON.parse(readFileSync(join(folder, "arrays.json"), "utf8"));
        const read = (name) => ({ "values": valuesOf(join(folder, `${name}.bin`), shapes[name].dtype), "shape": shapes[name].shape });
        return Object.fromEntries(Object.keys(parts).map((part) => {
            const classes = read(`${part}-y`);
            return [part, { "x": read(`${part}-x`), "y": [classes, oneHot(classes)] }];
        }));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}
