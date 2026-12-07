// Writes the data of the website's demos (docs/website/demos/data/): the first images of MNIST
// and of Fashion-MNIST, for training and for testing in the page, in the datasets' own IDX
// format, gzipped. It reads the datasets from datasets/ (npm run dependency -- mnist
// fashion-mnist).
//
//     node src/website/demos/data.js

import { mkdir, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { gzipSync } from "node:zlib";
import { loadFashionMnist, loadMnist } from "../../../datasets/index.mjs";

const FOLDER = join(dirname(import.meta.filename), "../../../docs/website/demos/data");

// How many images of each part the page gets: about 1.8 MB for MNIST, 2.6 MB for Fashion-MNIST.
const PARTS = [
    { "name": "mnist", "load": loadMnist, "train": 10000, "test": 1000 },
    { "name": "fashion-mnist", "load": loadFashionMnist, "train": 5000, "test": 1000 }
];

// An IDX file of unsigned bytes: its magic number (0x08 for bytes, then the number of
// dimensions), the size of each dimension as a big-endian 32-bit number, and the values.
function idx(values, shape) {
    const header = new DataView(new ArrayBuffer(4 + 4 * shape.length));
    header.setUint32(0, 0x0800 + shape.length);
    shape.forEach((size, i) => header.setUint32(4 + 4 * i, size));
    const bytes = new Uint8Array(header.byteLength + values.length);
    bytes.set(new Uint8Array(header.buffer));
    bytes.set(values, header.byteLength);
    return gzipSync(bytes, { "level": 9 });
}

await mkdir(FOLDER, { "recursive": true });
for (const { name, load, ...counts } of PARTS) {
    const dataset = await load();
    for (const part of ["train", "test"]) {
        const count = counts[part];
        const images = idx(dataset[part].images.subarray(0, count * 784), [count, 28, 28]);
        const labels = idx(dataset[part].labels.subarray(0, count), [count]);
        await writeFile(join(FOLDER, `${name}-${part}-images.idx.gz`), images);
        await writeFile(join(FOLDER, `${name}-${part}-labels.idx.gz`), labels);
        console.log(`${name} ${part}: ${count} images, ${((images.length + labels.length) / 1e6).toFixed(2)} MB`);
    }
}
