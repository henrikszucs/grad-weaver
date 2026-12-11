// The demos' data: the first images of MNIST and of Fashion-MNIST, which the site ships in
// demos/data/ (made by src/website/demos/data.js) in the datasets' own IDX format, gzipped.
// Each file is fetched once and kept while a demo is shown; forgetData() lets them go.

import { fetched } from "./library.js";

export const DATASETS = {
    "mnist": {
        "classes": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
        "credit": "MNIST, by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, CC BY-SA 3.0"
    },
    "fashion-mnist": {
        "classes": ["T-shirt or top", "Trousers", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
        "credit": "Fashion-MNIST, by Zalando Research, MIT License"
    }
};

/** The files of a dataset's part, relative to the site. */
export function filesOf(name, part) {
    return [`demos/data/${name}-${part}-images.idx.gz`, `demos/data/${name}-${part}-labels.idx.gz`];
}

// The bytes of a file, unzipped: a host may have unzipped it already (as Content-Encoding).
async function unzipped(path) {
    const bytes = new Uint8Array(await (await fetched(path)).arrayBuffer());
    if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) {
        return bytes;
    }
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
}

// An IDX file of bytes: { shape, values }.
async function idx(path) {
    const bytes = await unzipped(path);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = view.getUint32(0);
    if (magic >>> 8 !== 0x08) {
        throw new Error(`${path} is not an IDX file of bytes.`);
    }
    const shape = Array.from({ "length": magic & 0xff }, (_, i) => view.getUint32(4 + 4 * i));
    return { shape, "values": bytes.subarray(4 + 4 * shape.length) };
}

const parts = new Map();

/**
 * A dataset's part ("train" or "test"): { images, labels, count }, the images as bytes, 784
 * each (28 x 28, row by row, 0 black to 255 white).
 */
export function partOf(name, part) {
    const key = `${name}/${part}`;
    if (!parts.has(key)) {
        const loading = (async () => {
            const [images, labels] = await Promise.all(filesOf(name, part).map(idx));
            return { "images": images.values, "labels": labels.values, "count": labels.shape[0] };
        })();
        loading.catch(() => parts.delete(key));
        parts.set(key, loading);
    }
    return parts.get(key);
}

/** Lets the parts go, when a demo's page is left: the next demo fetches them again (from the saved copy). */
export function forgetData() {
    parts.clear();
}
