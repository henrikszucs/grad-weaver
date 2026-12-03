// Sizes of memory as the API takes them (a Dataset's cacheMemory): a number of bytes, or a string
// of a number and a unit
// ("32MB", "1.5 GiB", "512k"). Units count in 1024s, as memory sizes usually do (Docker, Java,
// Node): "KB", "K" and "KiB" are 1024 bytes, "MB" and "MiB" 1024², and so on to "TB"; "B" or no
// unit, bytes. Case does not matter.

const UNITS = { "": 1, "B": 1, "K": 2 ** 10, "M": 2 ** 20, "G": 2 ** 30, "T": 2 ** 40 };

/** The bytes a size stands for (see above), a whole number of 0 or more; `name` for errors. */
export function bytesOf(size, name) {
    if (typeof size === "number") {
        if (!(size >= 0) || !Number.isFinite(size)) {
            throw new TypeError(`${name} is a number of bytes, 0 or more, or a size such as "32MB", not ${size}.`);
        }
        return Math.floor(size);
    }
    const match = typeof size === "string" ? /^\s*(\d+(?:\.\d+)?|\.\d+)\s*([kmgt]?)(i?b)?\s*$/i.exec(size) : null;
    if (match === null || (match[3] !== undefined && match[3].toLowerCase() === "ib" && match[2] === "")) {
        throw new TypeError(`${name} is a number of bytes, 0 or more, or a size such as "32MB" or "1.5GiB", not ${JSON.stringify(size)}.`);
    }
    return Math.floor(Number(match[1]) * UNITS[match[2].toUpperCase()]);
}
