// The scratch memory of a plan's kernels on a WebGL device (WebGlDevice.allocateScratch()). Kernels
// run one after another and use their textures only while they run, writing each before reading
// it, so they share them. On "webgl2", textures of one kind of texel and one width are
// interchangeable whatever their height, since a GLSL ES 3.00 shader finds a texel from the width
// alone (textureLayout() in textures.js; every count that gives a width gives it, the largest of
// them too); GLSL ES 1.00 reads at coordinates divided by the height too, so on "webgl" they share
// a size. A kernel's textures of a class take the shared ones of that class in turn (a kernel
// with two takes two), all of them as large as the class's largest user needs: a draw into
// several textures needs them of one size (WebGL 2 keeps WebGL 1's rule there, unlike OpenGL ES
// 3.0). A draw into a texture taller than its results ends the extra pixels at once.

import { bytesPerValue, textureLayout } from "./textures.js";

/**
 * Shares the textures that `requests` ask for ([{ byteLength, layout }], layout as allocate()
 * takes it: none, { packed: true } or { parts: [{ byteLength, packed }, ...] }) on a device whose
 * `target` is { version, texels, maxTextureSize }; `allocate(byteLength, layout)` makes a
 * texture, and `free(buffer)` frees one (those made before one that fails). Returns { buffers: one per request (a texture, or { parts }), owned: the textures,
 * bytes: theirs }.
 */
export function shareScratch(requests, { version, texels, maxTextureSize }, allocate, free) {
    // "kind width slot" -> { kind, packed, size: "kind width", count, buffer }
    const shared = new Map();
    const keys = requests.map(({ byteLength, layout = {} }) => {
        const taken = new Map();
        return (layout.parts ?? [{ byteLength, "packed": layout.packed ?? false }]).map((part) => {
            const packed = part.packed ?? false;
            const kind = packed && texels === "words" ? "words4" : texels;
            const count = Math.ceil(part.byteLength / bytesPerValue(kind));
            const { width, height } = textureLayout(count, maxTextureSize);
            const kindAndSize = `${kind} ${width}${version === 1 ? ` ${height}` : ""}`;
            const slot = taken.get(kindAndSize) ?? 0;
            taken.set(kindAndSize, slot + 1);
            const key = `${kindAndSize} ${slot}`;
            const entry = shared.get(key) ?? { kind, packed, "size": kindAndSize, "count": 0, "buffer": null };
            entry.count = Math.max(entry.count, count);
            shared.set(key, entry);
            return key;
        });
    });
    const entries = [...shared.values()];
    const largest = new Map();
    for (const entry of entries) {
        largest.set(entry.size, Math.max(largest.get(entry.size) ?? 0, entry.count));
    }
    try {
        for (const entry of entries) {
            entry.count = largest.get(entry.size);
            entry.buffer = allocate(entry.count * bytesPerValue(entry.kind), entry.packed ? { "packed": true } : {});
        }
    } catch (error) {
        // None is kept where one could not be made.
        entries.filter((entry) => entry.buffer !== null).forEach((entry) => free(entry.buffer));
        throw error;
    }
    return {
        "buffers": keys.map((parts, k) => (requests[k].layout?.parts ? { "parts": parts.map((key) => shared.get(key).buffer) } : shared.get(parts[0]).buffer)),
        "owned": entries.map((entry) => entry.buffer),
        "bytes": entries.reduce((sum, entry) => sum + entry.count * bytesPerValue(entry.kind), 0)
    };
}
