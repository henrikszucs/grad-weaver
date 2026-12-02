// What the pages of the browser benchmarks share (browser-page.mjs, browser-profile-page.mjs):
// the samples of a benchmark, as browser-server.mjs serves them, and the name of the WebGL
// renderer.

// The samples of a benchmark (see samplesOf() in workloads.mjs), from browser-server.mjs's payloadOf().
export async function samplesOf(name) {
    const buffer = await (await fetch(`/bench-samples/${name}`)).arrayBuffer();
    const length = new DataView(buffer).getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
    let offset = 4 + Math.ceil(length / 4) * 4;
    const take = (kind, count) => {
        const array = new (kind === "int32" ? Int32Array : Float32Array)(buffer, offset, count);
        offset += count * 4;
        return array;
    };
    const read = (count) => {
        const xs = take(header.x, count * header.xSize);
        const ys = take(header.y, count * header.ySize);
        return Array.from({ "length": count }, (_, index) => ({
            "x": xs.subarray(index * header.xSize, (index + 1) * header.xSize),
            "y": ys.subarray(index * header.ySize, (index + 1) * header.ySize)
        }));
    };
    const train = read(header.trainCount);
    return { "shape": header.shape, "outputs": header.outputs, "kind": header.kind, "train": (count) => train.slice(0, count), "test": read(header.testCount) };
}

// The renderer of WebGL in this browser, as it names itself.
export function rendererName() {
    const gl = document.createElement("canvas").getContext("webgl2") ?? document.createElement("canvas").getContext("webgl");
    if (!gl) {
        return "none";
    }
    const info = gl.getExtension("WEBGL_debug_renderer_info");
    const name = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return name;
}
