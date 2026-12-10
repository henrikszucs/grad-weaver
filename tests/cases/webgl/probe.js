// WebGL cases: the probe of a device (src/backend/webgl/probe.js). A context that lies as WebKit's
// WebGL 1 does, saying its fragment shaders have float32 while it calculates at half precision
// (here a Proxy of a real context that rounds what it reads back), is refused in every browser
// with an error that names what it got wrong, and stays the application's.

import gw from "../../../src/index.js";
import { webgl, webgl2 } from "../../../src/backend/webgl/index.js";
import { caseList, check, rejects, toHalf } from "../webgpu/checks.js";

export const { cases, add } = caseList();

const MODULES = { webgl2, webgl };
const newCanvas = () => (typeof OffscreenCanvas === "function" ? new OffscreenCanvas(4, 4) : document.createElement("canvas"));

// A Proxy of `gl` that reports float32 (highp) in its fragment shaders and gives back what it
// reads rounded to half precision: read into an array (WebGL 1) or a pixel buffer (WebGL 2),
// texels of floats, words or bytes, each 4 bytes a float32. The rest is the context's own.
function halfPrecision(gl) {
    const round = (pixels) => {
        const values = new Float32Array(pixels.buffer, pixels.byteOffset, pixels.byteLength / 4);
        values.forEach((value, index) => {
            values[index] = toHalf(value);
        });
    };
    const lies = {
        "getShaderPrecisionFormat": () => ({ "rangeMin": 127, "rangeMax": 127, "precision": 23 }),
        "readPixels": (...args) => {
            gl.readPixels(...args);
            if (ArrayBuffer.isView(args[6])) {
                round(args[6]);
            }
        },
        "getBufferSubData": (...args) => {
            gl.getBufferSubData(...args);
            round(args[2]);
        }
    };
    return new Proxy(gl, {
        get(target, key) {
            if (Object.hasOwn(lies, key)) {
                return lies[key];
            }
            const value = Reflect.get(target, key);
            return typeof value === "function" ? value.bind(target) : value;
        }
    });
}

add("a context that reports float32 and calculates at half precision is refused, with what it got wrong, and stays the application's", async ({ backend, options }) => {
    const gl = newCanvas().getContext(backend);
    check(gl !== null, `no ${backend} context`);
    try {
        const refused = (error) => error instanceof gw.errors.DeviceRefusedError && error.backend === backend && error.resource === "lying"
            && error.shortfalls.some((line) => /^float32 multiplication: .* gave .*, not .* \(about 1\d bits of precision, where 24 are needed\)$/.test(line))
            && error.shortfalls.some((line) => line.startsWith("whole numbers up to 2^24: "))
            && error.message.includes(error.shortfalls[0]);
        await rejects(MODULES[backend].createDevice({ "resource": "lying", "device": halfPrecision(gl), options }), refused, "createDevice");
        check(!gl.isContextLost(), "the refused device lost the application's context");
        // The context itself calculates as the backend needs: refused was what it read back.
        const device = await MODULES[backend].createDevice({ "resource": "honest", "device": gl, options });
        device.destroy();
    } finally {
        gl.getExtension("WEBGL_lose_context")?.loseContext();
    }
});
