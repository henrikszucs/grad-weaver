// Finding WebGL and opening a context for a backend: WebGL 2 for "webgl2", WebGL 1 for "webgl", on
// an OffscreenCanvas where the runtime has one (also in a worker), else on a canvas element of the
// page; or taking the application's own (the `device` option). Node has neither, so there both
// backends say they are not available. And the errors a context reports for work (contextError()).

import { OutOfMemoryError, ResourceLostError } from "../../errors.js";

// What each version needs: float32 in fragment shaders (highp), which WebGL 1 does not promise,
// and no extension (device/textures.js): WebGL 2's textures hold 32-bit words, which it renders
// to; WebGL 1's hold floats where it renders to float textures (OES_texture_float and
// WEBGL_color_buffer_float), and the bytes of floats where it does not. The extensions each
// version uses where it has them:
const VERSIONS = {
    "2": { "name": "webgl2", "extensions": ["KHR_parallel_shader_compile"] },
    "1": { "name": "webgl", "extensions": ["OES_texture_float", "WEBGL_color_buffer_float", "KHR_parallel_shader_compile", "WEBGL_draw_buffers", "OES_vertex_array_object"] }
};

// The context only computes: nothing of it is shown. Its power preference is the resource's
// (listContexts()), high-performance by default.
const ATTRIBUTES = {
    "alpha": false,
    "antialias": false,
    "depth": false,
    "stencil": false,
    "premultipliedAlpha": false,
    "preserveDrawingBuffer": false,
    "powerPreference": "high-performance"
};

// Renderers that draw on the CPU, where "wasm" is faster: "auto" passes over WebGL there.
const SOFTWARE = /SwiftShader|llvmpipe|softpipe|lavapipe|Basic Render|Software/i;

function newCanvas() {
    if (typeof OffscreenCanvas === "function") {
        return new OffscreenCanvas(1, 1);
    }
    if (typeof document === "object" && document !== null && typeof document.createElement === "function") {
        return document.createElement("canvas");
    }
    return null;
}

// Frees a context now, rather than when it is collected: browsers keep only a few at once.
export function closeContext(gl) {
    gl.getExtension("WEBGL_lose_context")?.loseContext();
}

// What gl.getError() gives once a context is lost (WEBGL_lose_context's CONTEXT_LOST_WEBGL).
const CONTEXT_LOST = 0x9242;

/**
 * The error a context reports for the work of resource `resource` since it was last asked, or
 * null: ResourceLostError where the context was lost meanwhile, OutOfMemoryError (with
 * `allocated`, the bytes allocated meanwhile), or an Error with the codes; `own` false for the
 * application's context, whose error it may be. gl.getError() gives one flag a call, and a context
 * keeps one of each kind: all of them are taken, so that none is left to fail later work.
 */
export function contextError(gl, resource, own, allocated) {
    const codes = new Set();
    for (let status = gl.getError(); status !== gl.NO_ERROR && codes.size < 8; status = gl.getError()) {
        codes.add(status);
    }
    if (codes.size === 0) {
        return null;
    }
    if (codes.has(CONTEXT_LOST) || gl.isContextLost()) {
        return new ResourceLostError(resource, "the WebGL context was lost");
    }
    if (codes.has(gl.OUT_OF_MEMORY)) {
        return new OutOfMemoryError(resource, allocated, allocated === 0 ? { "reason": "the GPU ran out of memory for its work" } : {});
    }
    const listed = [...codes].map((code) => `0x${code.toString(16)}`).join(", ");
    return new Error(`WebGL reported error ${listed} for work of resource "${resource}"${own ? "" : ", in the application's context: the error may be the application's"}.`);
}

// Calls `lost()` when the context of `context` (openContext(), applicationContext()) is lost, until
// the function it returns is called. The event's default stays: a device does not restore its
// context (its textures and programs are gone with it; the resource is added again), and
// whether the application's is restored is the application's decision.
export function onContextLost(context, lost) {
    const listener = () => lost();
    context.canvas?.addEventListener?.("webglcontextlost", listener);
    return () => context.canvas?.removeEventListener?.("webglcontextlost", listener);
}

/**
 * A context of a WebGL version (2 or 1) with what the backend needs, opened for it, or null where
 * there is none: { gl, canvas, version, own, extensions, renderer, software, rendersFloats, limits:
 * { maxTextureSize, maxTextureUnits, maxDrawBuffers } }. `own` is true (the context is the
 * device's to close); `extensions` maps the name of each one it has of those the backend uses to
 * its object; `rendersFloats` is true where WebGL 1 renders to float textures.
 */
export function openContext(version, powerPreference = "high-performance") {
    let gl = null;
    try {
        gl = newCanvas()?.getContext(VERSIONS[version].name, { ...ATTRIBUTES, powerPreference }) ?? null;
    } catch {
        return null;
    }
    if (gl === null) {
        return null;
    }
    const context = describe(gl, version, true);
    if (context === null) {
        closeContext(gl);
    }
    return context;
}

// The version of a WebGL context: 2 where it has vertex arrays, which WebGL 1 has only in an
// extension. (Not by instanceof, which fails across realms.)
const isContext = (object) => typeof object?.drawArrays === "function" && typeof object.getParameter === "function";
const versionOf = (gl) => (typeof gl.createVertexArray === "function" ? 2 : 1);

/**
 * The application's own context for a backend (the `device` option), described as openContext()
 * describes one, with `own` false: a WebGL context of the backend's version, or a canvas whose
 * context of that version it takes, or opens there. Throws a TypeError for an object of another
 * kind or version, an Error where the context lacks float32 in fragment shaders.
 */
export function applicationContext(object, version) {
    const { name } = VERSIONS[version];
    let gl = object;
    if (typeof object?.getContext === "function") {
        gl = object.getContext(name, ATTRIBUTES);
        if (gl === null) {
            throw new TypeError(`This canvas has a context other than WebGL ${version}: the "${name}" backend takes a canvas with a WebGL ${version} context, or none.`);
        }
    }
    if (!isContext(gl)) {
        throw new TypeError(`The "device" option of the "${name}" backend is the index or the name of a GPU (gw.backend.listDevices("${name}")), or the application's WebGL ${version} context or its canvas.`);
    }
    if (versionOf(gl) !== version) {
        throw new TypeError(`This is a WebGL ${versionOf(gl)} context: it goes to the "${VERSIONS[versionOf(gl)].name}" backend, not "${name}".`);
    }
    if (gl.isContextLost()) {
        throw new Error(`This WebGL ${version} context is lost: the "${name}" backend takes a context the application can still draw with.`);
    }
    const context = describe(gl, version, false);
    if (context === null) {
        throw new Error(`This WebGL ${version} context has no float32 in fragment shaders (highp), which the "${name}" backend needs.`);
    }
    return context;
}

// A context with what a backend of its version needs, described (see openContext()), or null
// where its fragment shaders lack float32.
function describe(gl, version, own) {
    const { "extensions": wanted } = VERSIONS[version];
    const extensions = {};
    for (const extension of wanted) {
        const object = gl.getExtension(extension);
        if (object !== null) {
            extensions[extension] = object;
        }
    }
    const high = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT);
    if (high === null || high.precision < 23) {
        return null;
    }
    const info = gl.getExtension("WEBGL_debug_renderer_info");
    const renderer = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    const drawBuffers = extensions.WEBGL_draw_buffers;
    let maxDrawBuffers = 1;
    if (version === 2) {
        maxDrawBuffers = gl.getParameter(gl.MAX_DRAW_BUFFERS);
    } else if (drawBuffers) {
        maxDrawBuffers = gl.getParameter(drawBuffers.MAX_DRAW_BUFFERS_WEBGL);
    }
    return {
        gl,
        "canvas": gl.canvas ?? null,
        version,
        own,
        extensions,
        renderer,
        "software": SOFTWARE.test(renderer),
        "rendersFloats": version === 1 && Boolean(extensions.OES_texture_float && extensions.WEBGL_color_buffer_float),
        "limits": {
            // A power of two, so that texture widths are (see device/textures.js), that a draw's
            // viewport reaches too.
            "maxTextureSize": 2 ** Math.floor(Math.log2(Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), ...gl.getParameter(gl.MAX_VIEWPORT_DIMS)))),
            "maxTextureUnits": gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS),
            maxDrawBuffers
        }
    };
}

// version -> { available, software }, found once.
const probed = new Map();

// Whether this runtime has the WebGL version with what the backend needs, and whether its
// renderer is software.
export function probeContext(version) {
    if (!probed.has(version)) {
        const context = openContext(version);
        probed.set(version, { "available": context !== null, "software": context?.software ?? false });
        if (context !== null) {
            closeContext(context.gl);
        }
    }
    return probed.get(version);
}

// The vendor in a renderer's name, as ANGLE writes it: "ANGLE (AMD, AMD Radeon(TM) ...)".
const VENDOR = /^ANGLE \(([^,]+),/;

/**
 * The GPUs WebGL can be asked for here, as gw.backend.listDevices() gives them: a context of each
 * power preference, high-performance first, the distinct ones by renderer; { index, name, vendor,
 * powerPreference }. The browser may give one GPU for both (Windows chooses a browser's GPU).
 */
export function listContexts(version) {
    const found = [];
    for (const powerPreference of ["high-performance", "low-power"]) {
        const context = openContext(version, powerPreference);
        if (context === null) {
            continue;
        }
        closeContext(context.gl);
        if (!found.some((each) => each.name === context.renderer)) {
            found.push({ "name": context.renderer, "vendor": VENDOR.exec(context.renderer)?.[1] ?? "", powerPreference });
        }
    }
    return found.map((each, index) => ({ index, ...each }));
}
