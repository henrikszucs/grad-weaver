// Finding WebGL and opening a context for a backend: WebGL 2 for "webgl2", WebGL 1 for "webgl", on
// an OffscreenCanvas where the runtime has one (also in a worker), else on a canvas element of the
// page. Node has neither, so there both backends say they are not available.

// What each version needs. WebGL 2: nothing more (its textures hold 32-bit words, which it renders
// to: device/textures.js). WebGL 1: float textures, and rendering to them. Both need float32 in
// fragment shaders (highp), which WebGL 1 does not promise.
const VERSIONS = {
    "2": { "name": "webgl2", "required": [], "optional": ["KHR_parallel_shader_compile"] },
    "1": { "name": "webgl", "required": ["OES_texture_float", "WEBGL_color_buffer_float"], "optional": ["KHR_parallel_shader_compile", "WEBGL_draw_buffers"] }
};

// The context only computes: nothing of it is shown.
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

/**
 * A context of a WebGL version (2 or 1) with what the backend needs, or null where there is none:
 * { gl, canvas, version, extensions, renderer, software, limits: { maxTextureSize,
 * maxTextureUnits, maxDrawBuffers } }. `extensions` maps the name of each one it has of those the
 * backend uses to its object.
 */
export function openContext(version) {
    const { name, required, optional } = VERSIONS[version];
    let gl = null;
    let canvas = null;
    try {
        canvas = newCanvas();
        gl = canvas?.getContext(name, ATTRIBUTES) ?? null;
    } catch {
        return null;
    }
    if (gl === null) {
        return null;
    }
    const extensions = {};
    for (const extension of [...required, ...optional]) {
        const object = gl.getExtension(extension);
        if (object !== null) {
            extensions[extension] = object;
        }
    }
    const high = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT);
    if (required.some((extension) => !extensions[extension]) || high === null || high.precision < 23) {
        closeContext(gl);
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
        canvas,
        version,
        extensions,
        renderer,
        "software": SOFTWARE.test(renderer),
        "limits": {
            // A power of two, so that texture widths are (see device/textures.js).
            "maxTextureSize": 2 ** Math.floor(Math.log2(gl.getParameter(gl.MAX_TEXTURE_SIZE))),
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
