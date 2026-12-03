// The live filter in a browser: a video, from the camera or an animation, through the network of
// model.mjs, frame by frame, onto a canvas, all on the GPU. The canvas's own GPU device (WebGPU)
// or context (WebGL) is the resource's, so fromPixels() puts each frame into the GPU's memory,
// predict() leaves its result there, and toPixels() draws it into the canvas there.
//
// Run it:  node examples/getting-started/06-platforms/serve.mjs
//          then open http://localhost:8080/examples/video/live-filter/

import gw from "gradweaver";
import { frameFilter, trainFilter } from "./model.mjs";

const canvas = /** @type {HTMLCanvasElement} */ (document.getElementById("output"));
const output = /** @type {HTMLElement} */ (document.getElementById("log"));
/** @type {string[]} */
const lines = [];
function log(text, replace = false) {
    if (replace) {
        lines.pop();
    }
    lines.push(text);
    output.textContent = lines.join("\n");
}

// The video when there is no camera: coloured balls that move, drawn on a canvas of their own,
// which fromPixels() takes as it takes a video.
function animation(width = 320, height = 240) {
    const scene = document.createElement("canvas");
    [scene.width, scene.height] = [width, height];
    const context = /** @type {CanvasRenderingContext2D} */ (scene.getContext("2d"));
    /** @param {number} time */
    const draw = (time) => {
        const gradient = context.createLinearGradient(0, 0, width, height);
        gradient.addColorStop(0, "#0b3d91");
        gradient.addColorStop(1, "#89cff0");
        context.fillStyle = gradient;
        context.fillRect(0, 0, width, height);
        ["#e63946", "#f1c40f", "#2ecc71", "#ffffff"].forEach((colour, k) => {
            context.fillStyle = colour;
            context.beginPath();
            context.arc(width / 2 + Math.cos(time / 900 + k * 1.6) * width / 3, height / 2 + Math.sin(time / 700 + k * 2.1) * height / 3, 28, 0, 2 * Math.PI);
            context.fill();
        });
        requestAnimationFrame(draw);
    };
    draw(0);
    return scene;
}

// The camera's video, once it plays.
async function camera() {
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.srcObject = await navigator.mediaDevices.getUserMedia({ "video": { "width": 640, "height": 480 } });
    await video.play();
    return video;
}

// The canvas's GPU, as a resource that computes on it: { resource, backend, target() }, where
// target() is what toPixels() draws into. WebGPU where the browser has it, else WebGL 2 or 1 in
// the canvas's context; else the CPU, which draws into the canvas through the host.
async function canvasResource() {
    const adapter = await navigator.gpu?.requestAdapter();
    if (adapter) {
        const device = await adapter.requestDevice();
        const context = /** @type {GPUCanvasContext} */ (canvas.getContext("webgpu"));
        // 0x10: GPUTextureUsage.RENDER_ATTACHMENT, what toPixels() draws into.
        context.configure({ device, "format": navigator.gpu.getPreferredCanvasFormat(), "usage": 0x10, "alphaMode": "opaque" });
        const resource = await gw.backend.addResource({ "backend": "webgpu", device });
        return { resource, "backend": "webgpu", "target": () => context.getCurrentTexture() };
    }
    for (const backend of /** @type {const} */ (["webgl2", "webgl"])) {
        const gl = /** @type {WebGLRenderingContext | null} */ (canvas.getContext(backend));
        if (gl) {
            const resource = await gw.backend.addResource({ backend, "device": gl });
            return { resource, backend, "target": () => canvas };
        }
    }
    const resource = await gw.backend.addResource({ "backend": "auto" });
    return { resource, "backend": gw.backend.listResources().find((info) => info.id === resource)?.backend ?? "", "target": () => canvas };
}

log("Learning the film look from 2000 colours, on the CPU...");
const { bytes, error } = await trainFilter({ "epochs": 30, "resources": [await gw.backend.addResource({ "backend": "js" })] });
log(`Learned: off by ${error.toFixed(1)} levels of 255, on average.`);

const { resource, backend, target } = await canvasResource();
log(`Filtering on "${backend}".`);

// The network for frames of a source's size, the canvas made that size.
/** @param {HTMLCanvasElement | HTMLVideoElement} next */
async function filterFor(next) {
    const [width, height] = "videoWidth" in next ? [next.videoWidth, next.videoHeight] : [next.width, next.height];
    [canvas.width, canvas.height] = [width, height];
    log(`${width} x ${height} pixels a frame.`);
    log("");
    return frameFilter(width, height, bytes, [resource]);
}

// The source of the frames, and the network for its size; `wanted`, a source to change to at the
// next frame, between two.
/** @type {HTMLCanvasElement | HTMLVideoElement} */
let source = animation();
let network = await filterFor(source);
/** @type {HTMLVideoElement | null} */
let wanted = null;

let frames = 0;
let since = performance.now();
async function step() {
    if (wanted !== null) {
        const next = wanted;
        wanted = null;
        const made = await filterFor(next);
        await network.dispose();
        [source, network] = [next, made];
    }
    // An array of one frame: [1, height, width, 3], a batch of one, as predict() takes it.
    const frame = await gw.data.Tensor.fromPixels([source], { resource });
    const filtered = await network.predict(frame);
    await filtered.toPixels(target());
    frame.dispose();
    filtered.dispose();
    frames++;
    if (performance.now() - since > 1000) {
        log(`${frames} frames a second, the frames on "${frame.resource}"`, true);
        frames = 0;
        since = performance.now();
    }
    requestAnimationFrame(step);
}
requestAnimationFrame(step);

const button = /** @type {HTMLButtonElement} */ (document.getElementById("camera"));
button.disabled = !navigator.mediaDevices?.getUserMedia;
button.addEventListener("click", async () => {
    button.disabled = true;
    try {
        wanted = await camera();
    } catch (failure) {
        log(`No camera: ${failure instanceof Error ? failure.message : failure}`);
        log("");
    }
});
