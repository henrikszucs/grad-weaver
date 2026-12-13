// Pixels on a WebGPU device (core/tensor/pixels.js; the plan:
// docs/plans/done/2026-12-03-tensors-on-resources.md): images into a tensor's buffer, a dispatch each (shaders/pixels.js); a tensor's buffer into the
// application's GPUTexture, the canvas's current one included, by a render pass, so that any
// format it can render into works (a canvas's is bgra8unorm). An image that is not a
// GPUTexture is copied into one of its own first (copyExternalImageToTexture, or writeTexture for
// an ImageData), which is destroyed once the work is sent.

import { FORMATS as TENSOR_FORMATS } from "../../../core/tensor/pixels.js";
import { fromPixelsShader, toPixelsShader } from "../shaders/pixels.js";
import { USAGE_COPY_DST } from "./buffers.js";

// GPUTextureUsage and GPUBufferUsage flags, which Node has no globals of.
const TEXTURE_COPY_DST = 0x02;
const TEXTURE_BINDING = 0x04;
const RENDER_ATTACHMENT = 0x10;
const BUFFER_UNIFORM = 0x40;

// The formats a tensor reads and draws: true for an 8-bit one. Those of every resource, and a
// canvas's own.
const FORMATS = { ...TENSOR_FORMATS, "bgra8unorm": true };

export class Pixels {
    #gpu;
    #commands;
    #scopes;
    #pipelines;
    #target;
    // A key of what the draw's shader and pipeline are made of (the target's format, the tensor's
    // width, channels and dtype: not its height) -> its render pipeline.
    #renders = new Map();

    constructor(gpu, { commands, scopes, pipelines, target }) {
        this.#gpu = gpu;
        this.#commands = commands;
        this.#scopes = scopes;
        this.#pipelines = pipelines;
        this.#target = target;
    }

    // True where toPixels() can draw into `target` (targetOf() in core/tensor/pixels.js) here.
    draws(target) {
        return target.kind === "gpuTexture";
    }

    /**
     * Writes `images` (imagesOf() in core/tensor/pixels.js) into `buffer`, their values
     * [n, height, width, channels] of `dtype`, of the size `resize` gives (core/tensor/resize.js),
     * one dispatch each; `round` for an integer dtype; sends the work. Every image is checked,
     * and its texture, pipeline and bind group made, before any dispatch is recorded: an image
     * that fails (a texture of a wrong format, a picture the browser refuses to copy) leaves no
     * work behind that uses what is destroyed here.
     */
    async read(images, { channels, dtype, resize, round }, buffer) {
        const [{ width, height }] = images;
        const size = resize.width * resize.height * channels;
        const made = [];
        try {
            images.forEach((image) => this.#requireReadable(image));
            const dispatches = [];
            for (const [k, image] of images.entries()) {
                const { texture, normalized } = await this.#textureOf(image, made);
                const { source, workgroups } = fromPixelsShader(this.#target, { width, height, channels, normalized, dtype, resize, round });
                const handle = this.#pipelines.get(source);
                await this.#pipelines.compiled();
                const pipeline = this.#pipelines.of(handle);
                const range = this.#scopes.run(() => this.#gpu.createBuffer({ "size": 16, "usage": BUFFER_UNIFORM | USAGE_COPY_DST }));
                made.push(range);
                this.#gpu.queue.writeBuffer(range, 0, new Uint32Array([k * size, 0, 0, 0]));
                const group = this.#scopes.run(() => this.#gpu.createBindGroup({
                    "layout": pipeline.getBindGroupLayout(0),
                    "entries": [{ "binding": 0, "resource": texture.createView() }, { "binding": 1, "resource": { buffer } }, { "binding": 2, "resource": { "buffer": range } }]
                }));
                dispatches.push({ pipeline, group, workgroups });
            }
            this.#scopes.open();
            for (const { pipeline, group, workgroups } of dispatches) {
                const pass = this.#commands.pass();
                pass.setPipeline(pipeline);
                pass.setBindGroup(0, group);
                pass.dispatchWorkgroups(...workgroups);
            }
            this.#scopes.run(() => this.#commands.flush());
        } finally {
            made.forEach((resource) => resource.destroy());
        }
    }

    /**
     * Draws `buffer`, a tensor's values [height, width, channels] of `dtype`, into `target`
     * (targetOf(): a GPUTexture of this device that it can render into), by a render pass.
     */
    write(buffer, { dtype, width, channels }, target) {
        const texture = target.texture;
        if (!Object.hasOwn(FORMATS, texture.format) || (texture.usage & RENDER_ATTACHMENT) === 0) {
            throw new TypeError(`A tensor draws into a GPUTexture of format ${Object.keys(FORMATS).join(", ")}, with the usage RENDER_ATTACHMENT; this one is ${texture.format}.`);
        }
        const normalized = FORMATS[texture.format];
        const key = `${texture.format} ${width} ${channels} ${dtype}`;
        let pipeline = this.#renders.get(key);
        if (pipeline === undefined) {
            const module = this.#scopes.run(() => this.#gpu.createShaderModule({ "code": toPixelsShader(this.#target, { width, channels, normalized, dtype }) }));
            pipeline = this.#scopes.run(() => this.#gpu.createRenderPipeline({
                "layout": "auto",
                "vertex": { module, "entryPoint": "vertex" },
                "fragment": { module, "entryPoint": "fragment", "targets": [{ "format": texture.format }] },
                "primitive": { "topology": "triangle-list" }
            }));
            this.#renders.set(key, pipeline);
        }
        const group = this.#scopes.run(() => this.#gpu.createBindGroup({ "layout": pipeline.getBindGroupLayout(0), "entries": [{ "binding": 0, "resource": { buffer } }] }));
        this.#commands.endPass();
        this.#scopes.open();
        const pass = this.#commands.encoder().beginRenderPass({
            "colorAttachments": [{ "view": texture.createView({ "baseMipLevel": 0, "mipLevelCount": 1 }), "loadOp": "load", "storeOp": "store" }]
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.draw(3);
        pass.end();
    }

    clear() {
        this.#renders.clear();
    }

    // Throws unless an image is one a tensor reads here: a GPUTexture of a format and usage it
    // reads, a picture or bytes.
    #requireReadable(image) {
        if (image.kind === "gpuTexture") {
            if (!Object.hasOwn(FORMATS, image.texture.format) || (image.texture.usage & TEXTURE_BINDING) === 0) {
                throw new TypeError(`A tensor reads a GPUTexture of format ${Object.keys(FORMATS).join(", ")}, with the usage TEXTURE_BINDING; this one is ${image.texture.format}.`);
            }
        } else if (image.kind !== "image" && image.kind !== "data") {
            throw new TypeError("A WebGL texture is read on the resource of its context, not on \"webgpu\".");
        }
    }

    // The texture of an image (one that #requireReadable() passed), { texture, normalized }: a
    // GPUTexture as it is, or a texture of its own that the image is copied into (added to `made`).
    async #textureOf(image, made) {
        if (image.kind === "gpuTexture") {
            return { "texture": image.texture, "normalized": FORMATS[image.texture.format] };
        }
        const { width, height } = image;
        const texture = this.#scopes.run(() => this.#gpu.createTexture({ "size": [width, height], "format": "rgba8unorm", "usage": TEXTURE_BINDING | TEXTURE_COPY_DST | RENDER_ATTACHMENT }));
        made.push(texture);
        const copy = (source) => this.#scopes.run(() => this.#gpu.queue.copyExternalImageToTexture({ source }, { texture, "premultipliedAlpha": false }, [width, height]));
        if (image.kind === "data") {
            this.#scopes.run(() => this.#gpu.queue.writeTexture({ texture }, image.data, { "bytesPerRow": width * 4, "rowsPerImage": height }, [width, height]));
            return { texture, "normalized": true };
        }
        try {
            copy(image.source);
        } catch (error) {
            // A source that the queue does not take (a VideoFrame: Firefox refuses it with a
            // TypeError, Chromium on SwiftShader fails to copy it with an OperationError) goes
            // through an ImageBitmap.
            if (!(error instanceof TypeError || error?.name === "OperationError") || typeof createImageBitmap !== "function") {
                throw error;
            }
            const bitmap = await createImageBitmap(image.source);
            try {
                copy(bitmap);
            } finally {
                bitmap.close();
            }
        }
        return { texture, "normalized": true };
    }
}
