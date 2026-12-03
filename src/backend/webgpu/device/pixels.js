// Pixels on a WebGPU device (core/tensor/pixels.js; the plan:
// docs/plans/done/2026-12-03-tensors-on-resources.md): images into a tensor's buffer, a dispatch each (shaders/pixels.js); a tensor's buffer into the
// application's GPUTexture, the canvas's current one included, by a render pass, so that any
// format it can render into works (a canvas's is bgra8unorm); and the checks of the application's
// GPUBuffers that tensors are copied from and to (core/tensor/buffers.js). An image that is not a
// GPUTexture is copied into one of its own first (copyExternalImageToTexture, or writeTexture for
// an ImageData), which is destroyed once the work is sent.

import { fromPixelsShader, toPixelsShader } from "../shaders/pixels.js";
import { USAGE_COPY_DST, USAGE_COPY_SRC } from "./buffers.js";

// GPUTextureUsage and GPUBufferUsage flags, which Node has no globals of.
const TEXTURE_COPY_DST = 0x02;
const TEXTURE_BINDING = 0x04;
const RENDER_ATTACHMENT = 0x10;
const BUFFER_UNIFORM = 0x40;

// The formats a tensor reads and draws: true for an 8-bit one.
const FORMATS = {
    "rgba8unorm": true, "bgra8unorm": true, "rg8unorm": true, "r8unorm": true,
    "rgba16float": false, "rg16float": false, "r16float": false, "rgba32float": false, "rg32float": false, "r32float": false
};

export class Pixels {
    #gpu;
    #commands;
    #scopes;
    #pipelines;
    #target;
    // A key of the draw's parameters -> its render pipeline.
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

    // Throws unless `buffer` is a GPUBuffer with `usage` (COPY_SRC or COPY_DST) that holds
    // `byteLength` bytes from `offset` on, a multiple of 4.
    requireBuffer(buffer, usage, byteLength, offset) {
        if (buffer === null || typeof buffer !== "object" || typeof buffer.mapAsync !== "function" || typeof buffer.usage !== "number") {
            throw new TypeError("A tensor is copied from and to a GPUBuffer of its resource's device.");
        }
        if ((buffer.usage & usage) === 0) {
            throw new TypeError(`The GPUBuffer needs the usage ${usage === USAGE_COPY_SRC ? "COPY_SRC" : "COPY_DST"} for the copy.`);
        }
        if (!Number.isInteger(offset) || offset < 0 || offset % 4 !== 0 || offset + byteLength > buffer.size) {
            throw new RangeError(`${byteLength} bytes from offset ${offset} (a multiple of 4) do not fit a GPUBuffer of ${buffer.size} bytes.`);
        }
    }

    /**
     * Writes `images` (imagesOf() in core/tensor/pixels.js) into `buffer`, their values
     * [n, height, width, channels] of `dtype`, of the size `resize` gives (core/tensor/resize.js),
     * one dispatch each; `round` for an integer dtype; sends the work.
     */
    async read(images, { channels, dtype, resize, round }, buffer) {
        const [{ width, height }] = images;
        const size = resize.width * resize.height * channels;
        const made = [];
        try {
            for (const [k, image] of images.entries()) {
                const { texture, normalized } = this.#textureOf(image, made);
                const { source, workgroups } = fromPixelsShader(this.#target, { width, height, channels, normalized, dtype, resize, round });
                const handle = this.#pipelines.get(source);
                await this.#pipelines.compiled();
                const range = this.#scopes.run(() => this.#gpu.createBuffer({ "size": 16, "usage": BUFFER_UNIFORM | USAGE_COPY_DST }));
                made.push(range);
                this.#gpu.queue.writeBuffer(range, 0, new Uint32Array([k * size, 0, 0, 0]));
                const group = this.#scopes.run(() => this.#gpu.createBindGroup({
                    "layout": this.#pipelines.of(handle).getBindGroupLayout(0),
                    "entries": [{ "binding": 0, "resource": texture.createView() }, { "binding": 1, "resource": { buffer } }, { "binding": 2, "resource": { "buffer": range } }]
                }));
                this.#scopes.open();
                const pass = this.#commands.pass();
                pass.setPipeline(this.#pipelines.of(handle));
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
    write(buffer, { dtype, width, height, channels }, target) {
        const texture = target.texture;
        if (!Object.hasOwn(FORMATS, texture.format) || (texture.usage & RENDER_ATTACHMENT) === 0) {
            throw new TypeError(`A tensor draws into a GPUTexture of format ${Object.keys(FORMATS).join(", ")}, with the usage RENDER_ATTACHMENT; this one is ${texture.format}.`);
        }
        const normalized = FORMATS[texture.format];
        const key = `${texture.format} ${width} ${height} ${channels} ${dtype}`;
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

    // The texture of an image, { texture, normalized }: a GPUTexture as it is, or a texture of
    // its own that the image is copied into (added to `made`).
    #textureOf(image, made) {
        if (image.kind === "gpuTexture") {
            if (!Object.hasOwn(FORMATS, image.texture.format) || (image.texture.usage & TEXTURE_BINDING) === 0) {
                throw new TypeError(`A tensor reads a GPUTexture of format ${Object.keys(FORMATS).join(", ")}, with the usage TEXTURE_BINDING; this one is ${image.texture.format}.`);
            }
            return { "texture": image.texture, "normalized": FORMATS[image.texture.format] };
        }
        if (image.kind !== "image" && image.kind !== "data") {
            throw new TypeError("A WebGL texture is read on the resource of its context, not on \"webgpu\".");
        }
        const { width, height } = image;
        const texture = this.#scopes.run(() => this.#gpu.createTexture({ "size": [width, height], "format": "rgba8unorm", "usage": TEXTURE_BINDING | TEXTURE_COPY_DST | RENDER_ATTACHMENT }));
        made.push(texture);
        this.#scopes.run(() => {
            if (image.kind === "data") {
                this.#gpu.queue.writeTexture({ texture }, image.data, { "bytesPerRow": width * 4, "rowsPerImage": height }, [width, height]);
            } else {
                this.#gpu.queue.copyExternalImageToTexture({ "source": image.source }, { texture, "premultipliedAlpha": false }, [width, height]);
            }
        });
        return { texture, "normalized": true };
    }
}
