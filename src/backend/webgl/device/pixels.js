// Pixels on a WebGL device (core/tensor/pixels.js; the plan:
// docs/plans/done/2026-12-03-tensors-on-resources.md): images into a tensor's texture, and a tensor's texture into the application's texture or the
// context's canvas, each by a draw (shaders/pixels.js). An image that is not a texture of the context
// (a video, a canvas, an ImageBitmap, an ImageData) is uploaded into a texture of its own first,
// with the context's state for uploads. The application's texture is read with nearest
// filtering and clamped edges, which the draw sets and then sets back. On WebGL 1, nearest's
// indices of a large resize come from tables of the host's (shaders/sampling.js), textures of
// their own for the draws of one call.

import { Glsl } from "../glsl/dialect.js";
import { fromPixelsSource, toPixelsSource } from "../shaders/pixels.js";
import { tablesOf } from "../shaders/sampling.js";

const HANDLES = 64;

export class Pixels {
    #gl;
    #target;
    #canvas;
    // The device's work (WebGlDevice): program(source, inputs, label) -> a program's handle;
    // draw(handle, inputs, outputs, options); uploads() sets the state of the context that
    // uploads rely on; detach(texture) takes a texture off the framebuffer a draw left it on;
    // requireAlive() throws ResourceLostError where the device is lost or removed.
    #program;
    #draw;
    #uploads;
    #detach;
    #requireAlive;
    // A key of the shader's parameters -> its program's handle: what saves writing a shader
    // again, emptied at HANDLES keys (images of ever new sizes), since the device keeps the
    // programs by their sources anyway.
    #handles = new Map();

    constructor(gl, target, canvas, { program, draw, uploads, detach, requireAlive }) {
        this.#gl = gl;
        this.#target = target;
        this.#canvas = canvas;
        this.#program = program;
        this.#draw = draw;
        this.#uploads = uploads;
        this.#detach = detach;
        this.#requireAlive = requireAlive;
    }

    // True where toPixels() can draw into `target` (core/tensor/pixels.js targetOf()) here: a
    // texture of the context, or its canvas. (A lost context knows none of its textures: that is
    // a ResourceLostError, not a texture of another context.)
    draws(target) {
        this.#requireAlive();
        if (target.kind === "canvas") {
            return target.canvas === this.#canvas;
        }
        return target.kind === "texture" && this.#gl.isTexture(target.texture);
    }

    /**
     * Draws `images` (imagesOf() in core/tensor/pixels.js) into `buffer`, a texture of their
     * values, [n, height, width, channels] of `dtype`, of the size `resize` gives
     * (core/tensor/resize.js), one draw each; `round` for an integer dtype.
     */
    async read(images, { channels, dtype, resize, round }, buffer) {
        this.#requireAlive();
        const [{ width, height }] = images;
        const tables = tablesOf(this.#target, { width, height }, resize).map((table) => ({ ...table, "texture": this.#uploadBytes(table) }));
        try {
            await this.#readInto(images, { channels, dtype, resize, round }, tables, buffer);
        } finally {
            tables.forEach(({ texture }) => this.#gl.deleteTexture(texture));
        }
    }

    // read(), with nearest's tables uploaded.
    async #readInto(images, { channels, dtype, resize, round }, tables, buffer) {
        const [{ width, height }] = images;
        const size = resize.width * resize.height * channels;
        const { sx, sy, bx, by, padded } = resize;
        for (const [k, image] of images.entries()) {
            if (image.kind !== "image" && image.kind !== "data" && !(image.kind === "texture" && this.#gl.isTexture(image.texture))) {
                throw new TypeError("A texture is read on the resource of its context or device: this is not a texture of the resource's context.");
            }
            const key = `from ${buffer.count} ${width} ${height} ${channels} ${image.normalized} ${dtype} ${round} ${[resize.width, resize.height, sx, sy, bx, by, padded, resize.interpolation, resize.scales.flat()]}`;
            const handle = this.#handleOf(key, (glsl) => fromPixelsSource(glsl, { "count": buffer.count, width, height, channels, "normalized": image.normalized, dtype, resize, round }), "pixels into values", 1 + tables.length);
            const { texture, done } = image.kind === "texture" ? this.#borrow(image.texture) : await this.#upload(image);
            const start = k * size;
            const first = Math.floor(start / buffer.width);
            try {
                this.#draw(handle, [{ texture, width, height }, ...tables], [buffer], {
                    "uniforms": { "pixelsStart": start, "pixelsEnd": start + size },
                    "rows": [first, Math.floor((start + size - 1) / buffer.width) - first + 1]
                });
            } finally {
                done();
            }
        }
    }

    /**
     * Draws `buffer`, a tensor's texture of `count` values [height, width, channels] of `dtype`,
     * into `target` (targetOf(): a texture of the context, or its canvas, which draws(target)).
     */
    write(buffer, { count, dtype, width, height, channels }, target) {
        const canvas = target.kind === "canvas";
        const normalized = canvas || target.normalized;
        const handle = this.#handleOf(`to ${count} ${width} ${height} ${channels} ${normalized} ${canvas} ${dtype}`,
            (glsl) => toPixelsSource(glsl, { count, width, height, channels, normalized, dtype, "flip": canvas }), "values into pixels");
        const output = canvas ? { "canvas": true, width, height } : { "texture": target.texture, width, height };
        if (canvas) {
            this.#draw(handle, [buffer], [output]);
            return;
        }
        const { done } = this.#borrow(target.texture);
        try {
            this.#draw(handle, [buffer], [output]);
        } finally {
            // The application's texture does not stay attached to the device's framebuffer, which
            // would keep its memory after the application deletes it.
            this.#detach(target.texture);
            done();
        }
    }

    #handleOf(key, source, label, inputs = 1) {
        let handle = this.#handles.get(key);
        if (handle === undefined) {
            if (this.#handles.size >= HANDLES) {
                this.#handles.clear();
            }
            handle = this.#program(source(new Glsl(this.#target)), inputs, label);
            this.#handles.set(key, handle);
        }
        return handle;
    }

    // Sets nearest filtering and clamped edges on the application's texture, which a draw reads
    // or writes whole: { texture, done() }, done() setting back what it had.
    #borrow(texture) {
        const gl = this.#gl;
        const names = [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER, gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T];
        gl.bindTexture(gl.TEXTURE_2D, texture);
        const before = names.map((name) => gl.getTexParameter(gl.TEXTURE_2D, name));
        const ours = [gl.NEAREST, gl.NEAREST, gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE];
        names.forEach((name, k) => gl.texParameteri(gl.TEXTURE_2D, name, ours[k]));
        return {
            texture,
            "done": () => {
                gl.bindTexture(gl.TEXTURE_2D, texture);
                names.forEach((name, k) => gl.texParameteri(gl.TEXTURE_2D, name, before[k]));
            }
        };
    }

    // A texture of the device's own for RGBA bytes, read texel by texel, bound, with the context's
    // state for uploads.
    #newTexture() {
        const gl = this.#gl;
        const texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]
            .forEach(([name, value]) => gl.texParameteri(gl.TEXTURE_2D, name, value));
        this.#uploads();
        return texture;
    }

    // A texture of `width` by `height` RGBA bytes `data` (a table of shaders/sampling.js).
    #uploadBytes({ data, width, height }) {
        const gl = this.#gl;
        const texture = this.#newTexture();
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
        return texture;
    }

    // Uploads an image (kind "image" or "data") into a texture of its own: { texture, done() },
    // done() deleting it once drawn (the context keeps it while the draw needs it).
    async #upload(image) {
        const gl = this.#gl;
        const texture = this.#newTexture();
        try {
            if (image.kind === "data") {
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, image.width, image.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, image.data);
            } else {
                try {
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image.source);
                } catch (error) {
                    // A source that the context does not take (a VideoFrame, in some browsers)
                    // goes through an ImageBitmap.
                    if (!(error instanceof TypeError) || typeof createImageBitmap !== "function") {
                        throw error;
                    }
                    const bitmap = await createImageBitmap(image.source);
                    gl.bindTexture(gl.TEXTURE_2D, texture);
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
                    bitmap.close();
                }
            }
        } catch (error) {
            gl.deleteTexture(texture);
            throw error;
        }
        return { texture, "done": () => gl.deleteTexture(texture) };
    }
}
