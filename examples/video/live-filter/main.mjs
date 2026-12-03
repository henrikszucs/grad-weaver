// Live filter: a network learns a colour filter (a film look) from examples, and then filters
// video frames, every pixel of them. Also shows images in and out of tensors
// (Tensor.fromPixels(), toPixels()), training on single pixels and running on whole frames with
// the same weights, and a frame that goes in, through the network and out again on the GPU,
// without the host. The browser page (index.html) does this to a camera's video, live.
//
// Run it:  node examples/video/live-filter/main.mjs
//
// The colours and the frame are made here, from a seed, so the tutorial needs no files.

import gw from "gradweaver";
import { filmLook, frameFilter, trainFilter } from "./model.mjs";

// --- Learning the filter, one pixel at a time -----------------------------------------------

// 2000 random colours, and what the film look makes of them. The network's input is a pixel:
// three numbers from 0 to 255.
console.log("Training on single pixels:");
const { bytes, error } = await trainFilter({
    "log": (epoch, mean) => {
        if ((epoch + 1) % 10 === 0) {
            console.log(`  epoch ${epoch + 1}: off by ${mean.toFixed(1)} levels of 255, on average`);
        }
    }
});
console.log(`On colours it has not seen: off by ${error.toFixed(1)} levels of 255.`);

// --- A frame through the network -------------------------------------------------------------

// A frame of 64 by 48 pixels, the shape of what a canvas's getImageData() gives: four numbers a
// pixel (red, green, blue and alpha), row by row from the top. In a browser, a video, an image
// or a canvas goes in the same way.
const [WIDTH, HEIGHT] = [64, 48];
const frame = { "data": new Uint8ClampedArray(WIDTH * HEIGHT * 4), "width": WIDTH, "height": HEIGHT };
for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
        const swirl = Math.sin(x / 7 + y / 11);
        frame.data.set([255 * x / WIDTH, 255 * y / HEIGHT, 128 + 127 * swirl, 255], (y * WIDTH + x) * 4);
    }
}

// The network for whole frames has the same layers with the same names, and so takes the
// weights that the pixel network learned: a Dense layer works on the last axis, a pixel's
// colours, whatever comes before it.
const network = await frameFilter(WIDTH, HEIGHT, bytes);

// fromPixels() makes a tensor of the frame's colours: [1, 48, 64, 3] for an array of one frame,
// a batch of one, as predict() takes it. toPixels() writes a result back into pixels.
const input = await gw.data.Tensor.fromPixels([frame]);
const filtered = await network.predict(input);
const result = { "data": new Uint8ClampedArray(frame.data.length), "width": WIDTH, "height": HEIGHT };
await filtered.toPixels(result);
let largest = 0;
for (let p = 0; p < WIDTH * HEIGHT; p++) {
    const wanted = filmLook(Array.from(frame.data.subarray(p * 4, p * 4 + 3)));
    wanted.forEach((value, channel) => {
        largest = Math.max(largest, Math.abs(result.data[p * 4 + channel] - Math.round(value)));
    });
}
console.log(`\nThe frame, filtered: input ${input.shape.join(" x ")}, output ${filtered.shape.join(" x ")}.`);
console.log(`The pixel at the top left: [${Array.from(frame.data.subarray(0, 3))}] became [${Array.from(result.data.subarray(0, 3))}] (the filter: [${filmLook(Array.from(frame.data.subarray(0, 3))).map(Math.round)}]).`);
console.log(`At most ${largest} levels of 255 from the filter itself, over all ${WIDTH * HEIGHT} pixels.`);
[input, filtered].forEach((tensor) => tensor.dispose());

// A network takes one size, and a camera's frames rarely have it: `size` resizes as the frame
// goes in, and `fit` says what to do where the shapes differ ("cover" keeps the middle).
const square = await gw.data.Tensor.fromPixels([frame], { "size": [32, 32], "fit": "cover" });
console.log(`Resized as it goes in: ${square.shape.join(" x ")}, the middle of the frame.`);
square.dispose();
await network.dispose();

// --- On the GPU ------------------------------------------------------------------------------

// On a GPU, fromPixels() puts the frame's colours straight into the GPU's memory, and predict()
// leaves its result there, since its input is there: no copy through the host. In a browser, the
// result is drawn into a canvas there too (page.mjs); here toPixels() reads it back.
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend ?? "";
if (["webgpu", "webgl2", "webgl"].includes(backend)) {
    const onGpu = await frameFilter(WIDTH, HEIGHT, bytes, [resource]);
    const started = performance.now();
    const frames = 30;
    for (let k = 0; k < frames; k++) {
        const pixels = await gw.data.Tensor.fromPixels([frame], { resource });
        const output = await onGpu.predict(pixels);
        if (k === frames - 1) {
            console.log(`\nOn "${backend}": the frame's tensor is on "${pixels.resource}", and so is the network's output ("${output.resource}").`);
            const back = { "data": new Uint8ClampedArray(frame.data.length), "width": WIDTH, "height": HEIGHT };
            await output.toPixels(back);
            const same = back.data.every((value, index) => Math.abs(value - result.data[index]) <= 1);
            console.log(`Read back, it is the CPU's frame${same ? "" : " not quite"}, within a level of rounding.`);
        }
        [pixels, output].forEach((tensor) => tensor.dispose());
    }
    console.log(`${((performance.now() - started) / frames).toFixed(1)} ms a frame, in and out of the network.`);
    await onGpu.dispose();
} else {
    console.log(`\nNo GPU here ("auto" chose "${backend}"): the frame stays on the CPU, as above.`);
}
await gw.backend.removeResource(resource);
