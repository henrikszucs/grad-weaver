// Real images for the zoo's tests: samples of a part of CIFAR-10 or CIFAR-100 (datasets/), as floats
// normalized by a mean and deviation of each colour, made `scale` times as large by repeating each
// pixel (the networks made for ImageNet's 224 x 224 then keep more than one pixel deep inside),
// with their classes: { x: { values, shape }, y: { values, shape } }, channels last.

/** The colours' means and deviations of CIFAR-10, and of ImageNet (which published weights expect). */
export const CIFAR = { "mean": [0.4914, 0.4822, 0.4465], "deviation": [0.2470, 0.2435, 0.2616] };
export const IMAGENET = { "mean": [0.485, 0.456, 0.406], "deviation": [0.229, 0.224, 0.225] };

/** Samples `from` to `to` of `part` ({ images, labels }, 32 x 32 x 3 bytes each). */
export function imageSamples(part, from, to, { mean, deviation }, scale = 1) {
    const side = 32 * scale;
    const size = side * side * 3;
    const values = new Float32Array((to - from) * size);
    for (let sample = 0; sample < to - from; sample++) {
        const image = part.images.subarray((from + sample) * 3072, (from + sample + 1) * 3072);
        for (let row = 0; row < side; row++) {
            for (let column = 0; column < side; column++) {
                const source = (Math.floor(row / scale) * 32 + Math.floor(column / scale)) * 3;
                const target = sample * size + (row * side + column) * 3;
                for (let colour = 0; colour < 3; colour++) {
                    values[target + colour] = (image[source + colour] / 255 - mean[colour]) / deviation[colour];
                }
            }
        }
    }
    return { "x": { values, "shape": [to - from, side, side, 3] }, "y": { "values": Int32Array.from(part.labels.slice(from, to)), "shape": [to - from] } };
}
