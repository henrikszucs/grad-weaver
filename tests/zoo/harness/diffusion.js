// The batches of the zoo's DDPM U-Net: CIFAR-10's images as numbers in [-1, 1], each noised to a
// timestep of DDPM's schedule (1,000 steps, betas from 1e-4 to 0.02 in a line): x_t = sqrt(a_t) x_0
// + sqrt(1 - a_t) noise, a_t the product of (1 - beta) up to t, calculated in float64; the
// timesteps and the noise (Gaussian, Box and Muller's) drawn from a seed. The targets are the noise,
// which the network learns to tell.

/** DDPM's products of (1 - beta) up to each of its 1,000 timesteps, in float64. */
const KEPT = (() => {
    const kept = new Float64Array(1000);
    let product = 1;
    for (let t = 0; t < 1000; t++) {
        product *= 1 - (1e-4 + (0.02 - 1e-4) * t / 999);
        kept[t] = product;
    }
    return kept;
})();

/**
 * The noised samples `from` to `to` of `part` ({ images, labels } of 32 x 32 x 3 bytes each), from
 * draws of `seed`: { x: [images [count, 32, 32, 3], timesteps [count, 1]], y: the noise }.
 */
export function noisedSamples(part, from, to, seed) {
    let draw = seed;
    const random = () => ((draw = (draw * 1103515245 + 12345) % 2147483648) + 1) / 2147483649;
    const gaussian = () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
    const count = to - from;
    const images = new Float32Array(count * 3072);
    const noise = new Float32Array(count * 3072);
    const timesteps = new Float32Array(count);
    for (let sample = 0; sample < count; sample++) {
        const t = Math.floor(random() * 1000);
        timesteps[sample] = t;
        const [signal, spread] = [Math.sqrt(KEPT[t]), Math.sqrt(1 - KEPT[t])];
        const image = part.images.subarray((from + sample) * 3072, (from + sample + 1) * 3072);
        for (let k = 0; k < 3072; k++) {
            const epsilon = Math.fround(gaussian());
            noise[sample * 3072 + k] = epsilon;
            images[sample * 3072 + k] = signal * (image[k] / 127.5 - 1) + spread * epsilon;
        }
    }
    return {
        "x": [{ "values": images, "shape": [count, 32, 32, 3] }, { "values": timesteps, "shape": [count, 1] }],
        "y": { "values": noise, "shape": [count, 32, 32, 3] }
    };
}
