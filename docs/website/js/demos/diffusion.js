// The arithmetic of the diffusion demo, shared by the page and the Node.js script that trains
// its network (src/website/demos/): the noise schedule, noising an image for training, and the
// steps that turn noise into an image (DDIM, deterministic: Song et al. 2021), guided towards the
// kind of clothing asked for (classifier-free guidance: Ho and Salimans 2022).

import { ANY_KIND } from "./networks.js";

// Steps of noise, and how much of the image each keeps: a linear schedule of beta from 1e-4 to
// 0.02 (Ho et al. 2020), whose products give alpha-bar, the share of the image left at step t.
export const STEPS = 1000;
export const ALPHA_BAR = (() => {
    const kept = new Float64Array(STEPS);
    let product = 1;
    for (let t = 0; t < STEPS; t++) {
        product *= 1 - (1e-4 + (0.02 - 1e-4) * t / (STEPS - 1));
        kept[t] = product;
    }
    return kept;
})();

/** A generator of random numbers from a seed (mulberry32): uniform from 0 to 1. */
export function randomFrom(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let x = state;
        x = Math.imul(x ^ (x >>> 15), x | 1);
        x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
        return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
}

/** Normal random numbers (mean 0, deviation 1), from a uniform generator (Box-Muller). */
export function normalFrom(uniform) {
    return () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
}

// How often a training sample does not tell the network its kind, so that it also learns to
// make any kind: what guidance compares with.
const KIND_HIDDEN = 0.15;

// How far guidance pushes from "any kind" towards the kind asked for: 1 is not at all.
export const GUIDANCE = 2.5;

/**
 * A training sample from an image of pixels from 0 to 255 and its kind of clothing: a random
 * step t, the image noised to that step, the kind (ANY_KIND at times), and the noise, which the
 * network learns to estimate. The step goes in as t / STEPS.
 */
export function noised(pixels, label, uniform, normal) {
    const kind = uniform() < KIND_HIDDEN ? ANY_KIND : label;
    const t = Math.floor(uniform() * STEPS);
    const keep = Math.sqrt(ALPHA_BAR[t]);
    const add = Math.sqrt(1 - ALPHA_BAR[t]);
    const image = new Float32Array(pixels.length);
    const noise = new Float32Array(pixels.length);
    for (let i = 0; i < pixels.length; i++) {
        noise[i] = normal();
        image[i] = keep * (pixels[i] / 127.5 - 1) + add * noise[i];
    }
    return { image, "step": t / STEPS, kind, noise };
}

/**
 * The guided noise of a batch of images, from the network's estimates for twice as many: the
 * images told their kinds, then the same images told ANY_KIND.
 */
export function guided(estimates) {
    const size = estimates.length / 2;
    const noise = new Float32Array(size);
    for (let i = 0; i < size; i++) {
        const any = estimates[size + i];
        noise[i] = any + GUIDANCE * (estimates[i] - any);
    }
    return noise;
}

/** The steps from noise to an image: `count` of the STEPS, evenly spaced, from the last down. */
export function samplingSteps(count) {
    return Array.from({ "length": count }, (_, i) => Math.round((STEPS - 1) * (1 - i / count)));
}

/**
 * One DDIM step for a batch: from images at step t and the noise the network estimates in them,
 * the images at step `next` (-1: the final images). Also gives the network's guess of the final
 * images, clipped to the pixel range, -1 to 1.
 */
export function denoiseStep(images, noise, t, next) {
    const keep = Math.sqrt(ALPHA_BAR[t]);
    const add = Math.sqrt(1 - ALPHA_BAR[t]);
    const keepNext = next < 0 ? 1 : Math.sqrt(ALPHA_BAR[next]);
    const addNext = next < 0 ? 0 : Math.sqrt(1 - ALPHA_BAR[next]);
    const guess = new Float32Array(images.length);
    const result = new Float32Array(images.length);
    for (let i = 0; i < images.length; i++) {
        guess[i] = Math.min(1, Math.max(-1, (images[i] - add * noise[i]) / keep));
        // The noise that goes with the clipped guess, so that the two agree.
        const estimated = (images[i] - keep * guess[i]) / add;
        result[i] = keepNext * guess[i] + addNext * estimated;
    }
    return { "images": result, guess };
}
