// The merging, reshaping and resizing layers of a Keras configuration as ours, with the noise and
// the other normalizations: Add, Subtract, Multiply, Average, Maximum, Minimum, Concatenate, Dot,
// Reshape, Permute, RepeatVector, ZeroPadding and Cropping of one to three axes, UpSampling1D to 3D
// and Resizing (our Resize: nearest repeats, bilinear and the others on TensorFlow's geometry),
// SpatialDropout, GaussianNoise, GaussianDropout, AlphaDropout, GroupNormalization,
// UnitNormalization and RMSNormalization. Entries as core.js's.

import * as layers from "../../../layers/index.js";
import { number } from "../config.js";

const none = () => [];
const plain = (name) => ({ "make": (options) => new layers[name](options), "spec": {}, "weights": none });
const value = (ours) => [ours, (given) => given];
const noise = (name, extra) => ({ "make": (options) => new layers[name](options), "spec": { "seed": "ignore", "noise_shape": { "default": null }, ...extra }, "weights": none });
const METHODS = { "__proto__": null, "nearest": "nearest", "bilinear": "bilinear", "bicubic": "bicubic", "lanczos3": "lanczos3", "lanczos5": "lanczos5", "area": "area" };

const entries = {};
for (const rank of ["1D", "2D", "3D"]) {
    entries[`ZeroPadding${rank}`] = { "make": (options) => new layers[`ZeroPadding${rank}`](options), "spec": { "padding": value("padding") }, "weights": none };
    entries[`Cropping${rank}`] = { "make": (options) => new layers[`Cropping${rank}`](options), "spec": { "cropping": value("cropping") }, "weights": none };
    entries[`UpSampling${rank}`] = {
        // Only UpSampling2D has an `interpolation`; the others repeat, as its default does.
        "make": (options) => new layers.Resize({ "method": "nearest", ...options }),
        "spec": { "size": ["scale", (given) => given], "interpolation": ["method", (given) => METHODS[given]] },
        "weights": none
    };
    entries[`SpatialDropout${rank}`] = noise(`SpatialDropout${rank}`, { "rate": number("rate") });
}

export const SHAPE = {
    ...entries,
    ...Object.fromEntries(["Add", "Subtract", "Multiply", "Average", "Maximum", "Minimum"].map((name) => [name, plain(name)])),
    "Concatenate": { "make": (options) => new layers.Concatenate(options), "spec": { "axis": number("axis") }, "weights": none },
    "Dot": { "make": (options) => new layers.Dot(options), "spec": { "axes": value("axes"), "normalize": ["normalize"] }, "weights": none },
    "Reshape": { "make": (options) => new layers.Reshape(options), "spec": { "target_shape": value("targetShape") }, "weights": none },
    "Permute": { "make": (options) => new layers.Permute(options), "spec": { "dims": value("dims") }, "weights": none },
    "RepeatVector": { "make": (options) => new layers.RepeatVector(options), "spec": { "n": number("n") }, "weights": none },
    "Resizing": {
        "make": (options, config) => new layers.Resize({ ...options, "size": [config.height, config.width] }),
        "spec": {
            "height": [null, () => true], "width": [null, () => true], "interpolation": ["method", (given) => METHODS[given]], "antialias": ["antialias"],
            "crop_to_aspect_ratio": { "default": false }, "pad_to_aspect_ratio": { "default": false }, "fill_mode": "ignore", "fill_value": "ignore"
        },
        "weights": none
    },
    "GaussianNoise": noise("GaussianNoise", { "stddev": number("stddev") }),
    "GaussianDropout": noise("GaussianDropout", { "rate": number("rate") }),
    "AlphaDropout": noise("AlphaDropout", { "rate": number("rate") }),
    "GroupNormalization": {
        "make": (options) => new layers.GroupNormalization(options),
        "spec": {
            "groups": number("groups"), "axis": number("axis"), "epsilon": number("epsilon"), "center": ["center"], "scale": ["scale"],
            "beta_initializer": "ignore", "gamma_initializer": "ignore", "beta_regularizer": { "default": null }, "gamma_regularizer": { "default": null },
            "beta_constraint": { "default": null }, "gamma_constraint": { "default": null }
        },
        "weights": (config) => [...(config.scale === false ? [] : ["gamma"]), ...(config.center === false ? [] : ["beta"])]
    },
    "UnitNormalization": { "make": (options) => new layers.UnitNormalization(options), "spec": { "axis": value("axis") }, "weights": none },
    "RMSNormalization": { "make": (options) => new layers.RMSNormalization(options), "spec": { "axis": value("axis"), "epsilon": number("epsilon") }, "weights": () => ["scale"] }
};
