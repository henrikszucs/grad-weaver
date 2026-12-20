// The zoo's DDPM U-Net (python/diffusion.py: Ho et al., 2020, smaller), ported to GradWeaver's layers
// as a user porting it would, each named as the PyTorch module, so that importWeights() with
// { layout: "pytorch" } finds every weight (each attention as MultiHeadAttention of one head, its
// q, k, v and proj_out handed over as q_proj, k_proj, v_proj and o_proj): the timestep's
// sinusoidal embedding (a layer of the port's own) through two Dense layers; ResNet blocks of
// GroupNormalization, SiLU and convolutions, the time embedding's projection added (broadcast over
// the image); attention over the positions at the resolutions named; a convolution of stride 2
// ("same", padded after) down, nearest doubling (Resize) and a convolution up, the skips joined
// after. Channels last; the inputs the noisy images and their timesteps [batch, 1].

const made = new WeakMap();

// DDPM's sinusoidal embedding of the timesteps [batch, 1] for `gw`: sines then cosines of half `dim`
// frequencies, exp(-k log(10000) / (half - 1)) (calculated in float64, rounded to the dtype).
function timeEmbeddingOf(gw) {
    if (!made.has(gw)) {
        made.set(gw, class TimeEmbedding extends gw.layers.Layer {
            static typeName = "timeEmbedding";

            constructor({ dim, ...options }) {
                super(options);
                this.dim = dim;
            }

            call([timesteps], ops) {
                const half = this.dim / 2;
                const frequencies = Float64Array.from({ "length": half }, (_, k) => Math.exp(k * -(Math.log(10000) / (half - 1))));
                const angles = ops.mul(timesteps, ops.constant(frequencies, [1, half], timesteps.dtype));
                return ops.concat([ops.sin(angles), ops.cos(angles)], 1);
            }
        });
    }
    return made.get(gw);
}

/**
 * DDPM's U-Net on images of `resolution` (channels last): `ch` channels times `mults` a level,
 * `blocks` ResNet blocks a level, attention at the `attention` resolutions, GroupNormalization of
 * `groups`; Inputs of `dtype`. Gives { inputs: [images, timesteps], output }: the noise.
 */
export function ddpmUnet(gw, { ch, mults, blocks, attention, resolution, groups, dtype = "float32" }) {
    const L = gw.layers;
    const silu = (x) => new L.Activation({ "activation": "silu" }).connect(x);
    const norm = (name, x) => new L.GroupNormalization({ groups, "epsilon": 1e-6, name }).connect(x);
    const conv = (name, filters, x, kernelSize = 3) => new L.Conv2D({ filters, kernelSize, "padding": "same", name }).connect(x);
    const images = new L.Input({ "shape": [resolution, resolution, 3], dtype, "name": "images" });
    const timesteps = new L.Input({ "shape": [1], dtype, "name": "timesteps" });
    const TimeEmbedding = timeEmbeddingOf(gw);
    const temb = silu(new L.Dense({ "units": 4 * ch, "name": "temb.dense.1" }).connect(silu(new L.Dense({ "units": 4 * ch, "name": "temb.dense.0" }).connect(new TimeEmbedding({ "dim": ch }).connect(timesteps)))));
    const resnet = (name, x, channels, out) => {
        const projected = new L.Reshape({ "targetShape": [1, 1, out] }).connect(new L.Dense({ "units": out, "name": `${name}.temb_proj` }).connect(temb));
        const h = conv(`${name}.conv2`, out, silu(norm(`${name}.norm2`, new L.Add().connect(conv(`${name}.conv1`, out, silu(norm(`${name}.norm1`, x))), projected))));
        return new L.Add().connect(channels === out ? x : conv(`${name}.nin_shortcut`, out, x, 1), h);
    };
    const attend = (name, x, size, channels) => {
        const sequence = new L.Reshape({ "targetShape": [size * size, channels] }).connect(norm(`${name}.norm`, x));
        const attended = new L.MultiHeadAttention({ "heads": 1, "keyDim": channels, name }).connect(sequence);
        return new L.Add().connect(x, new L.Reshape({ "targetShape": [size, size, channels] }).connect(attended));
    };
    const inMults = [1, ...mults];
    const skips = [conv("conv_in", ch, images)];
    let size = resolution;
    let channels = ch;
    mults.forEach((mult, level) => {
        for (let block = 0; block < blocks; block++) {
            let h = resnet(`down.${level}.block.${block}`, skips.at(-1), channels, ch * mult);
            channels = ch * mult;
            h = attention.includes(size) ? attend(`down.${level}.attn.${block}`, h, size, channels) : h;
            skips.push(h);
        }
        if (level !== mults.length - 1) {
            skips.push(new L.Conv2D({ "filters": channels, "kernelSize": 3, "strides": 2, "padding": "same", "name": `down.${level}.downsample.conv` }).connect(skips.at(-1)));
            size /= 2;
        }
    });
    let h = resnet("mid.block_1", skips.at(-1), channels, channels);
    h = resnet("mid.block_2", attend("mid.attn_1", h, size, channels), channels, channels);
    for (let level = mults.length - 1; level >= 0; level--) {
        for (let block = 0; block <= blocks; block++) {
            const skip = skips.pop();
            const skipChannels = block === blocks ? ch * inMults[level] : ch * mults[level];
            h = resnet(`up.${level}.block.${block}`, new L.Concatenate({ "axis": -1 }).connect(h, skip), channels + skipChannels, ch * mults[level]);
            channels = ch * mults[level];
            h = attention.includes(size) ? attend(`up.${level}.attn.${block}`, h, size, channels) : h;
        }
        if (level !== 0) {
            h = conv(`up.${level}.upsample.conv`, channels, new L.Resize({ "scale": 2, "method": "nearest" }).connect(h));
            size *= 2;
        }
    }
    return { "inputs": [images, timesteps], "output": conv("conv_out", 3, silu(norm("norm_out", h))) };
}
