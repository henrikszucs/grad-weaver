// A vision transformer (Dosovitskiy et al., 2021) as transformers builds it to classify images
// (ViTForImageClassification, DeiT's published architecture), ported to GradWeaver's layers as a
// user porting it would, each named as transformers' module, so that importWeights() with
// { layout: "pytorch" } finds its weights (its attention's q_proj, k_proj, v_proj and o_proj too,
// and the class token and the positions, parameters at their own keys): the image cut into
// patches by a convolution of the patches' size and stride, the class token before them, the
// positions' table added; layers of a layer normalization, self-attention and its residual sum, a
// layer normalization, a feed-forward layer of exact GELU and its residual sum (each branch
// through stochastic depth, as timm's DeiT has it); a last normalization, and the classifier on
// the class token's vector.

/**
 * The layers of a vision transformer of `classes` scores on images of `size` ([height, width],
 * multiples of `patch`): `width`, `layers`, `heads`, `inner` (the feed-forward layers' width) and
 * the normalizations' `epsilon` (DeiT-tiny's by default); an Input of `dtype`; `stochasticDepth`
 * the rate of the last layer's branches (timm's `drop_path_rate`, 0 by default, as transformers'
 * ViT has none), the others' in proportion to their place. Gives { input, output }.
 */
export function vit(gw, { classes, size, patch = 16, width = 192, layers = 12, heads = 3, inner = 768, epsilon = 1e-12, dtype = "float32", stochasticDepth = 0 }) {
    const L = gw.layers;
    const normalized = (name, x) => new L.LayerNormalization({ epsilon, name }).connect(x);
    const input = new L.Input({ "shape": [...size, 3], dtype, "name": "images" });
    const count = (size[0] / patch) * (size[1] / patch);
    const patches = new L.Conv2D({ "filters": width, "kernelSize": patch, "strides": patch, "padding": "valid", "useBias": true, "name": "vit.embeddings.patch_embeddings.projection" }).connect(input);
    const tokens = new L.ClassToken({ "name": "vit.embeddings.cls_token" }).connect(new L.Reshape({ "targetShape": [count, width] }).connect(patches));
    let x = new L.PositionEmbedding({ "name": "vit.embeddings.position_embeddings" }).connect(tokens);
    for (let layer = 0; layer < layers; layer++) {
        const name = `vit.layers.${layer}`;
        const dropped = (branch) => new L.StochasticDepth({ "rate": layers > 1 ? (stochasticDepth * layer) / (layers - 1) : stochasticDepth }).connect(branch);
        const attended = new L.MultiHeadAttention({ heads, "keyDim": width / heads, "name": `${name}.attention` }).connect(normalized(`${name}.layernorm_before`, x));
        x = new L.Add().connect(dropped(attended), x);
        const hidden = new L.Dense({ "units": inner, "activation": "geluExact", "name": `${name}.mlp.fc1` }).connect(normalized(`${name}.layernorm_after`, x));
        x = new L.Add().connect(dropped(new L.Dense({ "units": width, "name": `${name}.mlp.fc2` }).connect(hidden)), x);
    }
    const first = new L.Flatten().connect(new L.Cropping1D({ "cropping": [0, count] }).connect(normalized("vit.layernorm", x)));
    const output = new L.Dense({ "units": classes, "name": "classifier" }).connect(first);
    return { input, output };
}
