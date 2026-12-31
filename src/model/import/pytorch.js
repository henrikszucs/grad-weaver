// PyTorch's layouts, for importWeights() with { layout: "pytorch" } (index.js): for each layer type
// whose work a torch.nn module does, where that module's state_dict keeps each of the layer's
// weights, and how (convert.js). A layer's module is at a prefix of the keys: its name, or what
// the option `names` gives for it ("" for a module saved on its own, whose keys have none); a layer
// of a model that a Nested layer holds is a submodule of the Nested layer's ("backbone.dense_1"). The
// table is in the docs, on the page of models; a layer's class may add to it (`static
// pytorchLayout`, a custom layer's). A Dense tied to an Embedding (`tiedTo`) has no
// kernel of its own: its module's `weight` is the Embedding's table, which is read from there
// where the file has no key of the Embedding's (GPT-2's `lm_head.weight` for `wte.weight`). GPT-2's
// Conv1D modules hold [in, out], as a Dense layer's kernel is: the option `conv1d` names the Dense
// layers that read one as it is, since a square matrix cannot tell its layout.

import { TIED } from "../../layers/layer.js";
import { as, at, blocks, columnBlock, firstRows, kernel, moduleOf, squeezed, stacked, summed, vectorBlocks } from "./convert.js";

// nn.Linear and the convolutions: a kernel and a bias.
const projection = (module) => ({ "kernel": kernel(at(module, "weight")), "bias": as(at(module, "bias")) });

// GPT-2's Conv1D (transformers'), for a Dense layer that the option `conv1d` names: its weight
// [in, out] is a kernel as ours is, as it is.
const conv1dProjection = (module) => ({ "kernel": as(at(module, "weight")), "bias": as(at(module, "bias")) });

// The key of a layer of one parameter: the module's own where the file has it, a parameter of no
// module (ConvNeXt's `features.1.0.layer_scale`, ViT's `vit.embeddings.cls_token`), else the first
// of `names` under it that the file has (a module's `weight`, timm's `gamma`).
const ownKey = (module, has, names) => (has(module) ? module : names.map((name) => at(module, name)).find(has) ?? at(module, names[0]));

// The normalizations: an affine transform, `weight` and `bias`.
const affine = (module) => ({ "gamma": as(at(module, "weight")), "beta": as(at(module, "bias")) });

// nn.RNN, nn.LSTM and nn.GRU, layer 0 (`suffix` "_l0", or "_l0_reverse" for the backward layer of
// a bidirectional one). nn.RNN and nn.LSTM have our gates in our order (an LSTM's i, f, g, o);
// their two biases are a layer's with recurrentBias, [bias_ih, bias_hh], or else summed into its
// one. nn.GRU's are r, z, n where ours are z, r, n, and it resets after the product, as a GRU
// with resetAfter does, whose bias is [input bias, recurrent bias].
function recurrent(module, suffix, gates) {
    const key = (name) => at(module, `${name}${suffix}`);
    if (gates !== "gru") {
        const bias = (variable) => (variable.shape.length === 2 ? stacked([as(key("bias_ih")), as(key("bias_hh"))]) : summed(key("bias_ih"), key("bias_hh")));
        return { "kernel": kernel(key("weight_ih")), "recurrentKernel": kernel(key("weight_hh")), bias };
    }
    const order = [1, 0, 2];
    return {
        "kernel": blocks(key("weight_ih"), 3, order),
        "recurrentKernel": blocks(key("weight_hh"), 3, order),
        "bias": (variable) => variable.shape.length === 2
            ? stacked([vectorBlocks(key("bias_ih"), 3, order), vectorBlocks(key("bias_hh"), 3, order)])
            : "a GRU with resetAfter: false, which nn.GRU does not have"
    };
}


// nn.MultiheadAttention (with batch_first=True): the query, key and value projections in one
// matrix [3 · E, E], or three where key and value have other sizes, their biases in one, and
// out_proj. Or transformers' attention modules of its newer models (ViT's, CLIP's): Linear
// modules q_proj, k_proj, v_proj and o_proj, as grouped-query attention's.
function attention(module, has) {
    if (has(at(module, "q_proj.weight"))) {
        return groupedAttention(module);
    }
    if (has(at(module, "c_attn.weight"))) {
        return gpt2Attention(module);
    }
    const joined = has(at(module, "in_proj_weight"));
    const projection = (part, name) => ({
        [`${name}/kernel`]: joined ? blocks(at(module, "in_proj_weight"), 3, [part]) : kernel(at(module, `${name[0]}_proj_weight`)),
        [`${name}/bias`]: vectorBlocks(at(module, "in_proj_bias"), 3, [part])
    });
    return {
        ...projection(0, "query"),
        ...projection(1, "key"),
        ...projection(2, "value"),
        "output/kernel": kernel(at(module, "out_proj.weight")),
        "output/bias": as(at(module, "out_proj.bias"))
    };
}

// GPT-2's attention (transformers' GPT2Attention): c_attn, a Conv1D [E, 3 · E] whose columns are
// the query's, key's and value's projections side by side, their biases in one; and c_proj, a
// Conv1D [E, E]. A Conv1D holds [in, out], as our kernels are: nothing is transposed.
function gpt2Attention(module) {
    const part = (index, name) => ({
        [`${name}/kernel`]: columnBlock(at(module, "c_attn.weight"), 3, index),
        [`${name}/bias`]: vectorBlocks(at(module, "c_attn.bias"), 3, [index])
    });
    return { ...part(0, "query"), ...part(1, "key"), ...part(2, "value"), "output/kernel": as(at(module, "c_proj.weight")), "output/bias": as(at(module, "c_proj.bias")) };
}

// Grouped-query attention as Llama's, Mistral's and Qwen's attention modules hold it ("self_attn"):
// q_proj, k_proj, v_proj and o_proj, Linear modules, with biases where the layer has them.
const groupedAttention = (module) => Object.fromEntries([["query", "q"], ["key", "k"], ["value", "v"], ["output", "o"]].flatMap(([name, letter]) => [
    [`${name}/kernel`, kernel(at(module, `${letter}_proj.weight`))],
    [`${name}/bias`, as(at(module, `${letter}_proj.bias`))]
]));

// Layer type -> (module, suffix, has) -> { local variable name -> a conversion, or a function of
// the variable that gives one or says why there is none }.
const LAYOUTS = {
    "dense": projection,
    "conv1d": projection,
    "conv2d": projection,
    "conv3d": projection,
    "conv1dTranspose": projection,
    "conv2dTranspose": projection,
    "conv3dTranspose": projection,
    "depthwiseConv1d": projection,
    "depthwiseConv2d": projection,
    "batchNormalization": (module) => ({ ...affine(module), "movingMean": as(at(module, "running_mean")), "movingVariance": as(at(module, "running_var")) }),
    "layerNormalization": affine,
    "groupNormalization": affine,
    "rmsNormalization": (module) => ({ "scale": as(at(module, "weight")) }),
    "embedding": (module) => ({ "embeddings": as(at(module, "weight")) }),
    // An nn.Embedding of positions, or a parameter of them (ViT's [1, positions, dim]), of which a
    // model of fewer steps takes the first rows.
    "positionEmbedding": (module, suffix, has) => ({ "positions": firstRows(ownKey(module, has, ["weight"])) }),
    "layerScale": (module, suffix, has) => ({ "gamma": squeezed(ownKey(module, has, ["weight", "gamma"])) }),
    "classToken": (module, suffix, has) => ({ "token": squeezed(ownKey(module, has, ["weight"])) }),
    "multiHeadAttention": (module, suffix, has) => attention(module, has),
    "groupQueryAttention": groupedAttention,
    "simpleRnn": (module, suffix) => recurrent(module, suffix, "simpleRnn"),
    "lstm": (module, suffix) => recurrent(module, suffix, "lstm"),
    "gru": (module, suffix) => recurrent(module, suffix, "gru")
};

// The layout a layer's class declares, `static pytorchLayout`: each variable's key under the
// layer's module ("" for the module's own key, a parameter of no module), read as it is or with
// axes of 1 dropped (squeezed()). Null where it declares none.
function declaredLayout(layer, module, type) {
    const declared = layer?.constructor?.pytorchLayout;
    if (declared === undefined || declared === null) {
        return null;
    }
    if (typeof declared !== "object" || Array.isArray(declared) || Object.values(declared).some((key) => typeof key !== "string")) {
        throw new TypeError(`importWeights(): the "pytorchLayout" of layers of type ${type} must map each variable's name to its key under the layer's module, a string ("" for the module's own key).`);
    }
    return Object.fromEntries(Object.entries(declared).map(([variable, key]) => [variable, squeezed(key === "" ? module : at(module, key))]));
}

// Keys of a module's state_dict that hold no weight of the layer, by (module, has): BatchNorm's count
// of batches, and GPT-2's causal masks, buffers that its older versions saved (OpenAI's file has
// "h.0.attn.bias").
const COUNTERS = {
    "batchNormalization": () => ["num_batches_tracked"],
    "multiHeadAttention": (module, has) => (has(at(module, "c_attn.weight")) ? ["bias", "masked_bias"] : [])
};

/**
 * Where a model's weights are in a file of PyTorch's layouts. `layers` are the model's layer
 * nodes (built.layers: { name, type, prefix, inner, layer }), `weights` its weight variables by name,
 * `has(key)` whether the file has a key, `names` layer name -> module prefix, and `conv1d` the
 * Dense layers (true: all) whose modules are GPT-2's Conv1D. Returns { conversions: variable name
 * -> conversion, reasons: variable name -> why it has none, consumed(key): true for a key that
 * holds no weight }.
 */
export function pytorchPlan(layers, weights, has, names, conv1d = false) {
    const conversions = new Map();
    const reasons = new Map();
    const consumed = new Set();
    // The weights of a layer (prefix), but those of the layers inside it.
    const ownWeights = ({ prefix, inner }) => [...weights.values()].filter(({ name }) => name.startsWith(`${prefix}/`)
        && !inner.some((layer) => name.startsWith(`${layer.prefix}/`)));
    const dense = new Set();
    const walk = (layer, module, suffix) => {
        const { prefix, type, inner } = layer;
        if (type === "bidirectional") {
            walk(inner[0], module, "_l0");
            walk(inner[1], module, "_l0_reverse");
        } else if (type === "timeDistributed") {
            walk(inner[0], module, suffix);
        }
        if (type === "dense") {
            dense.add(prefix);
        }
        const fromConv1d = type === "dense" && (conv1d === true || (Array.isArray(conv1d) && conv1d.includes(prefix)));
        const table = fromConv1d ? conv1dProjection(module) : LAYOUTS[type]?.(module, suffix, has);
        const declared = declaredLayout(layer.layer, module, type);
        const layout = { ...table, ...declared };
        for (const variable of ownWeights(layer)) {
            const local = variable.name.slice(prefix.length + 1);
            const found = typeof layout[local] === "function" ? layout[local](variable) : layout[local];
            if (typeof found === "object") {
                conversions.set(variable.name, found);
            } else {
                reasons.set(variable.name, found ?? (table || declared ? `PyTorch's layout of a ${type} layer has nothing for it` : `no PyTorch layout is known for layers of type ${type}`));
            }
        }
        (COUNTERS[type]?.(module, has) ?? []).forEach((name) => consumed.add(at(module, name)));
    };
    const moduleAt = (prefix) => moduleOf(prefix, names);
    const seen = new Set();
    for (const layer of layers) {
        if (!seen.has(layer.prefix)) {
            seen.add(layer.prefix);
            walk(layer, moduleAt(layer.prefix), "_l0");
        }
    }
    const unknown = Array.isArray(conv1d) ? conv1d.filter((name) => !dense.has(name)) : [];
    if (unknown.length > 0) {
        throw new Error(`importWeights(): "conv1d" names ${unknown.map((name) => `"${name}"`).join(", ")}, which this model has no Dense layer of.`);
    }
    // A tied Dense's `weight` is its Embedding's table, [units, features] as PyTorch keeps a
    // Linear's: the table is read from it where the Embedding's own key is not in the file, and
    // the key holds no weight of its own where it is.
    for (const { prefix, layer } of layers) {
        const embedding = layer?.[TIED] ?? null;
        if (embedding !== null) {
            // In the model a Nested layer holds, the Embedding is named under it as the Dense is.
            const own = `${prefix.slice(0, prefix.lastIndexOf("/") + 1)}${embedding.name}`;
            const table = `${own}/embeddings`;
            const tied = at(moduleAt(prefix), "weight");
            if (has(tied) && conversions.has(table) && !has(at(moduleAt(own), "weight"))) {
                conversions.set(table, as(tied));
            } else {
                consumed.add(tied);
            }
        }
    }
    return { conversions, reasons, "consumed": (key) => consumed.has(key) };
}
