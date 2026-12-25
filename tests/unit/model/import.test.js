// Model.importWeights() of safetensors files (src/model/import/): the PyTorch export loads back
// unchanged, quantized too; `names` and `strict`; PyTorch's layouts converted (here against
// tensors this test rearranges itself; tests/reference/pytorch-import.test.js runs PyTorch); and
// what is refused, with a message that says what to do.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { writeSafetensors } from "../../../src/model/safetensors/index.js";
import { concatBytes, exportBytes } from "../../helpers/models.js";

const L = gw.layers;

const create = (inputs, output) => gw.model.create({ inputs, "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });

// A model of two dense layers with the names given.
const dense = (first = "hidden", second = "scores") => {
    const input = new L.Input({ "shape": [3] });
    return create([input], new L.Dense({ "units": 2, "name": second }).connect(new L.Dense({ "units": 4, "name": first }).connect(input)));
};

// The model.safetensors of a PyTorch export.
async function exportedWeights(model, options = {}) {
    const chunks = [];
    await model.export((chunk, file) => file === "model.safetensors" && chunks.push(chunk), { "format": "pytorch", ...options });
    return concatBytes(chunks);
}

// A safetensors file of { key: [shape, values] }, in float32.
async function fileOf(tensors) {
    const chunks = [];
    const list = Object.entries(tensors).map(([key, [shape, values]]) => ({ key, "dtype": "float32", shape, "values": async () => Float32Array.from(values) }));
    for await (const chunk of writeSafetensors(list, {})) {
        chunks.push(chunk);
    }
    return concatBytes(chunks);
}

// The weights of a model as arrays, by name.
async function weightsOf(model) {
    const tensors = await model.getWeights();
    const values = {};
    for (const [name, tensor] of Object.entries(tensors)) {
        values[name] = Array.from(await tensor.data());
        tensor.dispose();
    }
    return values;
}

// A matrix [rows, columns] of values (in rows) transposed.
const transposed = (values, rows, columns) => Array.from({ "length": values.length }, (_, index) => values[(index % rows) * columns + Math.floor(index / rows)]);

test("importWeights() loads the weights of a PyTorch export back unchanged, of layers with any name, quantized too", async () => {
    const make = () => {
        const input = new L.Input({ "shape": [5, 3] });
        const odd = new L.Dense({ "units": 4, "name": "1st layer" }).connect(input);
        const reserved = new L.Bidirectional({ "layer": new L.GRU({ "units": 2, "name": "gru" }), "name": "forward" }).connect(odd);
        return create([input], new L.Dense({ "units": 2, "name": "scores" }).connect(reserved));
    };
    const source = await make();
    const target = await make();
    await target.importWeights(await exportedWeights(source));
    assert.deepEqual(await weightsOf(target), await weightsOf(source));
    // A quantized export gives what its codes stand for, as a model file of the same does.
    const fromModelFile = await make();
    await fromModelFile.importWeights(await exportBytes(source, { "quantize": "int8" }));
    await target.importWeights(await exportedWeights(source, { "quantize": "int8" }));
    assert.deepEqual(await weightsOf(target), await weightsOf(fromModelFile));
    [source, target, fromModelFile].forEach((model) => model.dispose());
});

test("importWeights() of a safetensors file: names, strict, and what it refuses", async () => {
    const source = await dense();
    const bytes = await exportedWeights(source);
    const expected = await weightsOf(source);
    // `names` puts a layer's weights under another prefix.
    const renamed = await dense("encoder", "head");
    await renamed.importWeights(bytes, { "names": { "encoder": "hidden", "head": "scores" } });
    assert.deepEqual(Object.values(await weightsOf(renamed)), Object.values(expected));
    // Without them the weights differ, which `strict` refuses with both lists, and `strict: false` passes over.
    await assert.rejects(renamed.importWeights(bytes), /the weights of the file and of this model differ\. Not in the file: encoder\/kernel \(the file has no encoder\.kernel\), .* Not in this model: hidden\.kernel, hidden\.bias, scores\.kernel, scores\.bias\. Pass \{ strict: false \}/);
    const partly = await dense("hidden", "head");
    await partly.importWeights(bytes, { "strict": false });
    assert.deepEqual((await weightsOf(partly))["hidden/kernel"], expected["hidden/kernel"]);
    // Shapes are checked before anything is set.
    const wider = await (async () => {
        const input = new L.Input({ "shape": [3] });
        return create([input], new L.Dense({ "units": 2, "name": "scores" }).connect(new L.Dense({ "units": 5, "name": "hidden" }).connect(input)));
    })();
    const before = await weightsOf(wider);
    await assert.rejects(wider.importWeights(bytes), /variable "hidden\/kernel" has shape \[3, 5\] in this model, so "hidden\.kernel" needs shape \[3, 5\], but has \[3, 4\] in the file/);
    assert.deepEqual(await weightsOf(wider), before);
    // Two weights at one key, options of the wrong kind, and a file of neither format.
    const twins = await (async () => {
        const input = new L.Input({ "shape": [3] });
        return create([input], new L.Dense({ "units": 2, "name": "a_b" }).connect(new L.Dense({ "units": 2, "name": "a-b" }).connect(input)));
    })();
    await assert.rejects(twins.importWeights(await fileOf({ "a_b.kernel": [[3, 2], new Array(6).fill(1)] }), { "strict": false }), /weights "a-b\/kernel" and "a_b\/kernel" of this model are both at "a_b\.kernel" of the file\. Say where their layers are with \{ names \}/);
    await assert.rejects(renamed.importWeights(bytes, { "names": { "decoder": "x" } }), /"names" names "decoder", which this model has no layer of that holds weights/);
    await assert.rejects(renamed.importWeights(bytes, { "names": ["hidden"] }), /"names" must be an object/);
    await assert.rejects(renamed.importWeights(bytes, { "layout": "tfjs" }), /"layout" must be "gradweaver", "pytorch", "source" or "keras"/);
    await assert.rejects(source.importWeights(await exportBytes(source), { "layout": "gradweaver" }), /"layout", "names", "key" and "files" are for safetensors and PyTorch files, and this is a GradWeaver model file/);
    await assert.rejects(source.importWeights(new TextEncoder().encode("not a file of weights")), /importWeights\(\) reads a GradWeaver model file, a safetensors file, a PyTorch file, the index of a sharded checkpoint, an ONNX file, a Keras file, an HDF5 file \(Keras's \.weights\.h5 or \.h5\) or a NumPy \.npz file, and this is none of them: its first bytes are 6e 6f 74 20/);
    // A file is named by its format once its first bytes tell it.
    await assert.rejects(source.importWeights(bytes.slice(0, bytes.length - 3)), /The safetensors file ends in the bytes of tensor "scores\.bias"; it is truncated/);
    const modelFile = await exportBytes(source);
    await assert.rejects(source.importWeights(modelFile.slice(0, modelFile.length - 3)), /The model file ends in the values of variable "scores\/bias"; it is truncated/);
    await assert.rejects(source.importWeights(Uint8Array.of(1, 2)), /The file of weights ends in its first bytes; it is truncated/);
    // PyTorch's layout needs the layer types, which a loaded model does not have.
    const loaded = await gw.model.import(await exportBytes(source));
    await assert.rejects(loaded.importWeights(bytes, { "layout": "pytorch" }), /PyTorch's layout is converted by layer type, which a loaded model does not know\. Read the file with gw\.data\.readTensors\(\) and set the weights with setWeights\(\)/);
    await loaded.importWeights(bytes);
    [source, renamed, partly, wider, twins, loaded].forEach((model) => model.dispose());
});

test("importWeights() with PyTorch's layout: kernels transposed, a GRU's gates reordered, attention's projections cut", async () => {
    const input = new L.Input({ "shape": [4, 3] });
    const conv = new L.Conv1D({ "filters": 2, "kernelSize": 2, "padding": "same", "name": "conv" }).connect(input);
    const gru = new L.GRU({ "units": 2, "returnSequences": true, "name": "gru" }).connect(conv);
    const attention = new L.MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "attention" }).connect(gru);
    const norm = new L.BatchNormalization({ "name": "norm" }).connect(attention);
    const model = await create([input], new L.Dense({ "units": 1, "name": "linear" }).connect(norm));
    const ours = await weightsOf(model);
    // Our weights as PyTorch holds them, rearranged here by index.
    const k = ours["conv/kernel"];
    const convWeight = Array.from({ "length": 12 }, (_, index) => {
        const [out, inside, tap] = [Math.floor(index / 6), Math.floor(index / 2) % 3, index % 2];
        return k[(tap * 3 + inside) * 2 + out];
    });
    // Our gates z, r, n as PyTorch's r, z, n: columns [r | z | n] of our matrices, as rows.
    const gates = (values, rows) => {
        const torch = transposed(values, rows, 6);
        return [...torch.slice(2 * rows, 4 * rows), ...torch.slice(0, 2 * rows), ...torch.slice(4 * rows)];
    };
    const gateBias = (values) => [...values.slice(2, 4), ...values.slice(0, 2), ...values.slice(4, 6)];
    const file = await fileOf({
        "conv.weight": [[2, 3, 2], convWeight],
        "conv.bias": [[2], ours["conv/bias"]],
        "gru.weight_ih_l0": [[6, 2], gates(ours["gru/kernel"], 2)],
        "gru.weight_hh_l0": [[6, 2], gates(ours["gru/recurrentKernel"], 2)],
        "gru.bias_ih_l0": [[6], gateBias(ours["gru/bias"].slice(0, 6))],
        "gru.bias_hh_l0": [[6], gateBias(ours["gru/bias"].slice(6))],
        "attention.in_proj_weight": [[6, 2], ["query", "key", "value"].flatMap((name) => transposed(ours[`attention/${name}/kernel`], 2, 2))],
        "attention.in_proj_bias": [[6], ["query", "key", "value"].flatMap((name) => ours[`attention/${name}/bias`])],
        "attention.out_proj.weight": [[2, 2], transposed(ours["attention/output/kernel"], 2, 2)],
        "attention.out_proj.bias": [[2], ours["attention/output/bias"]],
        "norm.weight": [[2], ours["norm/gamma"]],
        "norm.bias": [[2], ours["norm/beta"]],
        "norm.running_mean": [[2], ours["norm/movingMean"]],
        "norm.running_var": [[2], ours["norm/movingVariance"]],
        "norm.num_batches_tracked": [[], [0]],
        "linear.weight": [[1, 2], transposed(ours["linear/kernel"], 2, 1)],
        "linear.bias": [[1], ours["linear/bias"]]
    });
    const fresh = await (async () => {
        const x = new L.Input({ "shape": [4, 3] });
        const c = new L.Conv1D({ "filters": 2, "kernelSize": 2, "padding": "same", "name": "conv" }).connect(x);
        const g = new L.GRU({ "units": 2, "returnSequences": true, "name": "gru" }).connect(c);
        const a = new L.MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "attention" }).connect(g);
        const n = new L.BatchNormalization({ "name": "norm" }).connect(a);
        return create([x], new L.Dense({ "units": 1, "name": "linear" }).connect(n));
    })();
    await fresh.importWeights(file, { "layout": "pytorch" });
    const loaded = await weightsOf(fresh);
    for (const [name, values] of Object.entries(ours)) {
        assert.deepEqual(loaded[name], values, name);
    }
    model.dispose();
    fresh.dispose();
});

test("importWeights() with PyTorch's layout: an LSTM's and an RNN's two biases, two rows with recurrentBias, their sum without", async () => {
    // nn.LSTM's and nn.RNN's gates are ours, in our order: their biases are ours as they are.
    for (const [Kind, gates] of [[L.LSTM, 4], [L.SimpleRNN, 1]]) {
        const width = gates * 2;
        const make = async (recurrentBias) => {
            const sequence = new L.Input({ "shape": [3, 2] });
            return create([sequence], new Kind({ "units": 2, recurrentBias, "name": "rnn" }).connect(sequence));
        };
        const [inputBias, stateBias] = [Array.from({ "length": width }, (_, index) => index / 4), Array.from({ "length": width }, (_, index) => -index / 8)];
        const file = await fileOf({
            "rnn.weight_ih_l0": [[width, 2], new Array(2 * width).fill(0.5)],
            "rnn.weight_hh_l0": [[width, 2], new Array(2 * width).fill(0.25)],
            "rnn.bias_ih_l0": [[width], inputBias],
            "rnn.bias_hh_l0": [[width], stateBias]
        });
        const [two, one] = [await make(true), await make(false)];
        await two.importWeights(file, { "layout": "pytorch", "strict": true });
        await one.importWeights(file, { "layout": "pytorch", "strict": true });
        assert.deepEqual((await weightsOf(two))["rnn/bias"], [...inputBias, ...stateBias], Kind.className);
        assert.deepEqual((await weightsOf(one))["rnn/bias"], inputBias.map((value, index) => value + stateBias[index]), Kind.className);
        two.dispose();
        one.dispose();
    }
});

test("importWeights() with PyTorch's layout names a layer it has no layout for, and a GRU without resetAfter", async () => {
    const input = new L.Input({ "shape": [4, 4, 2] });
    const model = await create([input], new L.SeparableConv2D({ "filters": 2, "kernelSize": 3, "name": "separable" }).connect(input));
    await assert.rejects(model.importWeights(await fileOf({}), { "layout": "pytorch" }), /Not in the file: separable\/depthwiseKernel \(no PyTorch layout is known for layers of type separableConv2d\)/);
    const sequence = new L.Input({ "shape": [3, 2] });
    const gru = await create([sequence], new L.GRU({ "units": 2, "resetAfter": false, "name": "gru" }).connect(sequence));
    await assert.rejects(gru.importWeights(await fileOf({}), { "layout": "pytorch", "strict": true }), /gru\/bias \(a GRU with resetAfter: false, which nn\.GRU does not have\)/);
    model.dispose();
    gru.dispose();
});

test("importWeights() with PyTorch's layout: a PositionEmbedding takes the first rows of a longer table of positions, and refuses a shorter one", async () => {
    // A published model's table of positions (BERT's 512 rows, GPT-2's 1024) for fewer steps.
    const tokens = new L.Input({ "shape": [3, 2] });
    const model = await create([tokens], new L.PositionEmbedding({ "name": "positions" }).connect(tokens));
    const table = Array.from({ "length": 5 * 2 }, (_, index) => index / 10);
    await model.importWeights(await fileOf({ "positions.weight": [[5, 2], table] }), { "layout": "pytorch" });
    assert.deepEqual(Array.from((await weightsOf(model))["positions/positions"]), table.slice(0, 6).map(Math.fround));
    await assert.rejects(model.importWeights(await fileOf({ "positions.weight": [[2, 2], table.slice(0, 4)] }), { "layout": "pytorch" }), /"positions\.weight" needs shape \[3 or more, 2\] in PyTorch's layout, but has \[2, 2\]/);
    await assert.rejects(model.importWeights(await fileOf({ "positions.weight": [[5, 3], table.concat(table).slice(0, 15)] }), { "layout": "pytorch" }), /needs shape \[3 or more, 2\]/);
    model.dispose();
});

test("importWeights() with PyTorch's layout: a parameter of no module at its own key, its axes of 1 aside (layer scale, class token, positions)", async () => {
    // torchvision's ConvNeXt holds a block's layer scale [channels, 1, 1] as a parameter of the
    // block, transformers' ViT its class token [1, 1, width] and its positions [1, positions, width].
    const patches = new L.Input({ "shape": [3, 2] });
    const scaled = new L.LayerScale({ "name": "features.1.0.layer_scale" }).connect(patches);
    const tokens = new L.ClassToken({ "name": "vit.embeddings.cls_token" }).connect(scaled);
    const model = await create([patches], new L.PositionEmbedding({ "name": "vit.embeddings.position_embeddings" }).connect(tokens));
    const table = Array.from({ "length": 6 * 2 }, (_, index) => index / 10);
    const published = {
        "features.1.0.layer_scale": [[2, 1, 1], [0.5, 0.25]],
        "vit.embeddings.cls_token": [[1, 1, 2], [0.125, -0.125]],
        "vit.embeddings.position_embeddings": [[1, 6, 2], table]
    };
    await model.importWeights(await fileOf(published), { "layout": "pytorch", "strict": true });
    const weights = await weightsOf(model);
    assert.deepEqual(weights["features.1.0.layer_scale/gamma"], [0.5, 0.25]);
    assert.deepEqual(weights["vit.embeddings.cls_token/token"], [0.125, -0.125]);
    assert.deepEqual(weights["vit.embeddings.position_embeddings/positions"], table.slice(0, 8).map(Math.fround));
    await assert.rejects(model.importWeights(await fileOf({ ...published, "features.1.0.layer_scale": [[3, 1, 1], [1, 2, 3]] }), { "layout": "pytorch" }),
        /"features\.1\.0\.layer_scale" needs shape \[2\] \(axes of 1 aside\) in PyTorch's layout, but has \[3, 1, 1\]/);
    await assert.rejects(model.importWeights(await fileOf({ ...published, "vit.embeddings.position_embeddings": [[2, 6, 2], table.concat(table)] }), { "layout": "pytorch" }),
        /needs shape \[4 or more, 2\]/);
    model.dispose();
    // A layer scale of a module of its own: its weight, or timm's gamma.
    for (const key of ["scale.weight", "scale.gamma"]) {
        const input = new L.Input({ "shape": [2] });
        const own = await create([input], new L.LayerScale({ "name": "scale" }).connect(input));
        await own.importWeights(await fileOf({ [key]: [[2], [3, 4]] }), { "layout": "pytorch", "strict": true });
        assert.deepEqual((await weightsOf(own))["scale/gamma"], [3, 4], key);
        await assert.rejects(own.importWeights(await fileOf({}), { "layout": "pytorch", "strict": true }), /Not in the file: scale\/gamma/);
        own.dispose();
    }
});

test("importWeights() with PyTorch's layout: a layer of one's own says where its variables are (static pytorchLayout)", async () => {
    // A graph attention layer's parameters, as PyTorch Geometric keeps them: att_src and att_dst
    // [1, heads, size], each a parameter of the module, and its bias.
    class Attending extends L.Layer {
        static typeName = "attending";
        static pytorchLayout = { "att_src": "att_src", "att_dst": "att_dst", "bias": "bias" };

        build([shape]) {
            this.source = this.addVariable("att_src", [2, 3]);
            this.target = this.addVariable("att_dst", [2, 3]);
            this.bias = this.addVariable("bias", [shape.at(-1)]);
        }

        call([x], ops) {
            const scale = ops.reduceSum(ops.mul(ops.read(this.source), ops.read(this.target)));
            return ops.add(ops.mul(x, scale), ops.read(this.bias));
        }
    }
    // A vector at the module's own key: a parameter of no module.
    class Token extends L.Layer {
        static typeName = "token";
        static pytorchLayout = { "token": "" };

        build([shape]) {
            this.token = this.addVariable("token", [shape.at(-1)]);
        }

        call([x], ops) {
            return ops.add(x, ops.read(this.token));
        }
    }
    const values = (count, from) => Array.from({ "length": count }, (_, index) => from + index / 8);
    const input = new L.Input({ "shape": [4, 6] });
    const attended = new Attending({ "name": "conv1" }).connect(input);
    const steps = new L.TimeDistributed({ "layer": new Token(), "name": "steps" }).connect(attended);
    const model = await create([input], new Token({ "name": "vit.cls_token" }).connect(steps));
    const published = {
        "conv1.att_src": [[1, 2, 3], values(6, 0)],
        "conv1.att_dst": [[1, 2, 3], values(6, 1)],
        "conv1.bias": [[6], values(6, 2)],
        "steps": [[6], values(6, 3)],
        "vit.cls_token": [[1, 1, 6], values(6, 4)]
    };
    await model.importWeights(await fileOf(published), { "layout": "pytorch", "strict": true });
    const weights = await weightsOf(model);
    assert.deepEqual(weights["conv1/att_src"], values(6, 0));
    assert.deepEqual(weights["conv1/att_dst"], values(6, 1));
    assert.deepEqual(weights["conv1/bias"], values(6, 2));
    assert.deepEqual(weights[Object.keys(weights).find((name) => name.startsWith("steps/"))], values(6, 3), "TimeDistributed's layer, at its module");
    assert.deepEqual(weights["vit.cls_token/token"], values(6, 4));
    // A key the file lacks, and a shape that does not fit, are refused by name.
    const { "conv1.bias": bias, ...lacking } = published;
    assert.ok(bias);
    await assert.rejects(model.importWeights(await fileOf(lacking), { "layout": "pytorch", "strict": true }), /Not in the file: conv1\/bias \(the file has no conv1\.bias\)/);
    await assert.rejects(model.importWeights(await fileOf({ ...published, "conv1.att_src": [[3, 2], values(6, 0)] }), { "layout": "pytorch" }),
        /"conv1\.att_src" needs shape \[2, 3\] \(axes of 1 aside\) in PyTorch's layout, but has \[3, 2\]/);
    model.dispose();
    // A variable the layout does not name is missing, as are those of a class that declares none;
    // a layout that is no map of keys is refused.
    const oneOf = async (Kind) => {
        const x = new L.Input({ "shape": [2] });
        return create([x], new Kind({ "name": "own" }).connect(x));
    };
    const twoVariables = (layout, typeName) => class extends L.Layer {
        static typeName = typeName;
        static pytorchLayout = layout;

        build() {
            this.a = this.addVariable("a", [2]);
            this.b = this.addVariable("b", [2]);
        }

        call([x], ops) {
            return ops.add(ops.add(x, ops.read(this.a)), ops.read(this.b));
        }
    };
    const file = await fileOf({ "own.a": [[2], [1, 2]], "own.b": [[2], [3, 4]] });
    const partly = await oneOf(twoVariables({ "a": "a" }, "partly"));
    await assert.rejects(partly.importWeights(file, { "layout": "pytorch", "strict": true }), /Not in the file: own\/b \(PyTorch's layout of a partly layer has nothing for it\)\. Not in this model: own\.b/);
    const plain = await oneOf(twoVariables(undefined, "plain"));
    await assert.rejects(plain.importWeights(file, { "layout": "pytorch", "strict": true }), /own\/a \(no PyTorch layout is known for layers of type plain\)/);
    const broken = await oneOf(twoVariables({ "a": "a", "b": 1 }, "broken"));
    await assert.rejects(broken.importWeights(file, { "layout": "pytorch" }), /the "pytorchLayout" of layers of type broken must map each variable's name to its key under the layer's module, a string/);
    [partly, plain, broken].forEach((each) => each.dispose());
    // On a layer of the library, it adds to the library's layout: a Dense with a scale of its own.
    class ScaledDense extends L.Dense {
        static pytorchLayout = { "scale": "scale" };

        build(shapes) {
            super.build(shapes);
            this.scale = this.addVariable("scale", [this.units]);
        }

        call(inputs, ops, context) {
            return ops.mul(super.call(inputs, ops, context), ops.read(this.scale));
        }
    }
    const scaled = await oneOf(class extends ScaledDense {
        constructor(options) {
            super({ ...options, "units": 3 });
        }
    });
    await scaled.importWeights(await fileOf({ "own.weight": [[3, 2], values(6, 0)], "own.bias": [[3], values(3, 1)], "own.scale": [[3], values(3, 2)] }), { "layout": "pytorch", "strict": true });
    const own = await weightsOf(scaled);
    assert.deepEqual(own["own/kernel"], transposed(values(6, 0), 3, 2));
    assert.deepEqual([own["own/bias"], own["own/scale"]], [values(3, 1), values(3, 2)]);
    scaled.dispose();
});

test("importWeights() with PyTorch's layout: a MultiHeadAttention reads transformers' q_proj, k_proj, v_proj and o_proj too, with their biases", async () => {
    const input = new L.Input({ "shape": [3, 4] });
    const model = await create([input], new L.MultiHeadAttention({ "heads": 2, "keyDim": 2, "name": "attention" }).connect(input));
    const matrix = (rows, columns, base) => Array.from({ "length": rows * columns }, (_, index) => base + index / 100);
    const tensors = {};
    ["q", "k", "v", "o"].forEach((letter, index) => {
        tensors[`attention.${letter}_proj.weight`] = [[4, 4], matrix(4, 4, index + 1)];
        tensors[`attention.${letter}_proj.bias`] = [[4], matrix(1, 4, index + 5)];
    });
    await model.importWeights(await fileOf(tensors), { "layout": "pytorch" });
    const weights = await weightsOf(model);
    ["query", "key", "value", "output"].forEach((name, index) => {
        assert.deepEqual(weights[`attention/${name}/kernel`], transposed(matrix(4, 4, index + 1), 4, 4).map(Math.fround), name);
        assert.deepEqual(weights[`attention/${name}/bias`], matrix(1, 4, index + 5).map(Math.fround), name);
    });
    model.dispose();
});

test("importWeights() with PyTorch's layout: a GroupQueryAttention reads Llama's q_proj, k_proj, v_proj and o_proj, transposed", async () => {
    const input = new L.Input({ "shape": [3, 4] });
    const model = await create([input], new L.GroupQueryAttention({ "headDim": 2, "queryHeads": 2, "keyValueHeads": 1, "useBias": false, "name": "self_attn" }).connect(input));
    const matrix = (rows, columns, base) => Array.from({ "length": rows * columns }, (_, index) => base + index / 100);
    const file = await fileOf({
        "self_attn.q_proj.weight": [[4, 4], matrix(4, 4, 1)],
        "self_attn.k_proj.weight": [[2, 4], matrix(2, 4, 2)],
        "self_attn.v_proj.weight": [[2, 4], matrix(2, 4, 3)],
        "self_attn.o_proj.weight": [[4, 4], matrix(4, 4, 4)]
    });
    await model.importWeights(file, { "layout": "pytorch" });
    const weights = await weightsOf(model);
    assert.deepEqual(weights["self_attn/query/kernel"], transposed(matrix(4, 4, 1), 4, 4).map(Math.fround));
    assert.deepEqual(weights["self_attn/key/kernel"], transposed(matrix(2, 4, 2), 2, 4).map(Math.fround));
    assert.deepEqual(weights["self_attn/value/kernel"], transposed(matrix(2, 4, 3), 2, 4).map(Math.fround));
    assert.deepEqual(weights["self_attn/output/kernel"], transposed(matrix(4, 4, 4), 4, 4).map(Math.fround));
    model.dispose();
});

test("importWeights() with PyTorch's layout: GPT-2's Conv1D read as it is (conv1d), its attention cut by columns (c_attn), its saved masks passed over", async () => {
    const make = async () => {
        const input = new L.Input({ "shape": [3, 4] });
        const attention = new L.MultiHeadAttention({ "heads": 2, "keyDim": 2, "name": "attention" }).connect(input);
        const hidden = new L.Dense({ "units": 4, "name": "hidden" }).connect(attention);
        return create([input], new L.Dense({ "units": 4, "name": "projection" }).connect(hidden));
    };
    const matrix = (rows, columns, base) => Array.from({ "length": rows * columns }, (_, index) => base + index / 100);
    // GPT-2's block as transformers' GPT2Block holds it: Conv1D weights [in, out], c_attn the
    // query's, key's and value's columns side by side; the causal mask an older version saved.
    const file = await fileOf({
        "h.0.attn.c_attn.weight": [[4, 12], matrix(4, 12, 1)],
        "h.0.attn.c_attn.bias": [[12], matrix(1, 12, 2)],
        "h.0.attn.c_proj.weight": [[4, 4], matrix(4, 4, 3)],
        "h.0.attn.c_proj.bias": [[4], matrix(1, 4, 4)],
        "h.0.attn.bias": [[1, 1, 3, 3], [1, 0, 0, 1, 1, 0, 1, 1, 1]],
        "h.0.attn.masked_bias": [[], [-1e4]],
        "h.0.mlp.c_fc.weight": [[4, 4], matrix(4, 4, 5)],
        "h.0.mlp.c_fc.bias": [[4], matrix(1, 4, 6)],
        "h.0.mlp.c_proj.weight": [[4, 4], matrix(4, 4, 7)],
        "h.0.mlp.c_proj.bias": [[4], matrix(1, 4, 8)]
    });
    const names = { "attention": "h.0.attn", "hidden": "h.0.mlp.c_fc", "projection": "h.0.mlp.c_proj" };
    const model = await make();
    await model.importWeights(file, { "layout": "pytorch", names, "conv1d": true });
    const weights = await weightsOf(model);
    const joined = matrix(4, 12, 1).map(Math.fround);
    ["query", "key", "value"].forEach((name, part) => {
        const columns = Array.from({ "length": 16 }, (_, index) => joined[Math.floor(index / 4) * 12 + part * 4 + index % 4]);
        assert.deepEqual(weights[`attention/${name}/kernel`], columns, name);
        assert.deepEqual(weights[`attention/${name}/bias`], matrix(1, 12, 2).slice(part * 4, part * 4 + 4).map(Math.fround), name);
    });
    assert.deepEqual(weights["attention/output/kernel"], matrix(4, 4, 3).map(Math.fround));
    assert.deepEqual(weights["attention/output/bias"], matrix(1, 4, 4).map(Math.fround));
    // A square Conv1D is read as it is, where nn.Linear's would be transposed.
    assert.deepEqual(weights["hidden/kernel"], matrix(4, 4, 5).map(Math.fround));
    assert.deepEqual(weights["projection/kernel"], matrix(4, 4, 7).map(Math.fround));
    // By name, the others as nn.Linear's.
    await model.importWeights(file, { "layout": "pytorch", names, "conv1d": ["hidden"] });
    const some = await weightsOf(model);
    assert.deepEqual(some["hidden/kernel"], matrix(4, 4, 5).map(Math.fround));
    assert.deepEqual(some["projection/kernel"], transposed(matrix(4, 4, 7), 4, 4).map(Math.fround));
    // What is refused, by what it should be.
    await assert.rejects(model.importWeights(file, { "names": names, "conv1d": true }), /"conv1d" names the Dense layers that read GPT-2's Conv1D modules, which PyTorch's layout converts: give it with \{ layout: "pytorch" \}/);
    await assert.rejects(model.importWeights(file, { "layout": "pytorch", names, "conv1d": "hidden" }), /"conv1d" must be true, false or a list of the names of Dense layers/);
    await assert.rejects(model.importWeights(file, { "layout": "pytorch", names, "conv1d": ["attention", "hidden"] }), /"conv1d" names "attention", which this model has no Dense layer of/);
    model.dispose();
});
