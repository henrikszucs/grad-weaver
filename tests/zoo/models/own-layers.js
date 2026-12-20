// Layers of the ports' own, for what PyTorch's models hold and no layer of the library does,
// written with the public API's Layer as a user porting them would; and their weights' loading:
// importWeights() converts the library's layers alone (a layer of another type is missing), so a
// port sets these by hand, from the keys OWN names. Each class is made for the gw it is given,
// once. A variable is float32, so each casts it to its input's dtype, as the library's layers do:
// a model of float64 inputs calculates in float64 (ops refuse to mix dtypes).

const made = new WeakMap();

/**
 * Each own layer's type: its variables, each at "<layer>.<key>" of PyTorch's side (python/: a
 * parameter of no module of its own, named so there, in the shape of ours).
 */
export const OWN = {
    "layerScale": { "gamma": "weight" },
    "classToken": { "token": "weight" },
    "graphConvolution": { "bias": "bias" },
    "graphAttention": { "att_src": "att_src", "att_dst": "att_dst", "bias": "bias" }
};

// A graph's edges as constants of `dtype`: { sources, targets } (int32), and `weights` [edges, 1].
function edgesOf(ops, { sources, targets, weights }, dtype) {
    return {
        "sources": ops.constant(sources, [sources.length], "int32"),
        "targets": ops.constant(targets, [targets.length], "int32"),
        "weights": weights && ops.constant(weights, [weights.length, 1], dtype)
    };
}

// The classes of `gw`, made once.
function classesOf(gw) {
    if (made.has(gw)) {
        return made.get(gw);
    }
    const L = gw.layers;
    const classes = {
        /**
         * torchvision's layer scale (ConvNeXt's blocks): the input times a trained factor per
         * channel, "gamma", 1e-6 to start with.
         */
        "LayerScale": class LayerScale extends L.Layer {
            static typeName = "layerScale";

            build([shape]) {
                this.gamma = this.addVariable("gamma", [shape.at(-1)], { "initializer": new gw.initializers.Constant({ "value": 1e-6 }) });
            }

            call([x], ops) {
                return ops.mul(x, ops.cast(ops.read(this.gamma), x.dtype));
            }
        },
        /**
         * A vision transformer's class token: a trained vector, "token", put before the
         * patches of each sample: [batch, steps, features] gives [batch, 1 + steps, features].
         */
        "ClassToken": class ClassToken extends L.Layer {
            static typeName = "classToken";

            build([shape]) {
                this.token = this.addVariable("token", [shape.at(-1)], { "initializer": new gw.initializers.Zeros() });
            }

            call([x], ops) {
                const features = x.shape.at(-1);
                const token = ops.broadcastTo(ops.reshape(ops.cast(ops.read(this.token), x.dtype), [1, 1, features]), [x.shape[0], 1, features]);
                return ops.concat([token, x], 1);
            }
        },
        /**
         * A graph convolution's propagation (Kipf & Welling, 2017) of a graph of `nodes`: each
         * node's features [batch, nodes, features] become the sum of its edges' sources', each
         * times its edge's weight, plus a trained "bias". `edges`: { sources, targets, weights }
         * (the self-loops among them, the weights 1 / sqrt(degree of source · of target)).
         */
        "GraphConvolution": class GraphConvolution extends L.Layer {
            static typeName = "graphConvolution";

            constructor({ edges, ...options }) {
                super(options);
                this.edges = edges;
            }

            build([shape]) {
                this.bias = this.addVariable("bias", [shape.at(-1)], { "initializer": new gw.initializers.Zeros() });
            }

            call([h], ops) {
                const { sources, targets, weights } = edgesOf(ops, this.edges, h.dtype);
                const messages = ops.mul(ops.indexSelect(h, sources, 1), weights);
                return ops.add(ops.indexAdd(messages, targets, 1, h.shape[1]), ops.cast(ops.read(this.bias), h.dtype));
            }
        },
        /**
         * A graph attention layer's propagation (Veličković et al., 2018) of `heads` heads: of
         * features [batch, nodes, heads · size] (the projection's), each edge scores LeakyReLU
         * (slope 0.2) of its source's features times "att_src" plus its target's times "att_dst"
         * ([heads, size] each); the scores of each node's incoming edges are made a softmax (its
         * exponentials over their sum: no op takes the largest of each node's to subtract); each
         * node becomes the sum of its sources' features times their weights, its heads side by
         * side, plus a trained "bias". `edges`: { sources, targets } (the self-loops among them).
         */
        "GraphAttention": class GraphAttention extends L.Layer {
            static typeName = "graphAttention";

            constructor({ edges, heads, ...options }) {
                super(options);
                this.edges = edges;
                this.heads = heads;
            }

            build([shape]) {
                const size = shape.at(-1) / this.heads;
                const initializer = new gw.initializers.GlorotUniform();
                this.attSrc = this.addVariable("att_src", [this.heads, size], { initializer });
                this.attDst = this.addVariable("att_dst", [this.heads, size], { initializer });
                this.bias = this.addVariable("bias", [shape.at(-1)], { "initializer": new gw.initializers.Zeros() });
            }

            call([h], ops) {
                const [, nodes, width] = h.shape;
                const size = width / this.heads;
                const { sources, targets } = edgesOf(ops, this.edges, h.dtype);
                const split = ops.reshape(h, [-1, nodes, this.heads, size]);
                const scoreOf = (attention) => ops.reduceSum(ops.mul(split, ops.cast(ops.read(attention), h.dtype)), [3]);
                const scores = ops.add(ops.indexSelect(scoreOf(this.attSrc), sources, 1), ops.indexSelect(scoreOf(this.attDst), targets, 1));
                const exponentials = ops.exp(ops.select(ops.greater(scores, 0), scores, ops.mul(scores, 0.2)));
                const sums = ops.indexAdd(exponentials, targets, 1, nodes);
                const weights = ops.div(exponentials, ops.indexSelect(sums, targets, 1));
                const messages = ops.mul(ops.indexSelect(split, sources, 1), ops.reshape(weights, [-1, sources.shape[0], this.heads, 1]));
                const joined = ops.reshape(ops.indexAdd(messages, targets, 1, nodes), [-1, nodes, width]);
                return ops.add(joined, ops.cast(ops.read(this.bias), h.dtype));
            }
        }
    };
    made.set(gw, classes);
    return classes;
}

/** The LayerScale class of `gw`. */
export const layerScaleOf = (gw) => classesOf(gw).LayerScale;

/** The ClassToken class of `gw`. */
export const classTokenOf = (gw) => classesOf(gw).ClassToken;

/** The GraphConvolution class of `gw`. */
export const graphConvolutionOf = (gw) => classesOf(gw).GraphConvolution;

/** The GraphAttention class of `gw`. */
export const graphAttentionOf = (gw) => classesOf(gw).GraphAttention;

/**
 * Copies a safetensors file of PyTorch's layout (`file`, its bytes) into `model`: the library's
 * layers by importWeights(), and those of the ports' own from the keys OWN names, as they are.
 */
export async function importWithOwn(gw, model, file) {
    await model.importWeights(file, { "layout": "pytorch", "strict": false });
    const own = model.summary().layers.filter(({ type }) => Object.hasOwn(OWN, type))
        .flatMap(({ name, type }) => Object.entries(OWN[type]).map(([variable, key]) => [`${name}/${variable}`, `${name}.${key}`]));
    const { tensors } = await gw.data.readSafetensors(file, { "names": own.map(([, key]) => key) });
    await model.setWeights(Object.fromEntries(own.map(([weight, key]) => [weight, tensors[key]])));
    Object.values(tensors).forEach((tensor) => tensor.dispose());
}
