// Layers of the ports' own, for what PyTorch's models hold and no layer of the library does,
// written with the public API's Layer as a user porting them would, each saying where PyTorch's
// side keeps its variables (static pytorchLayout: "<layer>.<key>", python/graphs.py's parameters),
// so that importWeights() of PyTorch's layout takes them with the library's layers. Each class is
// made for the gw it is given, once. A variable is float32, so each casts it to its input's dtype,
// as the library's layers do: a model of float64 inputs calculates in float64 (ops refuse to mix
// dtypes).

const made = new WeakMap();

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
         * A graph convolution's propagation (Kipf & Welling, 2017) of a graph of `nodes`: each
         * node's features [batch, nodes, features] become the sum of its edges' sources', each
         * times its edge's weight, plus a trained "bias". `edges`: { sources, targets, weights }
         * (the self-loops among them, the weights 1 / sqrt(degree of source · of target)).
         */
        "GraphConvolution": class GraphConvolution extends L.Layer {
            static typeName = "graphConvolution";
            static pytorchLayout = { "bias": "bias" };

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
         * ([heads, size] each); the scores of each node's incoming edges are made a softmax (less
         * their largest, indexMax's, as PyTorch's side calculates it, then their exponentials over
         * their sum); each node becomes the sum of its sources' features times their weights, its
         * heads side by side, plus a trained "bias". `edges`: { sources, targets } (the
         * self-loops among them, so that every node has a largest).
         */
        "GraphAttention": class GraphAttention extends L.Layer {
            static typeName = "graphAttention";
            static pytorchLayout = { "att_src": "att_src", "att_dst": "att_dst", "bias": "bias" };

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
                const activated = ops.select(ops.greater(scores, 0), scores, ops.mul(scores, 0.2));
                const largest = ops.indexSelect(ops.indexMax(activated, targets, 1, nodes), targets, 1);
                const exponentials = ops.exp(ops.sub(activated, largest));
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

/** The GraphConvolution class of `gw`. */
export const graphConvolutionOf = (gw) => classesOf(gw).GraphConvolution;

/** The GraphAttention class of `gw`. */
export const graphAttentionOf = (gw) => classesOf(gw).GraphAttention;
