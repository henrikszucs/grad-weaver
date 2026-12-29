// Run it:  node examples/getting-started/15-gradients.mjs
//
// Gradients outside a model. In a Computation (gw.ops.Computation, see 14-ops-on-tensors.mjs),
// ops.gradients(target, sources) gives the gradients of a scalar with respect to any of its
// values, computed in the same step. A network written as a function of its weights then trains
// without a model: each run of one Computation takes the weights, computes the loss and its
// gradients, and gives the weights after a step of Adam, all on the GPU when there is one.
// Gradients with respect to an input work the same way: here the trained network's derivative,
// and the derivative of that.

import gw from "gradweaver";

const { Computation } = gw.ops;
const { Tensor } = gw.data;

// A resource of the fastest backend here: a GPU where there is one, else the CPU.
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;

// The network, x -> 32 -> 32 -> y with tanh between, as a function of its six weights.
const SHAPES = [[1, 32], [32], [32, 32], [32], [32, 1], [1]];
function network(ops, x, weights) {
    const [w1, b1, w2, b2, w3, b3] = weights;
    const first = ops.tanh(ops.add(ops.matmul(x, w1), b1));
    const second = ops.tanh(ops.add(ops.matmul(first, w2), b2));
    return ops.add(ops.matmul(second, w3), b3);
}
const zeros = (ops, shape) => ops.broadcastTo(ops.constant(0, [], "float32"), shape);

// The starting weights, drawn on the resource by the op randomNormal (the same numbers on every
// backend for a seed, here 7) and scaled by 1 / sqrt(inputs); the biases start at 0, and so do
// Adam's two moments of every weight. The one input is the draw's step, a uint32 scalar.
const start = new Computation({
    "call": (ops, step) => [
        ...SHAPES.map((shape, k) => (shape.length === 2 ? ops.mul(ops.randomNormal(step, shape, 7, `weight${k}`), 1 / Math.sqrt(shape[0])) : zeros(ops, shape))),
        ...[...SHAPES, ...SHAPES].map((shape) => zeros(ops, shape))
    ],
    resource
});

// One step of training. The loss of the batch, its gradients with respect to the six weights by
// ops.gradients, and Adam's update of each weight, its moments (the running mean and mean square
// of its gradients) taken and given beside it. The learning rate and Adam's corrections c1 and c2
// are numbers, fed at each run: numbers that change compile nothing.
const train = new Computation({
    "call": (ops, x, y, rate, c1, c2, ...state) => {
        const [weights, means, squares] = [state.slice(0, 6), state.slice(6, 12), state.slice(12)];
        const loss = ops.reduceMean(ops.square(ops.sub(network(ops, x, weights), y)));
        const gradients = ops.gradients(loss, weights);
        const updated = weights.map((weight, k) => {
            const mean = ops.add(ops.mul(means[k], 0.9), ops.mul(gradients[k], 0.1));
            const square = ops.add(ops.mul(squares[k], 0.999), ops.mul(ops.square(gradients[k]), 0.001));
            const change = ops.div(ops.div(mean, c1), ops.add(ops.sqrt(ops.div(square, c2)), 1e-8));
            return { "weight": ops.sub(weight, ops.mul(change, rate)), mean, square };
        });
        return [loss, ...updated.map((each) => each.weight), ...updated.map((each) => each.mean), ...updated.map((each) => each.square)];
    },
    resource
});

// What the network learns: sin(x) at 64 points from -π to π, put on the resource once.
async function onResource(values, shape) {
    using host = new Tensor(values, shape);
    // Awaited here, so that `host` is freed once it is copied.
    return await host.to(resource);
}
const POINTS = 64;
const xs = Float32Array.from({ "length": POINTS }, (_, k) => -Math.PI + 2 * Math.PI * k / (POINTS - 1));
const x = await onResource(xs, [POINTS, 1]);
const y = await onResource(xs.map(Math.sin), [POINTS, 1]);

// Each run gives the next weights and moments; those of the run before are freed. Only the loss
// is read back, every 500 steps.
const STEPS = 2000;
const draw = new Tensor([0], [], { "dtype": "uint32" });
let state = await start.run([draw]);
draw.dispose();
const started = performance.now();
for (let step = 1; step <= STEPS; step++) {
    const [loss, ...next] = await train.run([x, y, 0.01, 1 - 0.9 ** step, 1 - 0.999 ** step, ...state]);
    state.forEach((tensor) => tensor.dispose());
    state = next;
    if (step % 500 === 0) {
        console.log(`Step ${step}: mean squared error ${(await loss.data())[0].toExponential(2)}`);
    }
    loss.dispose();
}
console.log(`${STEPS} steps of training on "${backend}" in ${(performance.now() - started).toFixed(0)} ms (the first compiles it)\n`);

// The trained network's derivatives with respect to its input. Each output depends on its own x
// alone, so the gradient of the outputs' sum with respect to x is each output's derivative; the
// gradient of the derivatives' sum is the second derivative. They should be close to cos(x) and
// -sin(x), which the network never saw.
const derivatives = new Computation({
    "call": (ops, x, ...weights) => {
        const values = network(ops, x, weights);
        const [slopes] = ops.gradients(ops.reduceSum(values), [x]);
        const [curvatures] = ops.gradients(ops.reduceSum(slopes), [x]);
        return [values, slopes, curvatures];
    },
    resource
});
const AT = [-3, -2, -1, 0, 1, 2, 3];
const points = new Tensor(AT, [AT.length, 1]);
const results = await derivatives.run([points, ...state.slice(0, 6)]);
const [values, slopes, curvatures] = await Promise.all(results.map((tensor) => tensor.data()));
// Three decimals, a value that rounds to 0 written without its sign.
const cell = (value) => (Number(value.toFixed(3)) || 0).toFixed(3).padStart(8);
console.log("       x  network   sin(x)    slope   cos(x)   second  -sin(x)");
AT.forEach((at, k) => {
    console.log([at, values[k], Math.sin(at), slopes[k], Math.cos(at), curvatures[k], -Math.sin(at)].map(cell).join(" "));
});

// Freed now, not when they are collected; then the resource, which a GPU backend in Node needs
// for the process to end.
[...results, ...state, points, x, y].forEach((tensor) => tensor.dispose());
[start, train, derivatives].forEach((computation) => computation.dispose());
await gw.backend.removeResource(resource);
