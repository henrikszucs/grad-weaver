// What both sides of distributed.mjs share: the benchmarks' models on made-up samples (no dataset
// needed), timed on given resources; the messages between the two instances, each with a first
// byte that says what it is (GradWeaver's own, a request of the benchmark, an echo that measures
// the connection), over a worker's port (with the time each was sent, for the test link) or a TCP
// socket; and the side that offers its resource, which also times a model on it alone when asked,
// so that the other side knows its compute time.

import { BENCHMARKS } from "../shared/workloads.mjs";
import { modelOf } from "../shared/gradweaver.mjs";

/** The benchmarks this measures: networks of Dense layers and convolutional ones. */
export const NAMES = ["mnist", "mnist-cnn", "cifar10", "cifar10-cnn"];

const IMAGES = { "mnist": [28, 28, 1], "cifar10": [32, 32, 3] };

// What a message is.
export const GRADWEAVER = 0;
export const REQUEST = 1;
export const ECHO = 2;

/** The samples of a benchmark, made up: { shape, outputs, kind, train(count) }, a batch of them repeated. */
export function madeUpSamples(name) {
    const benchmark = BENCHMARKS[name];
    const image = IMAGES[benchmark.dataset];
    const shape = benchmark.filters ? image : [image.reduce((a, b) => a * b, 1)];
    const size = shape.reduce((a, b) => a * b, 1);
    const pool = Array.from({ "length": benchmark.batch }, (_, index) => {
        const x = Float32Array.from({ "length": size }, (_, at) => Math.sin(index * 0.37 + at * 0.11));
        const y = new Float32Array(10);
        y[index % 10] = 1;
        return { x, y };
    });
    return { shape, "outputs": 10, "kind": "classes", "train": (count) => Array.from({ "length": count }, (_, index) => pool[index % pool.length]) };
}

/**
 * Trains a benchmark on `resources` (with `distribution`, if given) at `batch`: `warmup` steps,
 * then `steps` timed, `runs` times over (the fastest counts). Calls `before()` before each timed
 * run. With `cacheMemory`, the datasets keep their samples so (the other instance's too), and the
 * three epochs before the timed ones are over the same samples, which the timed ones find kept.
 * { msPerStep, distribution }.
 */
export async function timeSteps(gw, name, resources, { batch = BENCHMARKS[name].batch, steps, warmup, runs = 1, distribution = undefined, before = () => {}, cacheMemory = 0 }) {
    const benchmark = { ...BENCHMARKS[name], batch };
    const samples = madeUpSamples(name);
    const model = await modelOf(gw, benchmark, samples, resources, undefined, undefined, distribution ? { distribution } : {});
    try {
        const sets = [warmup, steps].map((count) => {
            const set = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, samples.shape), "y": new gw.data.Tensor(y, [10]) }), { batch, cacheMemory });
            set.add(...samples.train(count * batch));
            return set;
        });
        // With a cache, three epochs before: another instance keeps the samples it was sent, which
        // after a few epochs are about all of them.
        await model.fit(sets[cacheMemory === 0 ? 0 : 1], { "epochs": cacheMemory === 0 ? 1 : 3 });
        let msPerStep = Infinity;
        for (let run = 0; run < runs; run++) {
            before();
            const start = performance.now();
            await model.fit(sets[1], { "epochs": 1 });
            msPerStep = Math.min(msPerStep, (performance.now() - start) / steps);
        }
        return { msPerStep, "distribution": model.distribution() };
    } finally {
        await model.dispose();
    }
}

/** The options of a resource of `backend` with `threads`, which only the CPU backends take. */
export const threadsOf = ({ backend, threads }) => (backend === "js" || backend === "wasm" ? { "options": { threads } } : {});

/** A message of a kind: its first byte the kind, then the payload. */
export function framed(kind, payload) {
    const bytes = new Uint8Array(payload.length + 1);
    bytes[0] = kind;
    bytes.set(payload, 1);
    return bytes;
}

const text = (value) => new TextEncoder().encode(JSON.stringify(value));
export const requestOf = (value) => framed(REQUEST, text(value));
export const readRequest = (payload) => JSON.parse(new TextDecoder().decode(payload));

/**
 * Messages over a TCP socket of node:net, each a 4-byte length and its bytes: { send(bytes),
 * onMessage }, onMessage(bytes) set by the user; send() resolves once Node has written the bytes.
 */
export function socketTransport(socket) {
    // Resolves once the bytes are the system's to send: GradWeaver waits for it before a step on a
    // CPU of this side holds the thread, which would hold back what Node has not written yet.
    // The length and the bytes in one write: a small write before a large one can stall a TCP
    // connection until the other side's delayed acknowledgement.
    const transport = { "send": (bytes) => {
        const message = new Uint8Array(4 + bytes.length);
        new DataView(message.buffer).setUint32(0, bytes.length, true);
        message.set(bytes, 4);
        return new Promise((resolve, reject) => socket.write(message, (error) => (error ? reject(error) : resolve())));
    }, "onMessage": null };
    // The chunks of what has arrived and not been read, and how many bytes they hold.
    const chunks = [];
    let held = 0;
    // The first `count` bytes held, taken out of the chunks.
    const take = (count) => {
        const bytes = new Uint8Array(count);
        let at = 0;
        while (at < count) {
            const chunk = chunks[0];
            const part = Math.min(chunk.length, count - at);
            bytes.set(chunk.subarray(0, part), at);
            at += part;
            chunks[0] = chunk.subarray(part);
            if (chunks[0].length === 0) {
                chunks.shift();
            }
        }
        held -= count;
        return bytes;
    };
    let length = null;
    socket.on("data", (chunk) => {
        chunks.push(chunk);
        held += chunk.length;
        for (;;) {
            if (length === null && held >= 4) {
                length = new DataView(take(4).buffer).getUint32(0, true);
            }
            if (length === null || held < length) {
                break;
            }
            const message = take(length);
            length = null;
            transport.onMessage(message);
        }
    });
    return transport;
}

/**
 * The side that offers: adds a resource of `backend`, offers it to the other side over
 * `transport` ({ send(bytes), onMessage }), echoes what is to be echoed, and answers requests:
 * { id, type: "time", name, batch, steps } with { id, msPerStep }, that benchmark timed here alone;
 * { id, type: "network", bandwidth, latency } by setting `network` (the test link's, of what
 * arrives here; bandwidth null for none) and answering { id }.
 */
export async function offer(gw, transport, { backend, threads, network = {} }) {
    const resource = await gw.backend.addResource({ "id": "offered", backend, ...threadsOf({ backend, threads }) });
    const channel = new gw.backend.Channel({ "send": (bytes) => transport.send(framed(GRADWEAVER, bytes)) });
    transport.onMessage = async (bytes) => {
        const payload = bytes.subarray(1);
        if (bytes[0] === GRADWEAVER) {
            channel.receive(payload);
        } else if (bytes[0] === ECHO) {
            transport.send(bytes);
        } else {
            const { id, type, ...request } = readRequest(payload);
            if (type === "network") {
                Object.assign(network, { "bandwidth": request.bandwidth ?? Infinity, "latency": request.latency });
                transport.send(requestOf({ id }));
                return;
            }
            const { msPerStep } = await timeSteps(gw, request.name, [resource], { "batch": request.batch, "steps": request.steps, "warmup": 5, "runs": 2 });
            transport.send(requestOf({ id, msPerStep }));
        }
    };
    gw.backend.offerResources(channel, { "resources": [resource] });
    return { resource, channel };
}
