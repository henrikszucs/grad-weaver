// Training on two GradWeaver instances, and the cost formula of the distribution plan
// (docs/plans/2026-12-10-distributed-training.md, "Replicas: the load balancer") beside what is
// measured. Either over a test link of a set bandwidth and latency to a worker thread of this
// process (tests/helpers/links.js), on each network of NETWORKS, or between two computers over TCP:
//
//   node tests/bench/distributed/distributed.mjs                         a worker thread, every network
//   node tests/bench/distributed/distributed.mjs mnist --networks lan    only these benchmarks and networks
//   node tests/bench/distributed/distributed.mjs --serve 8471            on the machine that offers its resource
//   node tests/bench/distributed/distributed.mjs --connect host:8471     on the machine that trains
//   --backend wasm (default; both sides), --threads 1, --steps 20 (timed), --json results.json,
//   --host 400 (MB/s of the exchange the training machine handles; else measured over no delay)
//
// For each benchmark: the compute time of a step on each side alone, at the batch and half of it;
// then per network the connection measured (echoes of 1 byte and 1 MiB, by their mean), and three runs: the other
// instance's resource alone, both with equal shares, both with distribution "replicas", and both in
// rounds (syncEvery "auto": each trains whole batches alone, the weights averaged now and then; the
// samples kept on the other instance, cacheMemory.remote). Each
// beside its time by the formula: a resource's share n costs its compute time c(n) (a line through
// the two measured), plus a latency there and back per answer, plus the bytes both ways / bandwidth;
// the step takes as long as its slowest resource, plus the host's work on the bytes exchanged (at a
// rate measured once, over no delay, or given). A resource alone takes its next step before the
// last one's answer is in: the slowest of computing and sending each way. It runs the built library
// (dist/).

import { writeFile } from "node:fs/promises";
import net from "node:net";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import gw from "gradweaver";
import { clock, direction, NETWORKS } from "../../helpers/links.js";
import { ECHO, framed, GRADWEAVER, NAMES, offer, readRequest, requestOf, socketTransport, threadsOf, timeSteps } from "./distributed-work.mjs";
import { BENCHMARKS } from "../shared/workloads.mjs";

function parseOptions(args) {
    const options = { "names": [], "networks": Object.keys(NETWORKS), "backend": "wasm", "threads": 1, "steps": 20, "serve": null, "connect": null, "host": null, "json": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--networks") {
            options.networks = args[++index].split(",");
        } else if (["--backend", "--connect", "--json"].includes(arg)) {
            options[arg.slice(2)] = args[++index];
        } else if (["--threads", "--steps", "--serve", "--host"].includes(arg)) {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else {
            options.names.push(arg);
        }
    }
    options.names = options.names.length > 0 ? options.names : ["mnist", "mnist-cnn"];
    for (const name of options.names.filter((each) => !NAMES.includes(each))) {
        throw new Error(`Unknown benchmark ${name}: one of ${NAMES.join(", ")}.`);
    }
    for (const name of options.networks.filter((each) => NETWORKS[each] === undefined)) {
        throw new Error(`Unknown network ${name}: one of ${Object.keys(NETWORKS).join(", ")}.`);
    }
    return options;
}

// The side that trains: its connection to the other instance, { channel, request(), echo(),
// network, counted }; `network` is the test link's (changed between runs), `counted` the bytes
// and messages each way since reset.
function connect(transport, network) {
    const counted = { "out": { "bytes": 0, "messages": 0 }, "in": { "bytes": 0, "messages": 0 } };
    const waiting = new Map();
    let next = 0;
    let echoed = null;
    const send = (bytes) => {
        counted.out.bytes += bytes.length;
        counted.out.messages++;
        return transport.send(bytes);
    };
    transport.onMessage = direction((bytes) => {
        if (bytes[0] === GRADWEAVER) {
            channel.receive(bytes.subarray(1));
        } else if (bytes[0] === ECHO) {
            echoed?.();
        } else {
            const { id, ...answer } = readRequest(bytes.subarray(1));
            waiting.get(id)(answer);
        }
    }, network, counted.in);
    const channel = new gw.backend.Channel({ "send": (bytes) => send(framed(GRADWEAVER, bytes)) });
    const request = (body) => new Promise((resolve) => {
        const id = next++;
        waiting.set(id, resolve);
        send(requestOf({ id, ...body }));
    });
    // The times of 10 echoes of `size` bytes, in seconds: { best, mean }.
    const echo = async (size) => {
        const times = [];
        for (let run = 0; run < 10; run++) {
            const start = performance.now();
            await new Promise((resolve) => {
                echoed = resolve;
                send(framed(ECHO, new Uint8Array(size)));
            });
            times.push((performance.now() - start) / 1000);
        }
        return { "best": Math.min(...times), "mean": times.reduce((sum, time) => sum + time, 0) / times.length };
    };
    const reset = () => Object.values(counted).forEach((each) => Object.assign(each, { "bytes": 0, "messages": 0 }));
    return { channel, request, echo, counted, reset };
}

// Messages over a worker's port, each with the clock() when it was sent: { send(bytes), onMessage(bytes, sent) }.
function portTransport(port) {
    const transport = { "send": (bytes) => port.postMessage({ bytes, "sent": clock() }), "onMessage": null };
    port.on("message", ({ bytes, sent }) => transport.onMessage(bytes, sent));
    return transport;
}

// The connection's latency one way and bandwidth each way, from echoes: by their mean, which counts
// the stalls a connection has now and then (TCP on Windows over localhost: 20 to 35 ms on some
// messages of a few hundred KB), and the best bandwidth beside it.
async function linkOf(connection) {
    const small = await connection.echo(1);
    const large = await connection.echo(2 ** 20);
    const bandwidth = (one, other) => 2 * 2 ** 20 / Math.max(other - one, 1e-9);
    return { "latency": small.mean / 2, "bandwidth": bandwidth(small.mean, large.mean), "bestBandwidth": bandwidth(small.best, large.best) };
}

// The link the library measured from its own requests (ResourceInfo.link), in words. On the test
// link, whose network changes under one connection, it follows within its last requests.
function linkSeen(remote) {
    const link = gw.backend.listResources().find((info) => info.id === remote)?.link;
    return link ? `the library's link ${(link.latency * 1000).toFixed(2)} ms, ${(link.bytesPerSecond / 1e6).toFixed(1)} MB/s` : "no link measured by the library";
}

// A line through two measured compute times: c(n) in seconds.
const lineOf = (half, whole, batch) => (n) => (n === 0 ? 0 : half + (whole - half) * (n - batch / 2) / (batch / 2));

async function measureBenchmark(name, local, remote, connection, options, network) {
    const { batch } = BENCHMARKS[name];
    const steps = options.steps;
    // One after the other, so that neither side computes while the other is timed.
    const times = [];
    for (const size of [batch / 2, batch]) {
        times.push((await timeSteps(gw, name, [local], { "batch": size, steps, "warmup": 5, "runs": 2 })).msPerStep / 1000);
    }
    for (const size of [batch / 2, batch]) {
        times.push((await connection.request({ "type": "time", name, "batch": size, steps })).msPerStep / 1000);
    }
    const cL = lineOf(times[0], times[1], batch);
    const cR = lineOf(times[2], times[3], batch);
    // Bytes per second of the exchange that the host handles (encoding, decoding, adding up
    // gradients): --host, or what the first run on both resources over no delay shows.
    let hostRate = options.host === null ? null : options.host * 1e6;
    const rows = [];
    for (const networkName of options.connect ? ["measured"] : options.networks) {
        if (!options.connect) {
            Object.assign(network, NETWORKS[networkName]);
            const { bandwidth, latency } = network;
            await connection.request({ "type": "network", "bandwidth": bandwidth === Infinity ? null : bandwidth, latency });
        }
        const link = await linkOf(connection);
        const runs = [
            ["remote alone", [remote], undefined, 5],
            ["both, equal", [local, remote], undefined, 5],
            ["both, replicas", [local, remote], "replicas", 30],
            // The epoch before is the timed one's ("auto" makes a round at most a tenth of the last),
            // whose samples then stay on the other instance.
            ["both, rounds", [local, remote], { "mode": "replicas", "syncEvery": "auto" }, steps, { "remote": "2GB" }]
        ];
        for (const [mode, resources, distribution, warmup, cacheMemory = 0] of runs) {
            const { msPerStep, "distribution": report } = await timeSteps(gw, name, resources, { steps, warmup, distribution, cacheMemory, "before": connection.reset });
            const per = (value) => value / steps;
            const traffic = { "out": per(connection.counted.out.bytes), "in": per(connection.counted.in.bytes), "answers": per(connection.counted.in.messages), "sent": per(connection.counted.out.messages) };
            const shares = report.resources.map((each) => each.share ?? 1);
            const sizes = resources.length === 1 ? [0, batch] : shares.map((share) => Math.round(share * batch));
            // The formula, with what was measured of the connection.
            const alone = Math.max(cR(batch), traffic.out / link.bandwidth, traffic.in / link.bandwidth);
            const remoteTime = sizes[1] === 0 ? 0 : cR(sizes[1]) + traffic.answers * 2 * link.latency + (traffic.out + traffic.in) / link.bandwidth;
            const exchanged = sizes[1] === 0 ? 0 : traffic.out + traffic.in;
            const calibrates = hostRate === null && resources.length > 1 && networkName === "loopback" && exchanged > 0;
            if (calibrates) {
                hostRate = exchanged / Math.max(msPerStep / 1000 - Math.max(cL(sizes[0]), remoteTime), 1e-6);
            }
            const host = resources.length === 1 || hostRate === null ? 0 : exchanged / hostRate;
            // In rounds each trains whole batches alone, at the rate of both together; what travels shares the link.
            const rounds = 1 / (1 / cL(batch) + 1 / cR(batch)) + (traffic.out + traffic.in) / link.bandwidth;
            const predicted = (resources.length === 1 ? alone : typeof distribution === "object" ? rounds : Math.max(cL(sizes[0]), remoteTime) + host) * 1000;
            rows.push({ name, "network": networkName, mode, msPerStep, predicted, calibrates, "link": link, traffic, sizes, "costs": report.resources.map((each) => each.cost ?? null) });
            const off = calibrates ? "calib." : `${((predicted / msPerStep - 1) * 100).toFixed(0)}%`;
            console.log(`${name.padEnd(12)} ${networkName.padEnd(9)} ${mode.padEnd(15)} ${msPerStep.toFixed(1).padStart(8)} ms  formula ${predicted.toFixed(1).padStart(8)} ms (${off.padStart(6)})  ` +
                `out ${(traffic.out / 1024).toFixed(0).padStart(6)} KB, in ${(traffic.in / 1024).toFixed(0).padStart(6)} KB, ${traffic.sent.toFixed(1)} messages, ${traffic.answers.toFixed(1)} answers  ${typeof distribution === "object" ? `batches ${report.resources.map((each) => each.jobs).join("/")}, rounds of ${report.resources[0].syncEvery}` : `shares ${sizes.join("/")}`}`);
        }
        console.log(`${"".padEnd(12)} ${networkName.padEnd(9)} link: ${(link.latency * 1000).toFixed(2)} ms one way, ${(link.bandwidth / 1e6).toFixed(1)} MB/s (at best ${(link.bestBandwidth / 1e6).toFixed(1)}); compute alone: here ${(cL(batch) * 1000).toFixed(1)}, there ${(cR(batch) * 1000).toFixed(1)} ms per batch; host ${hostRate === null ? "not known (--host)" : `${(hostRate / 1e6).toFixed(0)} MB/s`}; ${linkSeen(remote)}`);
    }
    return rows;
}

async function train(options) {
    const network = { "bandwidth": Infinity, "latency": 0 };
    let transport;
    let finish;
    if (options.connect) {
        const [host, port] = options.connect.split(":");
        const socket = net.connect({ host, "port": Number(port) });
        await new Promise((resolve, reject) => socket.once("connect", resolve).once("error", reject));
        socket.setNoDelay(true);
        transport = socketTransport(socket);
        finish = () => socket.end();
    } else {
        const worker = new Worker(new URL(import.meta.url), { "workerData": { "backend": options.backend, "threads": options.threads } });
        transport = portTransport(worker);
        finish = () => worker.terminate();
    }
    const connection = connect(transport, network);
    const local = await gw.backend.addResource({ "backend": options.backend, ...threadsOf(options) });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": connection.channel, "resource": "offered" } });
    const rows = [];
    for (const name of options.names) {
        rows.push(...await measureBenchmark(name, local, remote, connection, options, network));
    }
    if (options.json) {
        await writeFile(options.json, JSON.stringify({ "date": new Date().toISOString(), "backend": options.backend, "threads": options.threads, rows }, null, 4));
    }
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(local);
    await finish();
}

if (!isMainThread) {
    // What arrives here goes through the test link, which the other side sets.
    const network = { "bandwidth": Infinity, "latency": 0 };
    const transport = portTransport(parentPort);
    const inner = { "send": transport.send, "onMessage": null };
    transport.onMessage = direction((bytes) => inner.onMessage(bytes), network);
    await offer(gw, inner, { ...workerData, network });
} else {
    const options = parseOptions(process.argv.slice(2));
    if (options.serve !== null) {
        net.createServer((socket) => {
            socket.setNoDelay(true);
            // A trainer that ends without closing resets the connection: that ends its session, not this server.
            socket.on("error", (error) => console.log(`trainer's connection failed: ${error.message}`));
            console.log(`trainer connected from ${socket.remoteAddress}`);
            offer(gw, socketTransport(socket), options).then(({ channel, resource }) => {
                socket.on("close", () => {
                    channel.close("the trainer left");
                    gw.backend.removeResource(resource);
                });
            });
        }).listen(options.serve, () => console.log(`offering a "${options.backend}" resource on port ${options.serve}`));
    } else {
        await train(options);
    }
}
