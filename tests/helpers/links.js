// A network of a set bandwidth and latency between two GradWeaver instances, for the tests and
// benchmarks of distribution (tests/bench/distributed/distributed.mjs): each direction carries one message at a
// time, which takes its bytes / bandwidth to send, and arrives `latency` seconds after its last byte
// left, as on a full-duplex connection. The receiving side holds a message back, from the time it
// was sent: a sender whose thread then computes (a CPU step) has sent it all the same, as a socket
// has. The waiting does not hold the thread. Free of Node, so that a page can use it too.

/** Networks to measure on: bandwidth in bytes per second, latency one way in seconds. */
export const NETWORKS = {
    // No delay: what the transport itself costs.
    "loopback": { "bandwidth": Infinity, "latency": 0 },
    "10gbit": { "bandwidth": 1.25e9, "latency": 0.00005 },
    "lan": { "bandwidth": 117e6, "latency": 0.00025 },
    "wifi": { "bandwidth": 12.5e6, "latency": 0.002 },
    "internet": { "bandwidth": 2.5e6, "latency": 0.015 }
};

// How far ahead of an arrival a timer may be trusted to fire, in seconds.
const COARSE = 0.02;
// Runs `then` after the events that wait (a timer where there is no setImmediate).
const yieldThen = globalThis.setImmediate ?? ((then) => setTimeout(then, 0));

// The real clock, also where a test gives the library its machines' clock in its place
// (machineClock() of helpers/machines.js): a link takes real time.
const realNow = performance.now.bind(performance);

/** The time now in seconds, the same in every thread of a process (a worker's `performance.now()` starts at its own origin). */
export const clock = () => (performance.timeOrigin + realNow()) / 1000;

/**
 * One direction of a link, on the side that receives: a function that takes a message's bytes and
 * the clock() when it was sent (default: now) and calls `deliver(bytes)` once they would have
 * arrived. `network` ({ bandwidth, latency }) is read at every message, so that a benchmark can
 * change it between runs. `counted` gets { bytes, messages } added to it for every message.
 */
export function direction(deliver, network, counted = { "bytes": 0, "messages": 0 }) {
    // When the link is free again, and the messages on their way: [{ bytes, arrival }], in order.
    let free = 0;
    const queue = [];
    let pumping = false;
    // Delivers what has arrived. A timer is coarse (15.6 ms steps on Windows), so it waits only
    // until shortly before the next arrival, and the rest by yielding until it is time.
    const pump = () => {
        const now = clock();
        while (queue.length > 0 && queue[0].arrival <= now) {
            deliver(queue.shift().bytes);
        }
        pumping = queue.length > 0;
        if (pumping) {
            const wait = queue[0].arrival - now;
            if (wait > COARSE) {
                setTimeout(pump, (wait - COARSE) * 1000);
            } else {
                yieldThen(pump);
            }
        }
    };
    const send = (bytes, sent = clock()) => {
        const { bandwidth, latency } = network;
        counted.bytes += bytes.length;
        counted.messages++;
        if (bandwidth === Infinity && latency === 0 && queue.length === 0) {
            // Not inside the sender's call, as no transport delivers.
            Promise.resolve(bytes).then(deliver);
            return;
        }
        free = Math.max(free, sent) + bytes.length / bandwidth;
        queue.push({ bytes, "arrival": Math.max(queue.at(-1)?.arrival ?? 0, free + latency) });
        if (!pumping) {
            pumping = true;
            yieldThen(pump);
        }
    };
    send.counted = counted;
    return send;
}

/**
 * Two ends of a link in this process, as gw.backend.Channel objects of `gw`: { ends: [a, b],
 * counted: [a to b, b to a] }, each { bytes, messages } sent that way so far.
 */
export function linkedChannels(gw, network) {
    const counted = [{ "bytes": 0, "messages": 0 }, { "bytes": 0, "messages": 0 }];
    const ends = [];
    const toB = direction((bytes) => ends[1].closed || ends[1].receive(bytes), network, counted[0]);
    const toA = direction((bytes) => ends[0].closed || ends[0].receive(bytes), network, counted[1]);
    ends.push(new gw.backend.Channel({ "send": (bytes) => toB(bytes.slice()) }));
    ends.push(new gw.backend.Channel({ "send": (bytes) => toA(bytes.slice()) }));
    return { ends, counted };
}
