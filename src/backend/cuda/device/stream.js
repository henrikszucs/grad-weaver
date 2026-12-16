// The work of a "cuda" device: one stream, in order. CUDA queues work as it is asked for, but for
// the launches of kernels, which wait in Launches (launches.js) until the stream is used for
// anything else (its handle asked for), and are sent then. A submit records an event after the work so far, and a wait for it (until()) resolves once the
// event has passed: events are polled between tasks (../../gpu/polls.js), as the FFI takes no
// callbacks from the driver's threads. What the work holds (the staging memory of transfers) is
// let go once the event after it has passed. A result that leaves the context unusable (LOST in
// ../driver/results.js) loses the device.

import { Poller } from "../../gpu/polls.js";
import { cell } from "../driver/index.js";
import { check, CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CudaError, LOST, resultName } from "../driver/results.js";
import { Launches } from "./launches.js";

// cuStreamCreate's flag: the stream does not wait for the legacy default stream.
const NON_BLOCKING = 0x1;
// cuEventCreate's flag: an event that records no time, which is cheaper.
const NO_TIMING = 0x2;

export class Stream {
    #cu;
    #onLost;
    #handle;
    /** The launches held for the stream (launches.js). */
    launches;
    // Events no longer in flight, for the next submits.
    #events = [];
    // { value, event, held } of each submit whose event has not passed, oldest first.
    #inFlight = [];
    // What the work queued since the last submit holds: releases.
    #held = [];
    #submitted = 0;
    #done = 0;
    #waits = [];
    #poller = new Poller();

    /** `context` is { driver } of the device, its context current; `onLost(reason)` loses it. */
    constructor({ driver: { cu, pointerOf } }, onLost) {
        this.#cu = cu;
        this.#onLost = onLost;
        const handle = cell(BigUint64Array);
        check(cu.createStream(handle, NON_BLOCKING), "cuStreamCreate");
        this.#handle = handle[0];
        this.launches = new Launches(cu, pointerOf, (result, call) => this.check(result, call));
    }

    /** The stream (a CUstream), for work queued on it: the held launches are sent first, so that it runs after them. */
    get handle() {
        this.send();
        return this.#handle;
    }

    /** Sends the held launches. */
    send() {
        this.launches.send(this.#handle);
    }

    /** Checks a result of a call that queues work on the stream: throws, and loses the device where it is lost. */
    check(result, call) {
        if (result !== CUDA_SUCCESS) {
            this.#lostIf(result);
            throw new CudaError(call, result);
        }
    }

    // Keeps `release` until the work queued so far has run.
    hold(release) {
        this.#held.push(release);
    }

    /** Records an event after the work queued so far: the value until() takes. */
    submit() {
        this.#reclaim();
        let event = this.#events.pop();
        if (event === undefined) {
            const handle = cell(BigUint64Array);
            check(this.#cu.createEvent(handle, NO_TIMING), "cuEventCreate");
            [event] = handle;
        }
        const result = this.#cu.recordEvent(event, this.handle);
        if (result !== CUDA_SUCCESS) {
            this.#events.push(event);
            this.#held.splice(0).forEach((release) => release());
            this.check(result, "cuEventRecord");
        }
        this.#submitted++;
        this.#inFlight.push({ "value": this.#submitted, event, "held": this.#held.splice(0) });
        return this.#submitted;
    }

    /** Resolves once the work of the submit that returned `value` has run; rejects where the device is lost. */
    until(value) {
        if (value <= this.#done) {
            return Promise.resolve();
        }
        return new Promise((resolve, reject) => {
            this.#waits.push({ value, resolve, reject, "since": performance.now() });
            this.#poll();
        });
    }

    // Lets go of what the passed events' work held, and resolves their waits; true if the device answered.
    #reclaim() {
        while (this.#inFlight.length > 0) {
            const { value, event, held } = this.#inFlight[0];
            const result = this.#cu.queryEvent(event);
            if (result === CUDA_ERROR_NOT_READY) {
                break;
            }
            if (result !== CUDA_SUCCESS) {
                this.#lostIf(result);
                const error = new CudaError("cuEventQuery", result);
                this.#waits.splice(0).forEach((wait) => wait.reject(error));
                return false;
            }
            this.#inFlight.shift();
            this.#events.push(event);
            held.forEach((release) => release());
            this.#done = value;
        }
        const ready = this.#waits.filter((wait) => wait.value <= this.#done);
        this.#waits = this.#waits.filter((wait) => wait.value > this.#done);
        ready.forEach((wait) => wait.resolve());
        return true;
    }

    #poll() {
        this.#poller.poll(() => (this.#reclaim() && this.#waits.length > 0 ? Math.min(...this.#waits.map((wait) => wait.since)) : null));
    }

    #lostIf(result) {
        if (LOST.has(result)) {
            this.#onLost(`CUDA reported ${resultName(result)}: a kernel that ran past Windows' 2 seconds, or one that failed on the GPU`);
        }
    }

    // Ends every wait with `error` and frees the stream and its events, once the device has
    // waited for its work (device/index.js).
    destroy(error) {
        this.#waits.splice(0).forEach((wait) => wait.reject(error));
        for (const { event, held } of this.#inFlight.splice(0)) {
            held.forEach((release) => release());
            this.#events.push(event);
        }
        this.#held.splice(0).forEach((release) => release());
        this.#events.splice(0).forEach((event) => this.#cu.destroyEvent(event));
        this.launches.destroy();
        this.#cu.destroyStream(this.#handle);
    }
}
