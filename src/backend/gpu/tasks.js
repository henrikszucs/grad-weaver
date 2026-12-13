// Yielding to the event loop without a timer's delay, for the GPU backends' waits (WebGL's fences
// and compiles, WebGPU's reads): browsers delay a nested setTimeout() by 4 ms or more, longer than
// a prediction of a small model takes, while a message through a MessageChannel arrives in the
// next task. Where the runtime has setImmediate() (Node, Bun), that: in Node a loop through a
// MessageChannel held back Dawn's answers to reads (a prediction took 0.9 ms, 0.15 with
// setImmediate). The channel is made the first time it is needed.

let channel = null;
const waiting = [];

/** Resolves in a following task, without the delay of a timer. */
export function nextTask() {
    if (typeof setImmediate === "function") {
        return new Promise((resolve) => setImmediate(resolve));
    }
    if (typeof MessageChannel !== "function") {
        return new Promise((resolve) => setTimeout(resolve, 0));
    }
    if (channel === null) {
        channel = new MessageChannel();
        channel.port1.onmessage = () => waiting.shift()?.();
    }
    return new Promise((resolve) => {
        waiting.push(resolve);
        channel.port2.postMessage(null);
    });
}
