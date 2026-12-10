// Gives the thread back for a moment: timers, rendering, and messages and work for a device that
// were handed over but leave only once the thread is free.

export const pause = typeof setImmediate === "function"
    ? () => new Promise((resolve) => setImmediate(resolve))
    : () => new Promise((resolve) => setTimeout(resolve, 0));
