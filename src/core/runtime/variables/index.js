// The variable stores: they hold the current values of a graph's variables between steps, in
// host memory (VariableStore), in the memory of a device that holds variables in host memory of
// its own (MemoryVariableStore: "wasm"), or on a device with memory of its own
// (DeviceVariableStore).
// Either one's withOwn() makes a store with some variables of its own (local.js). Every store
// gives each variable's value a stamp, a new one at each write (stamps.js).

export { DeviceVariableStore } from "./device-store.js";
export { MemoryVariableStore } from "./memory-store.js";
export { VariableStore } from "./store.js";
