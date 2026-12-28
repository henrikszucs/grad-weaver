// The desktop backends, "cuda" and "vulkan": a GPU through its driver, reached by the runtime's FFI
// (Node.js 26.9 or later, Deno, Bun: gpu/ffi.js), which no browser has. The registry takes them
// from here. The browser build (src/build/library.js) bundles desktop-stand-ins.js in this module's
// place, so that it holds none of their code.

export { default as cuda } from "./cuda/index.js";
export { default as vulkan } from "./vulkan/index.js";
