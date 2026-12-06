// The interactive tools of the Tools page: none yet. A tool is an entry here and a module of its
// own in this folder:
//
//     { "slug": "memory", "title": "Memory estimate", "icon": "calculate",
//       "description": "One sentence on what it does.",
//       "load": () => import("./memory.js") }
//
// Its page is #/tools/<slug>. The module exports mount(element), which draws the tool into the
// element, and may return a function that the router calls when the page is left (to stop
// timers, free tensors). Add the module to PRECACHE in sw.js, so that the tool works offline.

export const TOOLS = [];
