// The interactive tools of the Tools page. A tool is an entry here and a module of its own in
// this folder:
//
//     { "slug": "memory", "title": "Memory estimate", "icon": "calculate",
//       "description": "One sentence on what it does.",
//       "load": () => import("./memory.js") }
//
// Its page is #/tools/<slug>. The module exports mount(element), which draws the tool into the
// element, and may return a function that the router calls when the page is left (to stop
// timers, workers, free tensors). Add the module to PRECACHE in sw.js, so that the tool works
// offline. A tool that downloads much before it can be used asks first, as a demo does: `ask`
// and `download` (../demos/index.js).

export const TOOLS = [
    {
        "slug": "playground",
        "title": "Code playground",
        "icon": "terminal",
        "description": "Write a program with GradWeaver and run it in this page: train a model, try an option, see what it prints. Start from an example, or open a lesson's program here.",
        "load": () => import("./playground.js")
    }
];
