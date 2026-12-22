// The lessons' animations, by the name that a figure gives in its data-animation; each in a module
// of its own, loaded when a lesson that shows it opens. A module's default export is
// { seconds, steps, frame(t) }: how long it plays, how many moves of an arrow key go from its start
// to its end, and what it shows at t, from 0 (the start) to 1 (the end): { picture, text }, the
// content of the figure's <svg> and a sentence about that moment. A frame depends on t alone, so
// the bar can be dragged anywhere, forwards and backwards (player.js).

export const ANIMATIONS = {
    "line": () => import("./line.js"),
    "descent": () => import("./descent.js"),
    "hinges": () => import("./hinges.js"),
    "softmax": () => import("./softmax.js"),
    "valley": () => import("./valley.js"),
    "dropout": () => import("./dropout.js"),
    "convolution": () => import("./convolution.js"),
    "recurrent": () => import("./recurrent.js"),
    "attention": () => import("./attention.js"),
    "noise": () => import("./noise.js"),
    "table": () => import("./table.js"),
    "cleaning": () => import("./cleaning.js"),
    "average": () => import("./average.js"),
    "split": () => import("./split.js"),
    "scratch": () => import("./scratch.js"),
    "neighbours": () => import("./neighbours.js"),
    "augment": () => import("./augment.js"),
    "tokens": () => import("./tokens.js"),
    "temperature": () => import("./temperature.js"),
    "ring": () => import("./ring.js")
};
