// The demos of the Demos page: small networks that run in the page, each an entry here and a
// module of its own in this folder, as a tool is (see ../tools/index.js): its page is
// #/demos/<slug>, and its module exports mount(element), which may return a function that the
// router calls when the page is left. What they download (the library in lib/, the data and
// weights in demos/) is kept for offline use once fetched; the modules are in PRECACHE.
//
// A demo's page asks before it loads anything (`ask`, with what it downloads, `download`, and
// `cpu` where it runs on the CPU in any browser), and
// when it is left, the demo's own clean-up runs, then the resource it ran on is freed with
// everything on it, and the datasets it read are let go (demo() below).
//
// The Demos navigation groups them by task, as the documentation groups its pages: kinds of data
// first, then kinds of answer, as the examples' categories are, and last the benchmarks. A demo
// is in every group its `groups` name, so one may show in several (the digits are an image task
// and a classification).
// A group's slug is also the address of its section on the Demos page (#/demos/<group>), so no
// demo's slug may be one (tests/website/website.test.js checks).
//
// After the demos come the planned ones (drafts.js, `draft`): a title and a description each,
// labelled "Coming soon".

import { DRAFTS } from "./drafts.js";

export const DEMO_GROUPS = [
    {
        "slug": "basics",
        "title": "Start here",
        "description": "See with your own eyes how a model learns. You make the problem, press Play, and watch."
    },
    {
        "slug": "image",
        "title": "Image tasks",
        "description": "Networks that look at pictures. The finished ones read small grey pictures of 28 × 28 pixels, as many of the first image networks did."
    },
    {
        "slug": "tabular",
        "title": "Tabular data",
        "description": "Rows of numbers and categories, as in a spreadsheet or a CSV file: measurements, prices, answers to a form."
    },
    {
        "slug": "text",
        "title": "Text",
        "description": "Words and sentences: messages, reviews, stories."
    },
    {
        "slug": "classification",
        "title": "Classification",
        "description": "The answer is one class out of a fixed set, such as which digit or which kind of clothing, with the network's chance for each."
    },
    {
        "slug": "regression",
        "title": "Regression",
        "description": "The answer is a number, or many numbers, such as a price, a temperature or the pixels of a picture."
    },
    {
        "slug": "generation",
        "title": "Generation",
        "description": "The network makes something new, such as a picture or a text, in the style of what it learned from."
    },
    {
        "slug": "benchmarks",
        "title": "Benchmarks",
        "description": "How fast networks train and answer in your browser, with GradWeaver and with other libraries, on each backend your browser has."
    }
];

// A demo's module, wrapped: its page opens the shared library (library.js), and leaving it frees
// the resource and the data after the demo's own clean-up.
function demo(load) {
    return async () => {
        const [module, shared, data] = await Promise.all([load(), import("./library.js"), import("./data.js")]);
        return {
            "mount": (body) => {
                shared.openLibrary();
                const cleanup = module.mount(body);
                // The router does not wait for it: a failure to free is let go, as the page is.
                return () => (async () => {
                    try {
                        await cleanup?.();
                    } finally {
                        data.forgetData();
                        await shared.releaseLibrary();
                    }
                })().catch(() => {});
            }
        };
    };
}

export const DEMOS = [
    {
        "slug": "line",
        "title": "Draw a line through points",
        "icon": "show_chart",
        "groups": ["basics", "regression"],
        "description": "Click to place some points, and watch the smallest model there is find the best line through them.",
        "ask": true,
        "cpu": true,
        "download": "about 1.3 MB (GradWeaver itself)",
        "load": demo(() => import("./fit-line.js"))
    },
    {
        "slug": "network",
        "title": "Build a neural network",
        "icon": "hub",
        "groups": ["basics", "classification", "regression"],
        "description": "Choose a problem, or draw your own. Add layers and neurons, press Play, and watch every neuron while the network learns.",
        "ask": true,
        "cpu": true,
        "download": "about 1.3 MB (GradWeaver itself)",
        "load": demo(() => import("./builder.js"))
    },
    {
        "slug": "digits",
        "title": "Handwritten digits",
        "icon": "draw",
        "groups": ["image", "classification"],
        "description": "Draw a digit, and a network trained on MNIST reads it. Then train your own network, right in this page.",
        "ask": true,
        "download": "about 1.5 MB (GradWeaver itself, the network and 1,000 test pictures), and 1.5 MB more if you train your own",
        "load": demo(() => import("./digits.js"))
    },
    {
        "slug": "clothing",
        "title": "Photos of clothing",
        "icon": "checkroom",
        "groups": ["image", "classification"],
        "description": "A network sorts Fashion-MNIST's photos of clothing into ten kinds. Pick a photo, or train your own network.",
        "ask": true,
        "download": "about 1.8 MB (GradWeaver itself, the network and 1,000 test photos), and 2.1 MB more if you train your own",
        "load": demo(() => import("./clothing.js"))
    },
    {
        "slug": "diffusion",
        "title": "Clothing from noise",
        "icon": "auto_awesome",
        "groups": ["image", "generation"],
        "description": "A diffusion model, trained on Fashion-MNIST, turns random noise into new pictures of the kind of clothing you choose, step by step.",
        "ask": true,
        "download": "about 1.7 MB (GradWeaver itself and the network)",
        "load": demo(() => import("./generate.js"))
    },
    {
        "slug": "speed",
        "title": "Speed against other libraries",
        "icon": "speed",
        "groups": ["benchmarks"],
        "description": "Time the same network training and evaluating in GradWeaver, TensorFlow.js and ONNX Runtime Web, on each backend of your browser: WebGPU, WebGL, WebAssembly.",
        "ask": true,
        "download": "about 1.3 MB (GradWeaver itself); TensorFlow.js and ONNX Runtime Web come from the jsDelivr CDN only if you run them (1.5 to 2 MB, and 15 to 29 MB)",
        "load": demo(() => import("./speed.js"))
    },
    ...DRAFTS
];

/** The demos of a group, in the order of DEMOS. */
export function demosOf(group) {
    return DEMOS.filter((demo) => demo.groups.includes(group));
}
