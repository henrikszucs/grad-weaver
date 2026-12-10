// The demos of the Demos page: small networks that run in the page, each an entry here and a
// module of its own in this folder, as a tool is (see ../tools/index.js): its page is
// #/demos/<slug>, and its module exports mount(element), which may return a function that the
// router calls when the page is left. What they download (the library in lib/, the data and
// weights in demos/) is kept for offline use once fetched; the modules are in PRECACHE.
//
// The Demos navigation groups them by task, as the documentation groups its pages: kinds of data
// first, then kinds of answer, as the examples' categories are. A demo is in every group its
// `groups` name, so one may show in several (the digits are an image task and a classification).
// A group's slug is also the address of its section on the Demos page (#/demos/<group>), so no
// demo's slug may be one (tests/website/website.test.js checks).

export const DEMO_GROUPS = [
    {
        "slug": "image",
        "title": "Image tasks",
        "description": "Networks that look at pictures. These read small grey pictures of 28 × 28 pixels, as many of the first image networks did."
    },
    {
        "slug": "tabular",
        "title": "Tabular data",
        "description": "Rows of numbers and categories, as in a spreadsheet or a CSV file: measurements, prices, answers to a form."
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
        "description": "The network makes something new, here pictures, in the style of what it learned from."
    }
];

export const DEMOS = [
    {
        "slug": "digits",
        "title": "Handwritten digits",
        "icon": "draw",
        "groups": ["image", "classification"],
        "description": "Draw a digit, and a network trained on MNIST reads it. Then train your own network, right in this page.",
        "load": () => import("./digits.js")
    },
    {
        "slug": "clothing",
        "title": "Photos of clothing",
        "icon": "checkroom",
        "groups": ["image", "classification"],
        "description": "A network sorts Fashion-MNIST's photos of clothing into ten kinds. Pick a photo, or train your own network.",
        "load": () => import("./clothing.js")
    },
    {
        "slug": "diffusion",
        "title": "Clothing from noise",
        "icon": "auto_awesome",
        "groups": ["image", "generation"],
        "description": "A diffusion model, trained on Fashion-MNIST, turns random noise into new pictures of the kind of clothing you choose, step by step.",
        "load": () => import("./generate.js")
    }
];

/** The demos of a group, in the order of DEMOS. */
export function demosOf(group) {
    return DEMOS.filter((demo) => demo.groups.includes(group));
}
