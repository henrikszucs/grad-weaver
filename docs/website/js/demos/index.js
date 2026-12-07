// The demos of the Demos page: small networks that run in the page, each an entry here and a
// module of its own in this folder, as a tool is (see ../tools/index.js): its page is
// #/demos/<slug>, and its module exports mount(element), which may return a function that the
// router calls when the page is left. What they download (the library in lib/, the data and
// weights in demos/) is kept for offline use once fetched; the modules are in PRECACHE.

export const DEMOS = [
    {
        "slug": "digits",
        "title": "Handwritten digits",
        "icon": "draw",
        "description": "Draw a digit, and a network trained on MNIST reads it. Then train your own network, right in this page.",
        "load": () => import("./digits.js")
    },
    {
        "slug": "clothing",
        "title": "Photos of clothing",
        "icon": "checkroom",
        "description": "A network sorts Fashion-MNIST's photos of clothing into ten kinds. Pick a photo, or train your own network.",
        "load": () => import("./clothing.js")
    },
    {
        "slug": "diffusion",
        "title": "Clothing from noise",
        "icon": "auto_awesome",
        "description": "A diffusion model, trained on Fashion-MNIST, turns random noise into new pictures of the kind of clothing you choose, step by step.",
        "load": () => import("./generate.js")
    }
];
