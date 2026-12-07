// The pages of the documentation, in reading order and in groups: the side navigation, the drawer
// and the previous and next links are made from this list. A page's file is
// pages/docs/<slug>.html; sw.js lists it for offline use (tests/website.test.js checks both).

export const DOCS = [
    {
        "group": "Basics",
        "pages": [
            { "slug": "getting-started", "title": "Getting started", "icon": "rocket_launch" },
            { "slug": "models", "title": "Models and training", "icon": "model_training" },
            { "slug": "data", "title": "Tensors and datasets", "icon": "dataset" }
        ]
    },
    {
        "group": "Going further",
        "pages": [
            { "slug": "backends", "title": "Backends and devices", "icon": "memory" },
            { "slug": "custom", "title": "Custom layers and ops", "icon": "extension" },
            { "slug": "saving", "title": "Saving and smaller models", "icon": "save" }
        ]
    },
    {
        "group": "Reference",
        "pages": [
            { "slug": "api", "title": "API overview", "icon": "menu_book" },
            { "slug": "ops", "title": "Ops", "icon": "functions" }
        ]
    }
];

/** Every page of the documentation, in order. */
export const DOC_PAGES = DOCS.flatMap((group) => group.pages);
