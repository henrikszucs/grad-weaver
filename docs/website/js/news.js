// The news: release notes (what landed in the library), articles (how something in it works, and
// why) and announcements (the project and its website). Newest first; the News page (#/news)
// lists them from this list, and the home page shows the first few. A post's page is
// #/news/<slug>, its file pages/news/<slug>.html, which sw.js lists for offline use
// (tests/website/website.test.js checks both, and the order). The news starts with the library's
// first release.

export const KINDS = {
    "release": { "title": "Release notes", "icon": "new_releases" },
    "article": { "title": "Article", "icon": "article" },
    "announcement": { "title": "Announcement", "icon": "campaign" }
};

export const NEWS = [
    {
        "slug": "gradweaver-0-1-0",
        "title": "GradWeaver 0.1.0, the first release",
        "date": "2026-12-16",
        "kind": "release",
        "summary": "GradWeaver is on npm: Keras-like models that train and run on the CPU, WebGPU, WebGL, Vulkan and CUDA, in browsers, Node.js, Deno and Bun."
    }
];

/** A post's date as words: "8 December 2026". */
export function dateOf(post) {
    return new Date(`${post.date}T00:00:00Z`).toLocaleDateString("en-GB", { "day": "numeric", "month": "long", "year": "numeric", "timeZone": "UTC" });
}
