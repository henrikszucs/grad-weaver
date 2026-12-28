# The GradWeaver website

The project's website: an introduction (`#/`), lessons in machine learning (`#/learn`), the documentation (`#/docs/...`), demos of small networks that run in the page (`#/demos`), a page for interactive tools (`#/tools`) and the news (`#/news`). It is a static progressive web app: a page that never loads again while one moves around it, which works offline and installs as an app. Plain HTML, CSS and JavaScript modules, styled with [beercss](https://www.beercss.com) (Material Design 3), which run as they are from this folder. The repository's build (`npm run build`) writes the library the demos load, `lib/gradweaver.mjs`, and a smaller copy of the whole site for deploying, `dist/website/` (see [The build](#the-build)).

## Trying it

```sh
npm run website               # https://localhost:8443/, with a self-signed certificate
npm run website -- --trust    # once: this machine's browsers trust that certificate
npm run website -- --http     # http://localhost:8080/
npm run website -- --root dist/website   # the build (npm run build first)
```

`src/serve.js` serves this folder as a static host would. It makes a self-signed certificate the first time (named "GradWeaver test server", for `localhost`, `127.0.0.1` and `::1` only, and no certificate authority) and keeps it in `node_modules/.cache/gradweaver-website/`. A browser that does not trust it warns before it shows the site, and registers no service worker (Chromium refuses even after "proceed"), so the offline app does not work.

`--trust` makes the browsers trust it. On Windows, and in WSL for the Windows browsers, it adds the certificate to the user's root store with `certutil`: Windows asks first in a dialog, and Chrome, Edge and Firefox then open the site without a warning. On macOS and Linux it prints the commands to run. `--untrust` takes it back. A new certificate (a year later, or for other addresses) needs `--trust` again; the server says so when it starts.

The other ways to a secure context are `--http` (`http://localhost` is one too) and a trusted certificate of one's own with `--cert` and `--key` ([mkcert](https://github.com/FiloSottile/mkcert) makes them). `--host 0.0.0.0` makes the site reachable from a phone on the same network; the certificate then names the machine's addresses too. `--port`, `--root` and `--quiet` do what they say.

Every response says `Cache-Control: no-cache`, and the service worker asks the network first for the site's own files, so an edited file shows on the next load.

## The build

`npm run build` writes `dist/website/` (`src/build/website.js`), the site as a static host serves it, smaller:

- The site's modules: `js/app.js` and what it imports, bundled by Rollup into `js/app.js` and a chunk for each module loaded on demand (the demos), minified by UglifyJS: about 45 KB instead of 105 KB.
- The stylesheets: one, `css/style.css`, in the order `index.html` links them, without comments and spaces; `index.html` links it in their place. A new stylesheet must be linked in `index.html`, or the build fails.
- `index.html` and the pages, without comments and indentation, but in `<pre>`, `<textarea>`, `<script>` and `<style>`, whose text stays as written: a page looks the same to the pixel. `index.html`'s own script is minified; the manifest is compact JSON.
- The service worker, with `PRECACHE` listing the build's files.
- Copied: `icons/`, `demos/`, the library (its browser build, `lib/gradweaver.mjs`), and of `vendor/` what the site loads (`PRECACHE`'s files, what beercss's stylesheet names) and the licenses. Left out: the READMEs and the vendored packages' other files.

`dist/` is committed, and CI compares it with a rebuild: build after every change here, and commit `dist/website/` with it. `tests/website/website-build.test.js` checks the build, and `tests/browser/browser-website.test.js` opens it in Chromium, Firefox and WebKit, and `tests/browser/browser-website-tools.test.js` uses its demos' gate and the code playground there.

## Deploying

The site is at https://gradweaver.org/, deployed with each release from the build of its commit, so that it documents the package as published.

Copy `dist/website/` (or this folder) to any static host, at any path (GitHub Pages, a CDN, a bucket): every address in it is relative, and pages are named in the address's hash (`#/docs/models`), so the host needs no rewrite rules. It has to be served over HTTPS for the service worker. The site serves every file it uses but one demo's: the speed demo (`#/demos/speed`) loads TensorFlow.js and ONNX Runtime Web from the jsDelivr CDN when the reader runs them (`js/demos/speed-cdn.js`: fixed versions, each script checked against its hash), since ONNX Runtime's WebAssembly alone is 15 to 29 MB; GradWeaver runs there without them, offline too.

## How it is built

```
index.html              the shell: header, navigation, the dialogs; the page goes into #page
manifest.webmanifest    the app's name, icons and colours, for installing it
sw.js                   the service worker: PRECACHE, the files kept for offline use
css/palette.css         the default palette, green: Material dynamic colour of #2e7d32, in place of beercss's purple
css/site.css            the shell's styles, on top of beercss; css/docs.css: the side navigation (of the docs, the
                        lessons and the demos), a page's menu of its sections and its pager; css/content.css: the
                        pages' (code, tables, home, backend labels); css/learn.css: the lessons' and the news' (cards,
                        the lessons' justified text, figures, animations and their player, a program's output, the boxes of a lesson); css/art.css: the illustrations at the top of
                        the home, News and Getting started pages and the first lesson (inline SVG drawn with its classes: the theme's
                        colours and two accents of its own, so they follow the mode and the colour chosen);
                        css/tools.css: the tools' (the code playground's editor and output)
js/app.js               the entry: appearance, router, the service worker
js/art.js               the home page's drawing, whose objects drift away from the mouse pointer or a finger
js/router.js            moves between pages by the hash, without loading the page again
js/navigation.js        the side navigation of the docs, the lessons and the demos (groups and submenus that fold), in a
                        column on large screens and the drawer on others, and marking the page shown in it
js/pages.js             what the router adds to pages: a page's menu of its sections, a subpage's way up, pager,
                        the lists of tools and demos (the demos a section per group), an item's page
js/routes.js            the two books: the documentation's pages, in order and in groups, and their subpages; the
                        lessons, in order and by topic, and the sessions of the projects
js/lessons.js           a lesson's frame (way up, group and place, pager), and a project's list of sessions
js/animations/          the lessons' animations: index.js (their registry), player.js (the button and the bar), draw.js
                        (what they are drawn with), points.js (the points of the first lessons), a module for each
js/news.js              the news: every post, newest first, with its date, kind and summary (from the
                        library's first release on)
js/posts.js             the News page's list (a page of PER_PAGE posts at a time, of every kind or one,
                        each at an address of its own), the home page's newest posts, and a post's frame
js/shelves.js           the pages that list items, each with a page of its own: tools and demos
js/theme.js             light, dark or system mode, and the colour; kept in localStorage
js/code.js              colours and a copy button for code blocks; a program's (data-run) way into the playground
js/gate.js              what a demo's page shows before it loads: its place blurred, under a button that loads it
js/notify.js            short messages (beercss's snackbar)
js/tools/index.js       the registry of tools; playground.js, the code playground (its examples in snippets.js),
                        and runner.js, which runs a program in a worker of its own (playground-worker.js), there
                        and in the pages
js/demos/               the demos: index.js (their registry and their groups), drafts.js (the planned ones), library.js (loads lib/ and a resource), data.js,
                        networks.js and diffusion.js (shared with the scripts that train them), a module per demo;
                        speed.js: the speed demo (GradWeaver beside TensorFlow.js and ONNX Runtime Web), with
                        speed-runs.js (models, data, timing), speed-libraries.js, speed-onnx.js (its ONNX
                        files), speed-results.js and speed-cdn.js; live.js: what the demos share that show a
                        network while it learns (the player, the chart of the loss, the colours): the line
                        demo (fit-line.js, fit-line-model.js) and the network builder (builder.js, with
                        builder-layout.js, builder-view.js, builder-model.js and builder-problems.js)
css/live.css            the styles of the demos of js/demos/live.js: the plot, the chart, the network
css/demos.css           the demos' styles: the drawing pad, pictures, chances as bars; css/speed.css: the speed
                        demo's (its choices, its charts and table)
pages/                  the content: home.html, demos.html, tools.html, news.html, not-found.html,
                        docs/<page>.html, docs/<page>/<subpage>.html, learn/<lesson>.html, learn/<project>/<session>.html,
                        news/<post>.html
lib/                    gradweaver.mjs: the library's browser build, which npm run build copies here from
                        dist/gradweaver.browser.mjs (without its map)
demos/                  the demos' data (data/: MNIST and Fashion-MNIST, IDX gzipped) and weights (models/: .gw);
                        see demos/README.md
icons/                  the project icon (from src/icons/), and its PNGs for the manifest
vendor/                 beercss and material-dynamic-colors, as published (see vendor/README.md)
```

A page is an HTML fragment, fetched once and kept in memory. The router shows it in `#page`, marks the navigation (opening the group and the submenu of the page shown), sets the title, and for a documentation page adds a folded menu of its sections (its `h2`s with an `id`), the links to the pages before and after it, and for a subpage the way up to its page; a lesson and a post get the same. The header's links are for large screens; phones and tablets have a bar of the same links at the bottom. Each history entry keeps its scroll position. `index.html` applies the saved mode and colour in a small script before anything is drawn, so that the page does not flash.

The service worker saves every file in `PRECACHE` when it installs. Afterwards the site's own files come from the network first and from the saved copy when offline; `vendor/`, `icons/` and the demos' data and weights (`demos/`) come from the saved copy first, since they do not change under their names: raise `VERSION` in `sw.js` when they do. The demos' heavy files (`lib/`, `demos/`, about 6 MB in all) are not in `PRECACHE`, which every visitor downloads: a demo saves them when it first fetches them.

## Adding a documentation page

1. Write `pages/docs/<slug>.html`: an `<h1 class="h4">` title, a `<p class="lead">`, and sections as `<h2 class="h6" id="...">`; code as `<pre><code class="language-js">` (or `language-sh`, `language-html`), with `<` and `&` escaped.
2. Add it to `DOCS` in `js/routes.js`, in its group, with a [Material Symbols](https://fonts.google.com/icons) icon.
3. Add the file to `PRECACHE` in `sw.js`.

Link to it as `#/docs/<slug>`, or to a section as `#/docs/<slug>/<id>`.

A long page becomes a page and its subpages, as Ops and Layers are: each subpage is `pages/docs/<page>/<slug>.html`, an entry in its page's `pages` in `DOCS` (an icon is optional), and a line in `PRECACHE`. The navigation shows them in a submenu under the page, folded until one of them is shown, and the pager goes through them after the page. Link to one as `#/docs/<page>/<slug>`, or to its section as `#/docs/<page>/<slug>/<id>`; a subpage's slug must not be one of its page's section ids, which share those addresses. `tests/website/website.test.js` checks that every page is in the navigation and in `PRECACHE`, and that the links between pages lead somewhere.

## Adding a lesson

A lesson is `pages/learn/<slug>.html` and an entry in `LESSONS` (`js/routes.js`), in its group (a topic: Data managing, Basics, Computer vision, ...), with an icon and a line that says what it teaches, which the navigation shows as a tooltip; and a line in `PRECACHE`. Its page is `#/learn/<slug>`; the router adds the way up, its group and its place in it, the menu of its sections and the links to the lessons before and after it. `#/learn` is the first lesson, "What this site is for", and `#/learn/<group>` a group's first one, so a lesson's slug is never a group's id. A lesson ends with "Next:" and a link to the lesson after it (`tests/website/website.test.js` checks both).

A larger example is a **project**: a lesson with sessions, its entry's `pages`, each `pages/learn/<project>/<session>.html` with an icon and a description of its own. The project's page says what it is about, and has an empty `<div data-session-list></div>`, where the router puts a card per session to choose from; the navigation shows them in a submenu. Each session has a whole program, which runs without the sessions before it.

Write it as a documentation page is written, for a reader who knows some JavaScript and no machine learning: an idea in plain words, then a program that shows it. A whole program is `<pre><code class="language-js" data-run>`, followed by what it prints, `<pre class="output"><code>`: the page gives it a Run button, which runs it in its place, and a button that opens it in the playground. `tests/website/website-programs.test.js` runs every such program (with `"gradweaver"` taken from `src/`) and compares, so a change of the library that changes the numbers shows there. Make its data from a seeded generator, never `Math.random()`, so that the output is the same on every run. A lesson may end with `<div class="in-short">` and set things to try in `<div class="try-it">`, and draws its figures as inline SVG with the classes of `css/learn.css` only (`line`, `dot`, `node`, `axis`, ...), so that they follow the mode and the colour.

### An animation

A figure that moves is `<figure class="figure" data-animation="<name>">` with an empty `<svg viewBox="..." role="img" aria-label="...">` and a `<figcaption>`; an entry in `ANIMATIONS` (`js/animations/index.js`), a module in `js/animations/`, and a line in `PRECACHE`. The module exports `{ seconds, steps, frame(t) }`: `frame(t)` gives the picture and a sentence about it for any `t` from 0 to 1, from `t` alone, since the reader drags the bar anywhere. Calculate what it shows, with the numbers of the lesson, rather than draw it by hand. `player.js` adds the button, the bar and the line of text; nothing moves until the reader starts it. `tests/website/website-animations.test.js` goes through every animation.

## Adding a news post

The news starts with the library's first release, 0.1.0. The News page shows `PER_PAGE` posts at a time (`js/posts.js`), newest first, at `#/news`, `#/news/page/<n>` and, for one kind, `#/news/<kind>` and `#/news/<kind>/page/<n>`, so a post's slug is never `page` or a kind's (`tests/website/website.test.js` checks).

A post is `pages/news/<slug>.html` and an entry in `NEWS` (`js/news.js`), at the top: its title, its date (`YYYY-MM-DD`), its kind (`release` for release notes, `article`, `announcement`) and a summary, which the News page and the home page show; and a line in `PRECACHE`. Its page is `#/news/<slug>`, with the way up, its kind and date, and the links to the newer and the older post. Release notes name what reached the repository, on the day it did, and link to the documentation of each part.

## Adding a tool or a demo

A tool is an entry in `TOOLS` (`js/tools/index.js`) and a module in `js/tools/`, whose `mount(element)` draws the tool and may return a function that cleans it up when the page is left. Its page is `#/tools/<slug>`, and the Tools page lists it. Add the module to `PRECACHE` too. A demo is the same in `DEMOS` (`js/demos/index.js`) and `js/demos/`, with its page at `#/demos/<slug>`, and names its `groups`: the Demos navigation groups the demos by task, as the documentation groups its pages (kinds of data, such as Image tasks and Tabular data, then kinds of answer, such as Classification, Regression and Generation; `DEMO_GROUPS`), and a demo shows in each group it names. The Demos page has a section per group, at `#/demos/<group>`, so a demo's slug must not be a group's (`tests/website/website.test.js` checks); a group without a demo says "Not implemented yet". A demo that is only planned is an entry in `DRAFTS` (`js/demos/drafts.js`): a title, an icon, its groups and a short description, without a module. It is listed after the others with the label "Coming soon", and its page says that it is not built yet; once built, its entry moves to `DEMOS`. A demo's page has the way up to the Demos page, its groups, and the links to the demos before and after it. The demo gets the library and a resource from `library()` in `js/demos/library.js`, and frees its models in the function it returns (async: the resource goes after them).

A demo asks before it loads (`ask`, with `download`, what it fetches, in words): its page shows its place blurred, with a button "Load the demo" and what that downloads (`js/gate.js`), and nothing is fetched until the reader presses it; the rest of the page stays readable. When the page is left, the demo's own clean-up runs, then the resource it ran on is removed with everything on it, and the datasets it read are let go (`demo()` in `js/demos/index.js`), so a visitor who reads on does not keep a GPU's memory. A demo still at work after its page was left gets no new resource (`library()` rejects).

### The code playground

The first tool, `#/tools/playground`: an editor (a textarea over the same text coloured by `highlightJs()` of `js/code.js`), examples (`js/tools/snippets.js`), and the output. A program runs as a module in a worker of its own (`js/tools/playground-worker.js`), with its imports of `"gradweaver"` turned into the address of `lib/gradweaver.mjs`; the worker sends what `console` prints, and an error with its line. It ends when the program has run, at Stop, and when the page is left, which frees everything the program made, a GPU's device included. A program that imports Node's modules (`node:fs`) is refused before it runs. The code is kept in `localStorage`. A lesson's program (`data-run`) gets a button that opens it here (through `sessionStorage`). The build bundles the worker as an entry of its own, `js/playground-worker.js`, beside the playground's chunk, so the address the page starts it by holds in both.

## The demos' data and weights

The demos run networks that were trained beforehand, and train new ones in the page, on files the site ships in `demos/`. They are made from the datasets (`npm run dependency -- mnist fashion-mnist`):

```sh
node src/website/demos/data.js                 # demos/data/: the first images of MNIST and Fashion-MNIST
node src/website/demos/train.js mnist          # demos/models/mnist.gw, a few minutes on the CPU
node src/website/demos/train.js fashion-mnist  # demos/models/fashion-mnist.gw
node src/website/demos/train.js diffusion      # demos/models/diffusion.gw, about 80 minutes on 20 threads
```

The networks are those of `js/demos/networks.js`, which the page builds too: train them again when they change, and raise `VERSION` in `sw.js`. `tests/website/website-demos.test.js` checks that the shipped weights still load into the library and are still right.

## Conventions

The code style of the repository holds here too (double quotes, four spaces; `npm run lint` checks the JavaScript, but not `vendor/`). Text follows the README's: plain words, what something does rather than how good it is, and only what the library does today.

Every text of the site is easy to read: short sentences with one idea each, everyday words, and a new word explained where it first appears, with an example from daily life where one helps.

The starter sections (the lessons of Introduction) are for everybody, also a reader who has never written a program: no code, no formulas, no names of licenses, formats or hardware, and no word that needs another lesson. The first lessons of Basics explain an idea in the same way before its program and its formulas.
