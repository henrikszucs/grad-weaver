# Vendored files

Other projects' built files, which the website loads from here rather than from a CDN, so that it works offline and from any host. They are copied as published; nothing here is edited, linted or built. The one exception is the speed demo's other libraries, TensorFlow.js and ONNX Runtime Web, which it loads from the jsDelivr CDN when the reader runs them (`../js/demos/speed-cdn.js`, pinned versions and subresource integrity): ONNX Runtime's WebAssembly is 15 to 29 MB, too much to commit (twice, with `dist/website/`) for one demo.

| Folder | Package | Version | From | License |
|---|---|---|---|---|
| `beercss/` | [beercss](https://www.beercss.com) (Material Design 3 in CSS) | 5.0.3 | `dist/cdn/` of the npm package, whole | MIT (`beercss/LICENSE`) |
| `material-dynamic-colors/` | [material-dynamic-colors](https://github.com/leonardorafael/material-dynamic-colors) (a Material palette from one colour) | 1.2.0 | `dist/cdn/material-dynamic-colors.min.js` of the npm package | MIT (`material-dynamic-colors/LICENSE`) |

The packages' npm integrity:

- beercss 5.0.3: `sha512-d451Q/em0v+QJdymVPs9RP7tKwJbZiyv8TfvSeNT4ikbz65DJZu/rCwQllA5BHdQyn3g0yMW+QPQSQa2JYAz2A==`
- material-dynamic-colors 1.2.0: `sha512-mqPZqpuEGIzZ7/tMVjEnTrpwa6IbHDo46+2pM20boLnZNDkvbsz3S6t1cKHRSwRsK8dUEBElS39RmXwBPfgRwg==`

The site uses `beercss/beer.min.css`, `beercss/beer.min.js` (without query parameters, so that it loads none of the split files in `elements/`, `helpers/` and `settings/`), the icon fonts `material-symbols-outlined.woff2` and `material-symbols-subset.woff2`, and `material-dynamic-colors.min.js`, which `js/theme.js` imports when a colour is chosen. The rest of `beercss/` is the distributable as published.

## Updating

```sh
cd "$(mktemp -d)"
npm pack beercss@<version> material-dynamic-colors@<version>
mkdir beer mdc
tar -xzf beercss-<version>.tgz -C beer
tar -xzf material-dynamic-colors-<version>.tgz -C mdc
```

Then replace `beercss/` with `beer/package/dist/cdn/` and `beer/package/LICENSE`, and `material-dynamic-colors/` with `mdc/package/dist/cdn/material-dynamic-colors.min.js` and `mdc/package/LICENSE`; update the table and the integrity above (`npm view <package>@<version> dist.integrity`); and raise `VERSION` in `../sw.js`, so that browsers that keep the old files for offline use replace them.
