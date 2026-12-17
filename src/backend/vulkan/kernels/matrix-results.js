// The results of the products' template (matrix-template.js): each subgroup's matrices of sums
// written out through workgroup memory, a matrix at a time, rounded to the result's dtype. The
// matrices go into tileA, which no subgroup reads once the loop has passed its last barrier, each
// subgroup into 1 KB of its own, so that it waits for itself only: an array of their own took
// 4 KB more of workgroup memory, and with it two workgroups fit on a multiprocessor of the RTX
// 3090, not three (CUDA keeps 1 KB a workgroup besides), where GPT-2's products of a transposed B
// took 14% longer on "cuda". Where the result's rows are of a multiple of 8 values, an invocation
// writes 8 neighbouring ones with 16-byte stores (one of 16-bit values, two of a chunk of a split
// sum's f32s); else values one by one, the subgroup's 32 at a time along the rows. A product
// finished by element-wise work (finished-products.js) does that work on the values instead, its
// `finish` writing the work's results where the product's would have gone.

/**
 * The results of a pass ({ dtype, M, N, chunk, T, SUBGROUP, sums, rows }: the template's, `sums` its
 * matrices [i, j] of WM / T x WN / T, sum{i}_{j}; `rows`, where a row of the product is not the
 * result's row of its number (a phase of a convolution: conv-phases-matrices.js), { index(row),
 * inside(row) }, WGSL of the result's row and of whether there is one): { binding, helpers, lines }, the element type
 * of output0, the functions the lines call, and the lines at the end of main(). With `finish`
 * (of a pass whose sum is whole), the lines of the functions that take the sums in place of their
 * writing: finish8(at: u32, low: vec4f, high: vec4f), of 8 neighbouring values from `at` on in the
 * result, where its rows are of a multiple of 8, else finish1(at: u32, sum: f32).
 */
export function resultsOf(shader, { dtype, M, N, chunk, T, SUBGROUP, sums, rows = null }, finish = null) {
    const per = (T * T) / SUBGROUP;
    const vectors = N % per === 0 ? per : 1;
    const element = chunk > 0 ? "f32" : shader.layout(dtype).storage;
    const binding = vectors === 1 ? element : chunk > 0 ? "vec4f" : "vec4<u32>";
    // A value rounded to the result's dtype as its buffer holds it, and two of them as a word.
    const stored = (value) => (chunk > 0 ? value : shader.store(shader.round(value, dtype), dtype));
    const helpers = finish ?? (vectors > 1 && chunk === 0
        ? [`fn pack(a: f32, b: f32) -> u32 { ${element === "f16" ? `return bitcast<u32>(vec2<f16>(${stored("a")}, ${stored("b")}));` : `return u32(${stored("a")}) | (u32(${stored("b")}) << 16u);`} }`]
        : []);
    const at = rows === null ? `group.z * ${M * N}u + row * ${N}u + column` : `(${rows.index("row")}) * ${N}u + column`;
    const inside = rows === null ? `row < ${M}u` : rows.inside("row");
    // The lines of matrix [i, j]: stored, then written by the subgroup's invocations.
    const written = ([i, j]) => {
        const place = (rowOf, columnOf) => [`        let row = row0 + warpRow + ${i * T}u + ${rowOf};`, `        let column = col0 + warpCol + ${j * T}u + ${columnOf};`];
        const write = vectors === 1
            ? [
                `    for (var e = lane % ${SUBGROUP}u; e < ${T * T}u; e += ${SUBGROUP}u) {`,
                ...place(`e / ${T}u`, `e % ${T}u`),
                `        if (${inside} && column < ${N}u) {`,
                ...(finish === null
                    ? [`            output0[${at}] = ${stored("bitcast<f32>(tileA[staged + e / 4u][e % 4u])")};`]
                    : [`            finish1(${at}, bitcast<f32>(tileA[staged + e / 4u][e % 4u]));`]),
                "        }",
                "    }"
            ]
            : [
                "    {",
                `        let low = bitcast<vec4f>(tileA[staged + ${per / 4}u * (lane % ${SUBGROUP}u)]);`,
                `        let high = bitcast<vec4f>(tileA[staged + ${per / 4}u * (lane % ${SUBGROUP}u) + 1u]);`,
                ...place(`(lane % ${SUBGROUP}u) / ${T / per}u`, `(lane % ${T / per}u) * ${per}u`),
                `        if (${inside} && column < ${N}u) {`,
                ...(chunk > 0
                    ? [`            output0[(${at}) / 4u] = low;`, `            output0[(${at}) / 4u + 1u] = high;`]
                    : finish === null
                        ? [`            output0[(${at}) / 8u] = vec4<u32>(pack(low.x, low.y), pack(low.z, low.w), pack(high.x, high.y), pack(high.z, high.w));`]
                        : [`            finish8(${at}, low, high);`]),
                "        }",
                "    }"
            ];
        return [
            `    subgroupMatrixStore(&tileA, staged, sum${i}_${j}, false, ${T / 4}u);`,
            "    subgroupBarrier();",
            ...write,
            "    subgroupBarrier();"
        ];
    };
    return { binding, helpers, vectors, "lines": [`    let staged = warp * ${(T * T) / 4}u;`, ...sums.flatMap(written)] };
}
