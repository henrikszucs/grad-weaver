// The zoo's networks of tables and ratings (python/tables.py), ported to GradWeaver's layers as a
// user porting them would, each named as the PyTorch module, so that importWeights() with
// { layout: "pytorch" } finds every weight: an MLP of a table, an input of its numbers and one for
// each categorical column, each through an Embedding of its own, joined, through Dense layers with
// ReLU to the classes' scores; and a two-tower recommender, a user's Embedding and an item's, each
// through a tower of two Dense layers, their dot product the rating's guess.

/**
 * An MLP of a table: `numbers` numbers, a column of each of `vocabularies` categories (embedded in
 * `size`), `hidden` units twice, `classes` scores; the numbers' Input of `dtype`. Gives { inputs:
 * [numbers, ...categories], output }.
 */
export function tableMlp(gw, { numbers, vocabularies, size, hidden, classes, dtype = "float32" }) {
    const L = gw.layers;
    const inputs = [new L.Input({ "shape": [numbers], dtype, "name": "numbers" }), ...vocabularies.map((_, index) => new L.Input({ "shape": [1], "dtype": "int32", "name": `category${index}` }))];
    const embedded = vocabularies.map((count, index) => new L.Flatten().connect(new L.Embedding({ "inputDim": count, "outputDim": size, "name": `embeddings.${index}` }).connect(inputs[index + 1])));
    let x = new L.Concatenate({ "axis": -1 }).connect(inputs[0], ...embedded);
    x = new L.Dense({ "units": hidden, "activation": "relu", "name": "layers.0" }).connect(x);
    x = new L.Dense({ "units": hidden, "activation": "relu", "name": "layers.2" }).connect(x);
    return { inputs, "output": new L.Dense({ "units": classes, "name": "head" }).connect(x) };
}

/**
 * A two-tower recommender of `users` users and `items` items: embeddings of `size`, towers of
 * `hidden` then `out` units. Gives { inputs: [user, item], output }: the dot product [batch, 1].
 */
export function twoTower(gw, { users, items, size, hidden, out }) {
    const L = gw.layers;
    const tower = (name, input, count) => {
        const embedded = new L.Flatten().connect(new L.Embedding({ "inputDim": count, "outputDim": size, name }).connect(input));
        const middle = new L.Dense({ "units": hidden, "activation": "relu", "name": `${name.slice(0, -1)}_tower.0` }).connect(embedded);
        return new L.Dense({ "units": out, "name": `${name.slice(0, -1)}_tower.2` }).connect(middle);
    };
    const inputs = [new L.Input({ "shape": [1], "dtype": "int32", "name": "user" }), new L.Input({ "shape": [1], "dtype": "int32", "name": "item" })];
    return { inputs, "output": new L.Dot({ "axes": 1 }).connect(tower("users", inputs[0], users), tower("items", inputs[1], items)) };
}
