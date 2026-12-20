// Layers of the ports' own, for what PyTorch's models hold and no layer of the library does,
// written with the public API's Layer as a user porting them would; and their weights' loading:
// importWeights() converts the library's layers alone (a layer of another type is missing), so a
// port sets these by hand. The zoo's PyTorch side names each one's weight "<layer>.weight", in our
// layout (python/vision.py). Each class is made for the gw it is given, once. A variable is
// float32, so each casts it to its input's dtype, as the library's layers do: a model of float64
// inputs calculates in float64 (ops refuse to mix dtypes).

const made = new WeakMap();

// The classes of `gw`, made once.
function classesOf(gw) {
    if (!made.has(gw)) {
        made.set(gw, {
            /**
             * torchvision's layer scale (ConvNeXt's blocks): the input times a trained factor per
             * channel, "gamma", 1e-6 to start with.
             */
            "LayerScale": class LayerScale extends gw.layers.Layer {
                static typeName = "layerScale";

                build([shape]) {
                    this.gamma = this.addVariable("gamma", [shape.at(-1)], { "initializer": new gw.initializers.Constant({ "value": 1e-6 }) });
                }

                call([x], ops) {
                    return ops.mul(x, ops.cast(ops.read(this.gamma), x.dtype));
                }
            },
            /**
             * A vision transformer's class token: a trained vector, "token", put before the
             * patches of each sample: [batch, steps, features] gives [batch, 1 + steps, features].
             */
            "ClassToken": class ClassToken extends gw.layers.Layer {
                static typeName = "classToken";

                build([shape]) {
                    this.token = this.addVariable("token", [shape.at(-1)], { "initializer": new gw.initializers.Zeros() });
                }

                call([x], ops) {
                    const features = x.shape.at(-1);
                    const token = ops.broadcastTo(ops.reshape(ops.cast(ops.read(this.token), x.dtype), [1, 1, features]), [x.shape[0], 1, features]);
                    return ops.concat([token, x], 1);
                }
            }
        });
    }
    return made.get(gw);
}

/** The LayerScale class of `gw`. */
export const layerScaleOf = (gw) => classesOf(gw).LayerScale;

/** The ClassToken class of `gw`. */
export const classTokenOf = (gw) => classesOf(gw).ClassToken;

// Each type of layer of the ports' own, and its variable.
const VARIABLES = { "layerScale": "gamma", "classToken": "token" };

/**
 * Copies a safetensors file of PyTorch's layout (`file`, its bytes) into `model`: the library's
 * layers by importWeights(), and those of the ports' own from "<layer>.weight", as they are.
 */
export async function importWithOwn(gw, model, file) {
    await model.importWeights(file, { "layout": "pytorch", "strict": false });
    const own = model.summary().layers.filter(({ type }) => Object.hasOwn(VARIABLES, type));
    const { tensors } = await gw.data.readSafetensors(file, { "names": own.map(({ name }) => `${name}.weight`) });
    await model.setWeights(Object.fromEntries(own.map(({ name, type }) => [`${name}/${VARIABLES[type]}`, tensors[`${name}.weight`]])));
    Object.values(tensors).forEach((tensor) => tensor.dispose());
}
