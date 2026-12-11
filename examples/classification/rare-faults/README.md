# Rare faults

A machine's sensors give six readings, and about one reading in fifty comes from a broken part. A network that always answers "no fault" is right 98% of the time and finds nothing: on data where one class is rare, accuracy says little. The tutorial measures what matters instead (precision, recall, F1 and the area under a curve, AUC), makes the rare class count more in the loss, and stops training at the epoch where the measure it watches is best.

Run it: `node examples/classification/rare-faults/main.mjs`. It takes about 5 seconds.

- [main.mjs](main.mjs): the tutorial, in two parts:
    - broken or not, one score: `BinaryCrossEntropy` plain, with `positiveWeight` 5, and with the ratio of working to broken readings as `positiveWeight`; the share of broken readings found (recall) goes from about half to nearly all, at the same AUC;
    - normal, worn or broken: `SoftmaxCrossEntropy` with `classWeights` that balance the classes (as Keras's "balanced"), recall per class and F1 averaged over the classes (`"macro"`);
    - in both, early stopping watches the measure of the rare class (`monitor`, `mode: "max"`) and keeps the weights of its best epoch.

The readings are made up in the tutorial, from a seed, so every run trains on the same data and prints the same numbers.
