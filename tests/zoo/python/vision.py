"""torchvision's models for the zoo (zoo.py): each function takes the spec's options and gives the
module as torchvision builds it, with its own initialization (zoo.py seeds it first); where
`weights` names a published file (torchvision's .pth, downloaded and checked by datasets/), its
weights are loaded, and a last layer of `classes` scores replaces the published one, as a model is
fine-tuned. Dropout and stochastic depth are `dropout` and `stochastic_depth` (default 0: a
training step that draws random numbers cannot be compared)."""

import torch
import torchvision


def published(model, options, last):
    """`model` with the published weights of `options["weights"]`, if any, and a new last layer
    (`last`: the name of the classifier's module) of `options["classes"]` scores."""
    if options.get("weights"):
        model.load_state_dict(torch.load(options["weights"], map_location="cpu", weights_only=True))
    head = getattr(model, "classifier")[last]
    getattr(model, "classifier")[last] = torch.nn.Linear(head.in_features, options["classes"])
    return model


def resnet18(options):
    return torchvision.models.resnet18(num_classes=options["classes"])


def mobilenet_v3_small(options):
    model = torchvision.models.mobilenet_v3_small(dropout=options.get("dropout", 0.0))
    return published(model, options, 3)


def efficientnet_b0(options):
    model = torchvision.models.efficientnet_b0(dropout=options.get("dropout", 0.0), stochastic_depth_prob=options.get("stochastic_depth", 0.0))
    return published(model, options, 1)
