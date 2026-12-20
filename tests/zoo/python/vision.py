"""torchvision's models for the zoo (zoo.py), and transformers' vision transformer: each function
takes the spec's options and gives the module as its library builds it, with its own
initialization (zoo.py seeds it first); where `weights` names a published file (torchvision's
.pth, or a folder of transformers', downloaded and checked by datasets/), its weights are loaded,
and a last layer of `classes` scores replaces the published one, as a model is fine-tuned. Dropout
and stochastic depth are `dropout` and `stochastic_depth` (default 0: a training step that draws
random numbers cannot be compared). Where a parameter has no module of its own (ConvNeXt's layer
scale, ViT's class token and positions), the state_dict names it "<name>.weight", in the shape of
the port's layer (models/own-layers.js)."""

import torch
import torchvision
from transformers import AttentionInterface, ViTConfig, ViTForImageClassification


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


class Renamed(torch.nn.Module):
    """`inner` called as it is, its state_dict renamed by `rename` (a function of the dict)."""

    def __init__(self, inner, rename):
        super().__init__()
        self.inner = inner
        self.rename = rename

    def forward(self, *inputs):
        return self.inner(*inputs)

    def state_dict(self, *args, **kwargs):
        return self.rename({key.removeprefix("inner."): value for key, value in super().state_dict(*args, **kwargs).items()})


def layer_scales(state):
    """ConvNeXt's layer scales ([channels, 1, 1], a parameter of each block) as "<name>.weight",
    [channels]."""
    for key in [key for key in state if key.endswith(".layer_scale")]:
        state[key + ".weight"] = state.pop(key).reshape(-1)
    return state


def convnext_tiny(options):
    model = torchvision.models.convnext_tiny(stochastic_depth_prob=options.get("stochastic_depth", 0.0))
    return Renamed(published(model, options, 2), layer_scales)


def interpolated(positions, side):
    """A ViT's positions' table [1, 1 + n * n, width] for `side` x `side` patches, as transformers'
    ViTEmbeddings.interpolate_pos_encoding makes it: the class token's row, and the patches' grid
    resized by bicubic interpolation."""
    width = positions.shape[-1]
    grid = round((positions.shape[1] - 1) ** 0.5)
    patches = positions[:, 1:].reshape(1, grid, grid, width).permute(0, 3, 1, 2)
    patches = torch.nn.functional.interpolate(patches, size=(side, side), mode="bicubic", align_corners=False)
    return torch.cat((positions[:, :1], patches.permute(0, 2, 3, 1).reshape(1, -1, width)), dim=1)


def exact_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """transformers' eager attention (eager_attention_forward), but its softmax in float64 where the
    query is: eager takes it in float32 in any dtype, so that a float64 run, the reference, would
    carry float32's rounding there. Registered as "zoo-exact" (AttentionInterface)."""
    if scaling is None:
        scaling = query.size(-1) ** -0.5
    weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask
    wide = torch.float64 if query.dtype == torch.float64 else torch.float32
    weights = torch.nn.functional.softmax(weights, dim=-1, dtype=wide).to(query.dtype)
    weights = torch.nn.functional.dropout(weights, p=dropout, training=module.training)
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights


AttentionInterface.register("zoo-exact", exact_attention)


class Vit(torch.nn.Module):
    """transformers' ViTForImageClassification (DeiT-tiny's published architecture) on images of
    `size` x `size`: of the published folder `weights` (from_pretrained, which reads its older
    names), its positions' table interpolated to the size as transformers does for another size,
    or of `config` (ViTConfig's options); a new classifier of `classes` scores. Its state_dict as
    the port's (models/vit.js): the class token and the positions as "<name>.weight", [width] and
    [steps, width]."""

    def __init__(self, options):
        super().__init__()
        # Attention as transformers' eager, but exact in float64 ("zoo-exact"), or as PyTorch's
        # scaled_dot_product_attention ("sdpa", for the benchmark's speed).
        settings = {"num_labels": options["classes"], "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0, "attn_implementation": options.get("attention", "zoo-exact")}
        if options.get("weights"):
            # ignore_mismatched_sizes: the published classifier's 1000 scores give way to a new one.
            self.inner = ViTForImageClassification.from_pretrained(options["weights"], local_files_only=True, use_kernels=False, ignore_mismatched_sizes=True, **settings)
        else:
            self.inner = ViTForImageClassification(ViTConfig(**options["config"], image_size=options["size"], **settings))
        embeddings = self.inner.vit.embeddings
        side = options["size"] // embeddings.patch_size
        if embeddings.position_embeddings.shape[1] != 1 + side * side:
            embeddings.position_embeddings = torch.nn.Parameter(interpolated(embeddings.position_embeddings.detach(), side))
            embeddings.image_size = embeddings.patch_embeddings.image_size = (options["size"], options["size"])
            embeddings.patch_embeddings.num_patches = side * side
            self.inner.config.image_size = options["size"]

    def forward(self, images):
        return self.inner(pixel_values=images).logits

    def state_dict(self, *args, **kwargs):
        state = {key.removeprefix("inner."): value for key, value in super().state_dict(*args, **kwargs).items() if value.is_floating_point()}
        state["vit.embeddings.cls_token.weight"] = state.pop("vit.embeddings.cls_token").reshape(-1)
        state["vit.embeddings.position_embeddings.weight"] = state.pop("vit.embeddings.position_embeddings")[0]
        return state


def vit(options):
    return Vit(options)


def efficientnet_b0(options):
    model = torchvision.models.efficientnet_b0(dropout=options.get("dropout", 0.0), stochastic_depth_prob=options.get("stochastic_depth", 0.0))
    return published(model, options, 1)
