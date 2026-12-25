"""Graph networks for the zoo (zoo.py), which no library of PyTorch's here has, written in torch as
their papers describe them, the graph a sample [1, nodes, features] and its edges given as lists
of the nodes' indices (`sources`, `targets`, the self-loops among them): a graph convolutional
network (Kipf & Welling, 2017), H' = Â H W + b, Â the edges' weights 1 / sqrt(degree of each
end); and a graph attention network (Veličković et al., 2018), each edge's weight a softmax over
its target's incoming edges of LeakyReLU(a_src · W h_source + a_dst · W h_target), the heads side by
side. Their parameters that are no module of their own are at the keys that the ports' layers
declare (their pytorchLayout, models/own-layers.js): a layer's "bias", "att_src" and "att_dst"
([heads, size]). Dropout at 0."""

import torch
import torch.nn.functional as F


def edges_of(options):
    return torch.tensor(options["sources"]), torch.tensor(options["targets"])


def keep_edges(module, edges):
    """The edges as buffers of `module` (not in its state_dict), so that they go where it goes."""
    module.register_buffer("sources", edges[0], persistent=False)
    module.register_buffer("targets", edges[1], persistent=False)


class GraphConvolution(torch.nn.Module):
    """Â (x W) + b: the projection "lin", then each node the sum of its edges' sources' times their
    weights, plus "bias"."""

    def __init__(self, inputs, outputs, edges, weights):
        super().__init__()
        self.lin = torch.nn.Linear(inputs, outputs, bias=False)
        self.bias = torch.nn.Parameter(torch.zeros(outputs))
        keep_edges(self, edges)
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float64)[:, None], persistent=False)

    def forward(self, x):
        h = self.lin(x)
        messages = h.index_select(1, self.sources) * self.weights.to(h.dtype)
        return torch.zeros_like(h).index_add(1, self.targets, messages) + self.bias


class Gcn(torch.nn.Module):
    """Two graph convolutions ("conv1", "conv2") with ReLU between them."""

    def __init__(self, options):
        super().__init__()
        edges = edges_of(options)
        self.conv1 = GraphConvolution(options["features"], options["hidden"], edges, options["weights"])
        self.conv2 = GraphConvolution(options["hidden"], options["classes"], edges, options["weights"])

    def forward(self, x):
        return self.conv2(torch.relu(self.conv1(x)))


def gcn(options):
    return Gcn(options)


class GraphAttention(torch.nn.Module):
    """The projection "lin" to `heads` heads of `size`, each edge's weight the softmax over its
    target's incoming edges of LeakyReLU(0.2) of its source's score plus its target's (taken less
    their largest, as the softmax is usually calculated), the weighted sum of the sources' features,
    the heads side by side, plus "bias"."""

    def __init__(self, inputs, heads, size, edges):
        super().__init__()
        self.heads, self.size = heads, size
        self.lin = torch.nn.Linear(inputs, heads * size, bias=False)
        self.att_src = torch.nn.Parameter(torch.empty(heads, size))
        self.att_dst = torch.nn.Parameter(torch.empty(heads, size))
        torch.nn.init.xavier_uniform_(self.att_src)
        torch.nn.init.xavier_uniform_(self.att_dst)
        self.bias = torch.nn.Parameter(torch.zeros(heads * size))
        keep_edges(self, edges)

    def forward(self, x):
        nodes = x.shape[1]
        h = self.lin(x).reshape(x.shape[0], nodes, self.heads, self.size)
        scores = F.leaky_relu((h * self.att_src).sum(-1).index_select(1, self.sources) + (h * self.att_dst).sum(-1).index_select(1, self.targets), 0.2)
        index = self.targets[None, :, None].expand_as(scores)
        largest = scores.new_full((x.shape[0], nodes, self.heads), -torch.inf).scatter_reduce(1, index, scores, "amax")
        exponentials = (scores - largest.index_select(1, self.targets)).exp()
        sums = torch.zeros_like(largest).index_add(1, self.targets, exponentials)
        weights = exponentials / sums.index_select(1, self.targets)
        messages = h.index_select(1, self.sources) * weights[..., None]
        # In the messages' dtype: under autocast the projection is bfloat16, the weights float32.
        return messages.new_zeros(h.shape).index_add(1, self.targets, messages).reshape(x.shape[0], nodes, -1) + self.bias


class Gat(torch.nn.Module):
    """Two graph attention layers ("conv1": `heads` of `hidden`, ELU; "conv2": one head of the classes)."""

    def __init__(self, options):
        super().__init__()
        edges = edges_of(options)
        self.conv1 = GraphAttention(options["features"], options["heads"], options["hidden"], edges)
        self.conv2 = GraphAttention(options["heads"] * options["hidden"], 1, options["classes"], edges)

    def forward(self, x):
        return self.conv2(F.elu(self.conv1(x)))


def gat(options):
    return Gat(options)
