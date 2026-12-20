"""Networks of tables and ratings for the zoo (zoo.py), written in torch.nn as they are usually
built: an MLP of a table, each categorical column through an embedding of its own ("embeddings.<i>")
joined with the numbers, through Linear layers with ReLU ("layers.0", "layers.2") to the classes'
scores ("head"); and a two-tower recommender, a user's embedding ("users") and an item's ("items"),
each through a tower of its own (Linear, ReLU, Linear: "user_tower.0", ".2"; "item_tower.0", ".2"),
their dot product the rating's guess. Inputs: the numbers [batch, numbers] and each category
[batch, 1]; or the user [batch, 1] and the item [batch, 1], numbered from 0."""

import torch


class TableMlp(torch.nn.Module):
    def __init__(self, options):
        super().__init__()
        size, hidden = options["size"], options["hidden"]
        self.embeddings = torch.nn.ModuleList(torch.nn.Embedding(count, size) for count in options["vocabularies"])
        width = options["numbers"] + size * len(options["vocabularies"])
        self.layers = torch.nn.Sequential(torch.nn.Linear(width, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden), torch.nn.ReLU())
        self.head = torch.nn.Linear(hidden, options["classes"])

    def forward(self, numbers, *categories):
        parts = [numbers] + [embedding(category[:, 0].long()) for embedding, category in zip(self.embeddings, categories)]
        return self.head(self.layers(torch.cat(parts, dim=1)))


def table_mlp(options):
    return TableMlp(options)


class TwoTower(torch.nn.Module):
    def __init__(self, options):
        super().__init__()
        size, hidden, out = options["size"], options["hidden"], options["out"]
        self.users = torch.nn.Embedding(options["users"], size)
        self.items = torch.nn.Embedding(options["items"], size)
        tower = lambda: torch.nn.Sequential(torch.nn.Linear(size, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, out))
        self.user_tower = tower()
        self.item_tower = tower()

    def forward(self, users, items):
        user = self.user_tower(self.users(users[:, 0].long()))
        item = self.item_tower(self.items(items[:, 0].long()))
        return (user * item).sum(dim=-1, keepdim=True)


def two_tower(options):
    return TwoTower(options)
