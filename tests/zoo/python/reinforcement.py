"""DQN's learning for the zoo (zoo.py): a Q-network of torch.nn ("q.layers": Linear, ReLU, Linear,
ReLU, Linear to the actions' values) and its temporal-difference error on transitions (Mnih et al.,
2015), Q(state)[action] - (reward + gamma (1 - done) max Q(next state)), the next state's values
held fixed (detached) as the online network gives them: no target network, so that the error is a
function of the weights alone. Called on the states, the next states and the transitions
(action, reward, done), [batch, 1] of errors, whose Huber loss towards 0 trains it."""

import torch


class TdError(torch.nn.Module):
    def __init__(self, options):
        super().__init__()
        hidden = options["hidden"]
        self.q = torch.nn.Module()
        self.q.layers = torch.nn.Sequential(torch.nn.Linear(options["features"], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, options["actions"]))
        self.gamma = options["gamma"]

    def forward(self, state, next_state, transition):
        action, reward, done = transition[:, 0].long(), transition[:, 1], transition[:, 2]
        chosen = self.q.layers(state).gather(1, action[:, None])[:, 0]
        best = self.q.layers(next_state).detach().max(dim=1).values
        return (chosen - (reward + self.gamma * (1 - done) * best))[:, None]


def td_error(options):
    return TdError(options)


def q_network(options):
    """The Q-network alone, called on states [batch, features]: what an agent's loop asks a step."""
    return TdError(options).q.layers
