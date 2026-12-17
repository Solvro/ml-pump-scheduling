"""Polityka GNN aktor-krytyk na grafie sieci wodociągowej (opis: docs/models/gnn_ppo.md).

Obserwacja środowiska to graf: cechy węzłów, krawędzi (rury, pompy, zawory) i wektor globalny.
Enkoder to stos bloków Graph Network (Battaglia i in., 2018): w każdym bloku aktualizujemy
krawędzie, potem węzły, potem wektor globalny. Wektor globalny łączy całą sieć w każdej warstwie,
więc informacja o odległym zbiorniku dociera do pompy bez kilkudziesięciu warstw.

Aktor: jedna głowica ze wspólnymi wagami dla każdej pompy (logit włączenia z cech krawędzi pompy,
jej dwóch węzłów i wektora globalnego), więc model działa przy dowolnej liczbie pomp.
Krytyk: wartość stanu z wektora globalnego i poolingu po węzłach.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from pump_scheduling.env import EDGE_FEATURES

FLOW = EDGE_FEATURES.index("flow")
IS_PUMP = EDGE_FEATURES.index("is_pump")


@dataclass
class GraphBatch:
    """Kilka grafów (np. obserwacje z wielu środowisk) sklejonych w jeden graf rozłączny.

    Każde połączenie z pliku .inp daje dwie krawędzie skierowane: zgodną z kierunkiem z .inp
    i odwrotną (przepływ ze zmienionym znakiem, dodatkowa cecha ``reverse`` = 1).
    """

    nodes: Tensor  # (suma węzłów, cechy)
    edges: Tensor  # (2 × suma połączeń, cechy + 1)
    edge_index: Tensor  # (2, 2 × suma połączeń): nadawca, odbiorca
    globals: Tensor  # (liczba grafów, cechy)
    node_graph: Tensor  # numer grafu każdego węzła
    edge_graph: Tensor  # numer grafu każdej krawędzi
    pump_edges: Tensor  # indeksy krawędzi pomp (w kierunku z .inp), w kolejności env.pump_ids
    pump_graph: Tensor  # numer grafu każdej pompy
    num_graphs: int

    @property
    def num_nodes(self) -> int:
        return self.nodes.shape[0]


def batch_graphs(observations: Sequence[Mapping[str, np.ndarray]], device: str | torch.device = "cpu") -> GraphBatch:
    """Skleja obserwacje ``PumpSchedulingEnv`` w ``GraphBatch``. Grafy mogą mieć różne rozmiary."""
    nodes, edges, index, node_graph, edge_graph, pump_edges, pump_graph = [], [], [], [], [], [], []
    node_offset = edge_offset = 0
    for g, obs in enumerate(observations):
        n, e, ei = obs["nodes"], obs["edges"], obs["edge_index"]
        m = e.shape[0]
        fwd = np.concatenate([e, np.zeros((m, 1), np.float32)], axis=1)
        rev = fwd.copy()
        rev[:, FLOW] *= -1.0
        rev[:, -1] = 1.0
        nodes.append(n)
        edges += [fwd, rev]
        index += [ei + node_offset, ei[::-1] + node_offset]
        node_graph.append(np.full(n.shape[0], g))
        edge_graph.append(np.full(2 * m, g))
        pumps = np.flatnonzero(e[:, IS_PUMP] > 0.5)
        pump_edges.append(pumps + edge_offset)
        pump_graph.append(np.full(len(pumps), g))
        node_offset += n.shape[0]
        edge_offset += 2 * m

    def tensor(array: np.ndarray, dtype: torch.dtype) -> Tensor:
        return torch.as_tensor(array, dtype=dtype, device=device)

    return GraphBatch(
        nodes=tensor(np.concatenate(nodes), torch.float32),
        edges=tensor(np.concatenate(edges), torch.float32),
        edge_index=tensor(np.concatenate(index, axis=1), torch.long),
        globals=tensor(np.stack([obs["globals"] for obs in observations]), torch.float32),
        node_graph=tensor(np.concatenate(node_graph), torch.long),
        edge_graph=tensor(np.concatenate(edge_graph), torch.long),
        pump_edges=tensor(np.concatenate(pump_edges), torch.long),
        pump_graph=tensor(np.concatenate(pump_graph), torch.long),
        num_graphs=len(observations),
    )


def scatter_mean(src: Tensor, index: Tensor, size: int) -> Tensor:
    out = src.new_zeros(size, src.shape[1]).index_add_(0, index, src)
    count = src.new_zeros(size).index_add_(0, index, src.new_ones(index.shape[0])).clamp_(min=1.0)
    return out / count[:, None]


def scatter_max(src: Tensor, index: Tensor, size: int) -> Tensor:
    out = src.new_full((size, src.shape[1]), float("-inf"))
    out = out.scatter_reduce(0, index[:, None].expand_as(src), src, reduce="amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


def mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_out))


class GNBlock(nn.Module):
    """Blok Graph Network z resztą i LayerNorm: krawędzie → węzły → wektor globalny."""

    def __init__(self, hidden: int):
        super().__init__()
        self.edge_mlp = mlp(4 * hidden, hidden, hidden)  # krawędź, nadawca, odbiorca, globalny
        self.node_mlp = mlp(3 * hidden, hidden, hidden)  # węzeł, średnia z krawędzi wchodzących, globalny
        self.global_mlp = mlp(4 * hidden, hidden, hidden)  # globalny, średnia i maks. węzłów, średnia krawędzi
        self.edge_norm = nn.LayerNorm(hidden)
        self.node_norm = nn.LayerNorm(hidden)
        self.global_norm = nn.LayerNorm(hidden)

    def forward(self, x: Tensor, e: Tensor, g: Tensor, b: GraphBatch) -> tuple[Tensor, Tensor, Tensor]:
        src, dst = b.edge_index
        e = self.edge_norm(e + self.edge_mlp(torch.cat([e, x[src], x[dst], g[b.edge_graph]], dim=-1)))
        incoming = scatter_mean(e, dst, b.num_nodes)
        x = self.node_norm(x + self.node_mlp(torch.cat([x, incoming, g[b.node_graph]], dim=-1)))
        pooled = [
            scatter_mean(x, b.node_graph, b.num_graphs),
            scatter_max(x, b.node_graph, b.num_graphs),
            scatter_mean(e, b.edge_graph, b.num_graphs),
        ]
        g = self.global_norm(g + self.global_mlp(torch.cat([g, *pooled], dim=-1)))
        return x, e, g


class GraphEncoder(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, global_dim: int, hidden: int, layers: int):
        super().__init__()
        self.node_in = nn.Sequential(mlp(node_dim, hidden, hidden), nn.LayerNorm(hidden))
        self.edge_in = nn.Sequential(mlp(edge_dim + 1, hidden, hidden), nn.LayerNorm(hidden))  # +1: reverse
        self.global_in = nn.Sequential(mlp(global_dim, hidden, hidden), nn.LayerNorm(hidden))
        self.blocks = nn.ModuleList(GNBlock(hidden) for _ in range(layers))

    def forward(self, b: GraphBatch) -> tuple[Tensor, Tensor, Tensor]:
        x, e, g = self.node_in(b.nodes), self.edge_in(b.edges), self.global_in(b.globals)
        for block in self.blocks:
            x, e, g = block(x, e, g, b)
        return x, e, g


class GNNActorCritic(nn.Module):
    """Aktor-krytyk dla akcji on/off: niezależny rozkład Bernoulliego dla każdej pompy.

    ``share_encoder=False`` (domyślnie) daje osobne enkodery aktora i krytyka. W NerveNet
    (Wang i in., 2018) wspólne wagi polityki i funkcji wartości pogarszały PPO.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        global_dim: int,
        hidden: int = 64,
        layers: int = 4,
        share_encoder: bool = False,
    ):
        super().__init__()
        self.config = dict(
            node_dim=node_dim, edge_dim=edge_dim, global_dim=global_dim,
            hidden=hidden, layers=layers, share_encoder=share_encoder,
        )  # fmt: skip
        self.actor_encoder = GraphEncoder(node_dim, edge_dim, global_dim, hidden, layers)
        self.critic_encoder = (
            self.actor_encoder if share_encoder else GraphEncoder(node_dim, edge_dim, global_dim, hidden, layers)
        )
        self.pump_head = mlp(4 * hidden, hidden, 1)  # krawędź pompy, jej dwa węzły, globalny
        self.value_head = mlp(3 * hidden, hidden, 1)  # globalny, średnia i maks. węzłów
        # Jak w implementacjach PPO: start z polityką bliską losowej (p ≈ 0,5) i małą wartością.
        nn.init.orthogonal_(self.pump_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.pump_head[-1].bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)

    def logits(self, b: GraphBatch) -> Tensor:
        """Logit włączenia każdej pompy, kolejność jak ``b.pump_edges``."""
        x, e, g = self.actor_encoder(b)
        src, dst = b.edge_index[:, b.pump_edges]
        features = torch.cat([e[b.pump_edges], x[src], x[dst], g[b.pump_graph]], dim=-1)
        return self.pump_head(features).squeeze(-1)

    def value(self, b: GraphBatch) -> Tensor:
        x, _, g = self.critic_encoder(b)
        pooled = [scatter_mean(x, b.node_graph, b.num_graphs), scatter_max(x, b.node_graph, b.num_graphs)]
        return self.value_head(torch.cat([g, *pooled], dim=-1)).squeeze(-1)

    def act(self, b: GraphBatch, deterministic: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Zwraca akcje pomp (0/1, płasko po wszystkich grafach), log-prawdop. i wartość na graf."""
        dist = torch.distributions.Bernoulli(logits=self.logits(b))
        actions = (dist.probs > 0.5).float() if deterministic else dist.sample()
        logprob = self._per_graph(dist.log_prob(actions), b)
        return actions, logprob, self.value(b)

    def evaluate(self, b: GraphBatch, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Log-prawdop. i entropia rozkładu łącznego na graf (suma po pompach) oraz wartość."""
        dist = torch.distributions.Bernoulli(logits=self.logits(b))
        return self._per_graph(dist.log_prob(actions), b), self._per_graph(dist.entropy(), b), self.value(b)

    @staticmethod
    def _per_graph(per_pump: Tensor, b: GraphBatch) -> Tensor:
        return per_pump.new_zeros(b.num_graphs).index_add_(0, b.pump_graph, per_pump)
