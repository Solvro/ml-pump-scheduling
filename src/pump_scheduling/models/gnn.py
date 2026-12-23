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
import torch.nn.functional as F
from torch import Tensor, nn

from pump_scheduling.env import EDGE_FEATURES

FLOW = EDGE_FEATURES.index("flow")
IS_PUMP = EDGE_FEATURES.index("is_pump")
AVAILABLE = EDGE_FEATURES.index("available")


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
    action_mask: Tensor  # na pompę: -1 decyduje polityka, 0 wymuszenie wyłączona, 1 wymuszenie włączona
    num_graphs: int
    # Odwrotności liczności do średnich (liczone raz na wsad, nie w każdej warstwie).
    inv_in_degree: Tensor  # 1 / liczba krawędzi wchodzących do węzła
    inv_graph_nodes: Tensor  # 1 / liczba węzłów grafu
    inv_graph_edges: Tensor  # 1 / liczba krawędzi grafu
    privileged: Tensor | None = None  # (liczba grafów, PRIVILEGED_FEATURES), tylko w treningu, tylko dla krytyka

    @property
    def num_nodes(self) -> int:
        return self.nodes.shape[0]


def batch_graphs(observations: Sequence[Mapping[str, np.ndarray]], device: str | torch.device = "cpu") -> GraphBatch:
    """Skleja obserwacje ``PumpSchedulingEnv`` w ``GraphBatch``. Grafy mogą mieć różne rozmiary."""
    nodes, edges, index, node_graph, edge_graph, pump_edges, pump_graph, masks = [], [], [], [], [], [], [], []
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
        if "action_mask" in obs:
            masks.append(np.asarray(obs["action_mask"], np.float32))
        else:  # obserwacja bez maski: wymuszone jest tylko wyłączenie pomp w awarii
            masks.append(np.where(e[pumps, AVAILABLE] > 0.5, -1.0, 0.0).astype(np.float32))
        node_offset += n.shape[0]
        edge_offset += 2 * m

    def tensor(array: np.ndarray, dtype: torch.dtype) -> Tensor:
        return torch.as_tensor(array, dtype=dtype, device=device)

    def inverse_count(index: np.ndarray, size: int) -> np.ndarray:
        return 1.0 / np.maximum(np.bincount(index, minlength=size), 1)

    edge_index = np.concatenate(index, axis=1)
    node_graph, edge_graph = np.concatenate(node_graph), np.concatenate(edge_graph)
    return GraphBatch(
        nodes=tensor(np.concatenate(nodes), torch.float32),
        edges=tensor(np.concatenate(edges), torch.float32),
        edge_index=tensor(edge_index, torch.long),
        globals=tensor(np.stack([obs["globals"] for obs in observations]), torch.float32),
        node_graph=tensor(node_graph, torch.long),
        edge_graph=tensor(edge_graph, torch.long),
        pump_edges=tensor(np.concatenate(pump_edges), torch.long),
        pump_graph=tensor(np.concatenate(pump_graph), torch.long),
        action_mask=tensor(np.concatenate(masks), torch.float32),
        num_graphs=len(observations),
        inv_in_degree=tensor(inverse_count(edge_index[1], node_offset), torch.float32)[:, None],
        inv_graph_nodes=tensor(inverse_count(node_graph, len(observations)), torch.float32)[:, None],
        inv_graph_edges=tensor(inverse_count(edge_graph, len(observations)), torch.float32)[:, None],
        privileged=(
            tensor(np.stack([obs["privileged"] for obs in observations]), torch.float32)
            if all("privileged" in obs for obs in observations)
            else None
        ),
    )


def scatter_mean(src: Tensor, index: Tensor, inv_count: Tensor) -> Tensor:
    """Średnia ``src`` w grupach ``index``; ``inv_count`` = 1 / liczność grupy, kształt (grupy, 1)."""
    return src.new_zeros(inv_count.shape[0], src.shape[1]).index_add_(0, index, src) * inv_count


def scatter_max(src: Tensor, index: Tensor, size: int) -> Tensor:
    out = src.new_full((size, src.shape[1]), float("-inf"))
    out = out.scatter_reduce(0, index[:, None].expand_as(src), src, reduce="amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


def mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_out))


class GNBlock(nn.Module):
    """Blok Graph Network z resztą i LayerNorm: krawędzie → węzły → wektor globalny.

    ``aggregation``: jak węzeł zbiera krawędzie wchodzące: ``"mean"`` albo ``"mean_max"`` (średnia
    i maksimum, kilka agregatorów jak w PNA, Corso i in. 2020).
    """

    def __init__(self, hidden: int, aggregation: str = "mean"):
        super().__init__()
        if aggregation not in ("mean", "mean_max"):
            raise ValueError("aggregation: mean | mean_max")
        self.aggregation = aggregation
        n_agg = 2 if aggregation == "mean_max" else 1
        self.edge_mlp = mlp(4 * hidden, hidden, hidden)  # krawędź, nadawca, odbiorca, globalny
        self.node_mlp = mlp((2 + n_agg) * hidden, hidden, hidden)  # węzeł, agregaty krawędzi wchodzących, globalny
        self.global_mlp = mlp(4 * hidden, hidden, hidden)  # globalny, średnia i maks. węzłów, średnia krawędzi
        self.edge_norm = nn.LayerNorm(hidden)
        self.node_norm = nn.LayerNorm(hidden)
        self.global_norm = nn.LayerNorm(hidden)

    def forward(self, x: Tensor, e: Tensor, g: Tensor, b: GraphBatch) -> tuple[Tensor, Tensor, Tensor]:
        src, dst = b.edge_index
        h = x.shape[1]
        # Pierwsza warstwa MLP krawędzi na [e, x_nadawcy, x_odbiorcy, g] liczona jako suma rzutów:
        # węzły i wektor globalny rzutujemy przed rozesłaniem na krawędzie. Wynik jak przy sklejeniu
        # wektorów, ale bez tensora 4 × hidden na każdą krawędź (mniej pamięci i szybciej na GPU).
        lin, act, out = self.edge_mlp
        w = lin.weight
        pre = (
            F.linear(e, w[:, :h], lin.bias)
            + F.linear(x, w[:, h : 2 * h]).index_select(0, src)
            + F.linear(x, w[:, 2 * h : 3 * h]).index_select(0, dst)
            + F.linear(g, w[:, 3 * h :]).index_select(0, b.edge_graph)
        )
        e = self.edge_norm(e + out(act(pre)))
        incoming = [scatter_mean(e, dst, b.inv_in_degree)]
        if self.aggregation == "mean_max":
            incoming.append(scatter_max(e, dst, b.num_nodes))
        lin, act, out = self.node_mlp
        k = (1 + len(incoming)) * h
        pre = F.linear(torch.cat([x, *incoming], dim=-1), lin.weight[:, :k], lin.bias)
        pre = pre + F.linear(g, lin.weight[:, k:]).index_select(0, b.node_graph)
        x = self.node_norm(x + out(act(pre)))
        pooled = [
            scatter_mean(x, b.node_graph, b.inv_graph_nodes),
            scatter_max(x, b.node_graph, b.num_graphs),
            scatter_mean(e, b.edge_graph, b.inv_graph_edges),
        ]
        g = self.global_norm(g + self.global_mlp(torch.cat([g, *pooled], dim=-1)))
        return x, e, g


class GraphEncoder(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, global_dim: int, hidden: int, layers: int, aggregation: str = "mean"):
        super().__init__()
        self.node_in = nn.Sequential(mlp(node_dim, hidden, hidden), nn.LayerNorm(hidden))
        self.edge_in = nn.Sequential(mlp(edge_dim + 1, hidden, hidden), nn.LayerNorm(hidden))  # +1: reverse
        self.global_dim = global_dim
        self.global_in = nn.Sequential(mlp(global_dim, hidden, hidden), nn.LayerNorm(hidden))
        self.blocks = nn.ModuleList(GNBlock(hidden, aggregation) for _ in range(layers))

    def forward(self, b: GraphBatch) -> tuple[Tensor, Tensor, Tensor]:
        # Cechy globalne dopisywano na końcu listy: model z mniejszym global_dim bierze ich początek.
        x, e, g = self.node_in(b.nodes), self.edge_in(b.edges), self.global_in(b.globals[:, : self.global_dim])
        for block in self.blocks:
            x, e, g = block(x, e, g, b)
        return x, e, g


class GNNActorCritic(nn.Module):
    """Aktor-krytyk dla akcji on/off: niezależny rozkład Bernoulliego dla każdej pompy.

    ``share_encoder=False`` (domyślnie) daje osobne enkodery aktora i krytyka. W NerveNet
    (Wang i in., 2018) wspólne wagi polityki i funkcji wartości pogarszały PPO.

    ``privileged_dim`` > 0: krytyk dostaje dodatkowo wektor ``PRIVILEGED_FEATURES`` (prawdziwy popyt,
    przyszłe zdarzenia), którego aktor nie widzi (asymetryczny aktor-krytyk). Poza treningiem
    wektora nie ma i krytyk dostaje zera; aktora to nie dotyczy.
    ``cost_critic``: druga głowa wartości dla kosztu naruszeń (osobno od energii), do PPO-Lagrangian
    z przewagą A_energia − λ·A_naruszenia.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        global_dim: int,
        hidden: int = 64,
        layers: int = 4,
        share_encoder: bool = False,
        aggregation: str = "mean",
        privileged_dim: int = 0,
        cost_critic: bool = False,
    ):
        super().__init__()
        self.config = dict(
            node_dim=node_dim, edge_dim=edge_dim, global_dim=global_dim,
            hidden=hidden, layers=layers, share_encoder=share_encoder, aggregation=aggregation,
            privileged_dim=privileged_dim, cost_critic=cost_critic,
        )  # fmt: skip
        self.privileged_dim = int(privileged_dim)
        self.n_values = 2 if cost_critic else 1
        self.actor_encoder = GraphEncoder(node_dim, edge_dim, global_dim, hidden, layers, aggregation)
        self.critic_encoder = (
            self.actor_encoder
            if share_encoder
            else GraphEncoder(node_dim, edge_dim, global_dim, hidden, layers, aggregation)
        )
        self.pump_head = mlp(4 * hidden, hidden, 1)  # krawędź pompy, jej dwa węzły, globalny
        # globalny, średnia i maks. węzłów (+ informacja uprzywilejowana); wyjście: energia (+ naruszenia)
        self.value_head = mlp(3 * hidden + self.privileged_dim, hidden, self.n_values)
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

    def values(self, b: GraphBatch) -> Tensor:
        """Wartości na graf, kształt (grafy, n_values): kolumna 0 energia, 1 naruszenia (``cost_critic``)."""
        x, _, g = self.critic_encoder(b)
        inputs = [g, scatter_mean(x, b.node_graph, b.inv_graph_nodes), scatter_max(x, b.node_graph, b.num_graphs)]
        if self.privileged_dim:
            privileged = b.privileged if b.privileged is not None else g.new_zeros(b.num_graphs, self.privileged_dim)
            inputs.append(privileged)
        return self.value_head(torch.cat(inputs, dim=-1))

    def value(self, b: GraphBatch) -> Tensor:
        """Wartość głowy energii (jedynej, gdy nie ma ``cost_critic``)."""
        return self.values(b)[:, 0]

    def act(self, b: GraphBatch, deterministic: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Zwraca akcje pomp (0/1, płasko po wszystkich grafach), log-prawdop. i wartości na graf (``values``).

        Pompa z wymuszonym stanem (``action_mask``, np. awaria)
        dostaje ten stan i nie wchodzi do log-prawdop.: środowisko i tak go wymusi, więc losowanie
        byłoby tylko szumem w gradiencie.
        """
        dist = torch.distributions.Bernoulli(logits=self.logits(b), validate_args=False)  # walidacja synchronizuje GPU
        free = (b.action_mask < -0.5).float()
        actions = (dist.probs > 0.5).float() if deterministic else dist.sample()
        actions = free * actions + (1.0 - free) * (b.action_mask > 0.5).float()
        logprob = self._per_graph(dist.log_prob(actions) * free, b)
        return actions, logprob, self.values(b)

    def evaluate(self, b: GraphBatch, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Log-prawdop. i entropia rozkładu łącznego na graf (suma po pompach bez wymuszenia) oraz wartości."""
        dist = torch.distributions.Bernoulli(logits=self.logits(b), validate_args=False)
        free = (b.action_mask < -0.5).float()
        logprob = self._per_graph(dist.log_prob(actions) * free, b)
        return logprob, self._per_graph(dist.entropy() * free, b), self.values(b)

    def probs(self, b: GraphBatch) -> Tensor:
        """Prawdopodobieństwo włączenia każdej pompy z uwzględnieniem wymuszeń (kolejność jak ``b.pump_edges``)."""
        p = torch.sigmoid(self.logits(b))
        free = b.action_mask < -0.5
        return torch.where(free, p, (b.action_mask > 0.5).to(p.dtype))

    @staticmethod
    def _per_graph(per_pump: Tensor, b: GraphBatch) -> Tensor:
        return per_pump.new_zeros(b.num_graphs).index_add_(0, b.pump_graph, per_pump)
