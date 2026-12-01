"""
Unified PPO-COT — supports "full" and "no_vote" grouping modes.

  "full"    : top head samples K; K groups → serial-chain subgroups;
              per-node Bernoulli then MAJORITY VOTE over the subgroup's
              samples, one action executed for all nodes in the subgroup.

  "no_vote" : identical hierarchy and identical per-subgroup execution,
              but the aggregation step is removed — a SINGLE Bernoulli
              sample (the first node's) is taken and executed for all
              nodes in the subgroup.

In both modes:
  - one executed action per subgroup (same invariant)
  - one Decision row per subgroup
  - same reward formula: -attributed_latency / (D * 1) per subgroup
  - same GAE estimator class (single-step here, N-step in full)

The ablation isolates: does averaging N Bernoulli samples via majority
vote beat committing a single sampled action?
"""

import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical

from profiling.profiling_class import ProfilingData
from simulator.simulator import CloudEdgeSimulator


def get_k_values(B: int, L: int, phi: int) -> List[int]:
    B, L, phi = int(B), int(L), int(phi)
    if phi <= B:
        raise ValueError("phi must be greater than B")
    upper = L // 2
    valid = [k for k in range(phi, upper + 1, phi)]
    if not valid:
        raise ValueError(f"No valid K values for B={B}, L={L}, phi={phi}")
    return valid


@dataclass
class Decision:
    features: np.ndarray
    kind: str
    action: int
    old_logp: float
    value: float = 0.0
    reward: float = 0.0
    group: int = -1
    subgroup: int = -1
    advantage: float = 0.0
    target_return: float = 0.0


@dataclass
class EpisodePlan:
    mode: str
    k: int = -1
    whole_action: int = -1
    groups: List[List[List[Tuple[int, int]]]] = field(default_factory=list)
    group_layer_ranges: List[Tuple[int, int]] = field(default_factory=list)


class UnifiedActorCritic(nn.Module):
    def __init__(self, feature_dim: int, n_k: int, hidden: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.top_policy    = nn.Linear(hidden, 2 + n_k)
        self.binary_policy = nn.Linear(hidden, 1)
        self.top_value     = nn.Linear(hidden, 1)
        self.binary_value  = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.encoder(x)
        return (
            self.top_policy(h),
            self.binary_policy(h).squeeze(-1),
            self.top_value(h).squeeze(-1),
            self.binary_value(h).squeeze(-1),
        )


class UnifiedPPOCOT:
    def __init__(
        self,
        profiling: ProfilingData,
        simulator: CloudEdgeSimulator,
        k_choices: Optional[List[int]] = None,
        total_pipelines: int = 1,
        grouping_mode: str = "full",          # "full" | "no_vote"
        learning_rate: float = 3e-4,
        clip_eps: float = 0.2,
        epochs: int = 4,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        reward_divisor: float = 10.0,
        hidden: int = 128,
        max_grad_norm: float = 0.5,
        k_loss_weight: float = 5.0,
        offload_loss_weight: float = 1.0,
        max_subgroup_size: Optional[int] = None,
        bw_max: float = 12.0,
        cont_max: float = 45.0,
        seed: int = 42,
    ):
        if grouping_mode not in ("full", "no_vote"):
            raise ValueError(f"Unsupported grouping_mode: {grouping_mode}")
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.grouping_mode = grouping_mode
        self.profiling = profiling
        self.simulator = simulator
        self.n_layers  = len(profiling.layers)
        self.max_nodes = profiling.get_max_nodes()
        self.bw_max    = float(bw_max)
        self.cont_max  = float(cont_max)
        self.reward_divisor     = float(reward_divisor)
        self.gamma              = float(gamma)
        self.gae_lambda         = float(gae_lambda)
        self.clip_eps           = float(clip_eps)
        self.epochs             = int(epochs)
        self.value_coef         = float(value_coef)
        self.entropy_coef       = float(entropy_coef)
        self.max_grad_norm      = float(max_grad_norm)
        self.k_loss_weight      = float(k_loss_weight)
        self.offload_loss_weight = float(offload_loss_weight)
        self.max_subgroup_size  = max_subgroup_size

        if k_choices is None:
            k_choices = get_k_values(
                B=3 * total_pipelines,
                L=self.n_layers * total_pipelines,
                phi=5 * total_pipelines,
            )
        self.k_choices = list(k_choices)
        if not self.k_choices or any(k < 1 for k in self.k_choices):
            raise ValueError("k_choices must be nonempty positive ints")
        self.k_max = max(self.k_choices)
        self.n_k   = len(self.k_choices)

        self.max_segment_classes = self._compute_max_segment_class()
        self.feature_dim = 10 + self.max_segment_classes + self.max_nodes

        self.net = UnifiedActorCritic(self.feature_dim, self.n_k, hidden)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)

        self.buffer: List[Decision] = []
        self.trajectory: List[Decision] = []
        self.prev_subgroup_action: Optional[int] = None
        self._current_plan: Optional[EpisodePlan] = None
        self._eval_mode: bool = False

        self.total_episodes = 0
        self.best_episode_latency_ms = float("inf")
        self.current_episode_latency_ms = 0.0
        self.last_episode_plan: Optional[EpisodePlan] = None

    def _compute_max_segment_class(self) -> int:
        if not self.profiling.model_boundary_layers:
            return 1
        max_seg = 0
        for entry in self.profiling.model_boundary_layers:
            segs = entry[2] if len(entry) >= 3 else ()
            for s in segs:
                max_seg = max(max_seg, int(s))
        return max_seg + 1

    def _model_idx(self, layer: int, node: int) -> int:
        mb = self.profiling.model_boundary_layers
        if not mb or len(mb[0]) < 4:
            return 0
        for start, end, _segments, models in mb:
            if start <= layer <= end:
                return models[node] if node < len(models) else (models[0] if models else 0)
        return 0

    def _featurize(
        self, state,
        *,
        is_top: bool,
        k: int = 0, g_id: int = 0, n_groups: int = 1,
        s_id: int = 0, n_subgroups: int = 1,
        layer: int = 0, position_in_group: float = 0.0,
    ) -> np.ndarray:
        bw   = float(state[0])
        cont = float(state[1])
        segment = state[2] if len(state) > 2 else ()
        prev    = state[3] if len(state) > 3 else None

        bw_norm    = bw / max(self.bw_max, 1e-6)
        cont_norm  = cont / max(self.cont_max, 1e-6)
        layer_norm = layer / max(self.n_layers - 1, 1)
        k_norm     = k / max(self.k_max, 1)
        g_norm     = g_id / max(n_groups - 1, 1) if n_groups > 1 else 0.0
        s_norm     = s_id / max(n_subgroups - 1, 1) if n_subgroups > 1 else 0.0

        prev_arr  = np.zeros(self.max_nodes, dtype=np.float32)
        prev_len  = 0.0
        prev_mean = 0.5
        if prev is not None:
            pl = list(prev)[: self.max_nodes]
            if pl:
                prev_arr[: len(pl)] = np.array(pl, dtype=np.float32)
                prev_len  = len(pl) / max(self.max_nodes, 1)
                prev_mean = float(np.mean(pl))

        is_top_flag = 1.0 if is_top else 0.0

        seg_arr = np.zeros(self.max_segment_classes, dtype=np.float32)
        if segment:
            for s in segment:
                si = int(s)
                if 0 <= si < self.max_segment_classes:
                    seg_arr[si] = 1.0

        base = np.array([
            bw_norm, cont_norm, layer_norm, position_in_group,
            k_norm, g_norm, s_norm,
            prev_len, prev_mean, is_top_flag,
        ], dtype=np.float32)
        return np.concatenate([base, seg_arr, prev_arr])

    def featurize_top(self, state) -> np.ndarray:
        return self._featurize(state, is_top=True, layer=0, position_in_group=0.0)

    def featurize_subgroup(
        self, state,
        *, k, g_id, n_groups, s_id, n_subgroups,
        layer, group_start, group_end,
    ) -> np.ndarray:
        pos = (layer - group_start) / max(group_end - group_start + 1, 1)
        return self._featurize(
            state, is_top=False,
            k=k, g_id=g_id, n_groups=n_groups,
            s_id=s_id, n_subgroups=n_subgroups,
            layer=layer, position_in_group=pos,
        )

    def _partition_into_k_groups(self, k: int):
        L = self.n_layers
        base, rem = divmod(L, k)
        sizes = [base + (1 if i < rem else 0) for i in range(k)]
        groups, ranges, start = [], [], 0
        for size in sizes:
            end = start + size - 1
            layer_block = list(range(start, start + size))
            groups.append(self._form_subgroups(layer_block))
            ranges.append((start, end))
            start += size
        return groups, ranges

    def _form_subgroups(self, layer_block: List[int]) -> List[List[Tuple[int, int]]]:
        if not layer_block:
            return []
        nodes = [(l, n) for l in layer_block
                            for n in range(self.profiling.get_num_nodes(l))]
        node_set = set(nodes)
        deps = self.profiling.dependencies or {}

        parents_in  = {v: set() for v in nodes}
        children_in = {v: set() for v in nodes}
        for v in nodes:
            for p in deps.get(v, []):
                if p in node_set:
                    parents_in[v].add(p)
                    children_in[p].add(v)

        if all(not s for s in children_in.values()):
            return [[v] for v in nodes]

        parent = {v: v for v in nodes}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for v in nodes:
            if len(children_in[v]) == 1:
                child = next(iter(children_in[v]))
                if len(parents_in[child]) == 1:
                    union(v, child)

        buckets: Dict[tuple, list] = {}
        for v in nodes:
            buckets.setdefault(find(v), []).append(v)
        chains = sorted(buckets.values(), key=lambda s: min(s))

        if self.max_subgroup_size is not None:
            sliced = []
            for chain in chains:
                for i in range(0, len(chain), self.max_subgroup_size):
                    sliced.append(chain[i:i + self.max_subgroup_size])
            chains = sliced
        return chains

    def start_episode(self, state) -> EpisodePlan:
        self.simulator.reset_layer_count()
        self.simulator.reset_episode_time()

        self.trajectory = []
        self.prev_subgroup_action = None
        self.current_episode_latency_ms = 0.0

        feat = self.featurize_top(state)
        x = torch.as_tensor(feat).unsqueeze(0)
        top_logits, _, v_top, _ = self.net(x)
        dist = Categorical(logits=top_logits.squeeze(0))
        if self._eval_mode:
            a = int(torch.argmax(top_logits).item())
        else:
            a = int(dist.sample().item())
        logp = float(dist.log_prob(torch.tensor(a)))
        self.trajectory.append(Decision(
            features=feat, kind="top", action=a,
            old_logp=logp, value=float(v_top.item()),
        ))

        if a == 0:
            plan = EpisodePlan(mode="whole_edge", whole_action=0)
        elif a == 1:
            plan = EpisodePlan(mode="whole_cloud", whole_action=1)
        else:
            k = self.k_choices[a - 2]
            groups, ranges = self._partition_into_k_groups(k)
            plan = EpisodePlan(mode="partitioned", k=k, groups=groups,
                               group_layer_ranges=ranges)
        self._current_plan = plan
        self.last_episode_plan = plan
        return plan

    def choose_subgroup_action(
        self, state,
        *, g_id, n_groups, s_id, n_subgroups,
        group_start, group_end, layer,
    ) -> Tuple[Dict[Tuple[int, int], int], List[Decision]]:
        """
        Sample and commit ONE action for this subgroup.

        full    : sample every node, majority vote → one committed action.
        no_vote : sample ONCE (the first node's sample) → committed action.

        In both modes:
          - exactly one Decision row is appended per subgroup
          - the returned dict assigns the SAME committed action to every node
        """
        plan = self._current_plan
        subgroup = plan.groups[g_id][s_id]

        feat = self.featurize_subgroup(
            state,
            k=plan.k, g_id=g_id, n_groups=n_groups,
            s_id=s_id, n_subgroups=n_subgroups,
            layer=layer, group_start=group_start, group_end=group_end,
        )
        x = torch.as_tensor(feat).unsqueeze(0)

        if self.grouping_mode == "full":
            # --- Majority vote over |subgroup| samples ---
            votes = []
            last_logit = None
            last_v_bin  = None
            for _ in subgroup:
                _, logit, _, v_bin = self.net(x)
                last_logit = logit
                last_v_bin = v_bin
                dist = Bernoulli(logits=logit.squeeze(0))
                if self._eval_mode:
                    a = int((logit.squeeze(0) > 0).long().item())
                else:
                    a = int(dist.sample().item())
                votes.append(a)

            n0, n1 = votes.count(0), votes.count(1)
            if n0 == n1:
                final = (self.prev_subgroup_action
                         if self.prev_subgroup_action is not None else 0)
            else:
                final = 0 if n0 > n1 else 1
            self.prev_subgroup_action = final

            # Record ONE decision row per subgroup, with the committed
            # action.  Log-prob / value are from the shared policy/value.
            dist = Bernoulli(logits=last_logit.squeeze(0))
            lp = float(dist.log_prob(torch.tensor(float(final))))
            decisions = [Decision(
                features=feat, kind="binary", action=final,
                old_logp=lp, value=float(last_v_bin.item()),
                group=g_id, subgroup=s_id,
            )]
        else:
            # --- no_vote: single sample is the committed action ---
            _, logit, _, v_bin = self.net(x)
            dist = Bernoulli(logits=logit.squeeze(0))
            if self._eval_mode:
                final = int((logit.squeeze(0) > 0).long().item())
            else:
                final = int(dist.sample().item())
            lp = float(dist.log_prob(torch.tensor(float(final))))
            self.prev_subgroup_action = final

            decisions = [Decision(
                features=feat, kind="binary", action=final,
                old_logp=lp, value=float(v_bin.item()),
                group=g_id, subgroup=s_id,
            )]

        node_actions = {node: final for node in subgroup}
        self.trajectory.extend(decisions)
        return node_actions, decisions

    def record_subgroup_latency(self, latency_s: float, decisions: List[Decision]):
        if not decisions:
            return
        per_node = latency_s / (self.reward_divisor * len(decisions))
        for d in decisions:
            d.reward += -per_node

    def finish_episode(self, total_latency_s: float):
        if not self.trajectory or self.trajectory[0].kind != "top":
            raise RuntimeError("trajectory must start with a 'top' decision")

        top = self.trajectory[0]
        top.reward        = -total_latency_s / self.reward_divisor
        top.advantage     = top.reward - top.value
        top.target_return = top.reward

        by_group: Dict[int, List[Decision]] = {}
        for d in self.trajectory[1:]:
            if d.kind == "binary":
                by_group.setdefault(d.group, []).append(d)
        for decs in by_group.values():
            self._gae_within_group(decs)

        self.buffer.extend(self.trajectory)
        self.trajectory = []
        self._current_plan = None

        self.current_episode_latency_ms = total_latency_s * 1000.0
        self.total_episodes += 1
        if self.current_episode_latency_ms < self.best_episode_latency_ms:
            self.best_episode_latency_ms = self.current_episode_latency_ms

    def _gae_within_group(self, decs: List[Decision]):
        T = len(decs)
        if T == 0:
            return
        values  = [d.value  for d in decs]
        rewards = [d.reward for d in decs]
        adv, last = [0.0] * T, 0.0
        for t in reversed(range(T)):
            nonterm = 0.0 if t == T - 1 else 1.0
            next_v  = 0.0 if t == T - 1 else values[t + 1]
            delta   = rewards[t] + self.gamma * next_v * nonterm - values[t]
            last    = delta + self.gamma * self.gae_lambda * nonterm * last
            adv[t]  = last
        for t, d in enumerate(decs):
            d.advantage     = adv[t]
            d.target_return = adv[t] + values[t]

    def update(self):
        if not self.buffer:
            return
        feats   = torch.stack([torch.as_tensor(d.features, dtype=torch.float32)
                               for d in self.buffer])
        actions = torch.tensor([d.action    for d in self.buffer], dtype=torch.long)
        old_lp  = torch.tensor([d.old_logp  for d in self.buffer], dtype=torch.float32)
        adv     = torch.tensor([d.advantage for d in self.buffer], dtype=torch.float32)
        ret     = torch.tensor([d.target_return for d in self.buffer], dtype=torch.float32)
        is_top  = torch.tensor([d.kind == "top" for d in self.buffer], dtype=torch.bool)
        is_bin  = ~is_top

        for mask in (is_top, is_bin):
            if mask.any():
                a = adv[mask]
                adv[mask] = (a - a.mean()) / (a.std() + 1e-8)

        for _ in range(self.epochs):
            top_logits, bin_logit, v_top, v_bin = self.net(feats)

            if is_top.any():
                dt     = Categorical(logits=top_logits[is_top])
                lp_new = dt.log_prob(actions[is_top])
                r      = (lp_new - old_lp[is_top]).exp()
                surr   = torch.min(r * adv[is_top],
                                   r.clamp(1 - self.clip_eps, 1 + self.clip_eps) * adv[is_top])
                pol_top = -surr.mean()
                val_top = ((v_top[is_top] - ret[is_top]) ** 2).mean()
                ent_top = dt.entropy().mean()
            else:
                z = torch.tensor(0.0)
                pol_top = val_top = ent_top = z

            if is_bin.any():
                db     = Bernoulli(logits=bin_logit[is_bin])
                lp_new = db.log_prob(actions[is_bin].float())
                r      = (lp_new - old_lp[is_bin]).exp()
                surr   = torch.min(r * adv[is_bin],
                                   r.clamp(1 - self.clip_eps, 1 + self.clip_eps) * adv[is_bin])
                pol_bin = -surr.mean()
                val_bin = ((v_bin[is_bin] - ret[is_bin]) ** 2).mean()
                ent_bin = db.entropy().mean()
            else:
                z = torch.tensor(0.0)
                pol_bin = val_bin = ent_bin = z

            loss = (
                  self.k_loss_weight * (pol_top + self.value_coef * val_top
                                        - self.entropy_coef * ent_top)
                + self.offload_loss_weight * (pol_bin + self.value_coef * val_bin
                                              - self.entropy_coef * ent_bin)
            )
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
            self.optimizer.step()

        self.buffer.clear()

    def set_eval_mode(self, flag: bool):
        self._eval_mode = bool(flag)

    def save(self, file: str = "unified_ppo_cot.pt"):
        torch.save({
            "net":       self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "meta": {
                "total_episodes": self.total_episodes,
                "best_latency_ms": self.best_episode_latency_ms,
                "feature_dim": self.feature_dim,
                "n_k": self.n_k,
                "k_choices": self.k_choices,
                "grouping_mode": self.grouping_mode,
            },
        }, file)
        print(f"[UnifiedPPOCOT:{self.grouping_mode}] Saved to {file}")

    def load(self, file: str = "unified_ppo_cot.pt") -> bool:
        if not os.path.exists(file):
            print(f"[UnifiedPPOCOT:{self.grouping_mode}] No checkpoint at {file} — starting fresh.")
            return False
        ckpt = torch.load(file, map_location="cpu")
        saved_dim  = ckpt["meta"]["feature_dim"]
        saved_k    = ckpt["meta"]["n_k"]
        saved_mode = ckpt["meta"].get("grouping_mode", "full")
        if saved_dim != self.feature_dim or saved_k != self.n_k:
            print(f"[UnifiedPPOCOT:{self.grouping_mode}] WARN: shape mismatch. "
                  f"Starting fresh.")
            return False
        if saved_mode != self.grouping_mode:
            print(f"[UnifiedPPOCOT:{self.grouping_mode}] WARN: checkpoint mode "
                  f"'{saved_mode}' != '{self.grouping_mode}'. Starting fresh.")
            return False
        self.net.load_state_dict(ckpt["net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.total_episodes          = ckpt["meta"]["total_episodes"]
        self.best_episode_latency_ms = ckpt["meta"]["best_latency_ms"]
        print(f"[UnifiedPPOCOT:{self.grouping_mode}] Loaded {file} "
              f"(episodes={self.total_episodes}, "
              f"best={self.best_episode_latency_ms:.1f}ms)")
        return True

    def episode_summary(self) -> Dict[str, Any]:
        return {
            "grouping_mode":           self.grouping_mode,
            "total_episodes":          self.total_episodes,
            "best_episode_latency_ms": self.best_episode_latency_ms,
            "last_plan_mode":          (self.last_episode_plan.mode
                                        if self.last_episode_plan else None),
            "last_plan_k":             (self.last_episode_plan.k
                                        if self.last_episode_plan else None),
            "feature_dim":             self.feature_dim,
            "n_k":                     self.n_k,
            "k_choices":               self.k_choices,
            "buffer_size":             len(self.buffer),
        }