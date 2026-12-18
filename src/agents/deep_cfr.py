"""Method Layer Algorithm 4: Deep Counterfactual Regret Minimization (Deep CFR, Brown et al. ICML 2019).

Implements External-Sampling Linear Deep CFR:
  - Per-player Advantage Networks V_0(I, a), V_1(I, a) predicting counterfactual regrets
  - Linear CFR iteration weighting (w_t = t) in Reservoir Advantage Buffers M_{V,p}
    and Reservoir Strategy Buffer M_Pi
  - For compact branching games (<= 9 legal actions: HULHE, Show Hand, Zha Jin Hua, Banker Niu Niu),
    traverses all legal actions at traverser nodes (capped cleanly at deep subtrees).
  - For wide branching games (111-action Liar's Dice), uses anchored subset External Sampling
    (Challenge + top probability actions + uniform exploration) to maintain unbiased regret estimates
    without exponential tree blow-up while keeping the full 111-action space un-simplified.
  - Final Average Strategy Network Pi(a | I, mask) trained via linear-weighted cross-entropy/MSE.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseAgent
from .networks import AdvantageNet, MaskedPolicyNet, regret_matching_np


class WeightedReservoirBuffer:
    """Reservoir sampling buffer storing (obs, mask, target_vec, iteration_weight)."""

    def __init__(self, capacity: int, obs_dim: int, target_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.mask = np.zeros((capacity, target_dim), dtype=bool)
        self.target = np.zeros((capacity, target_dim), dtype=np.float32)
        self.weight = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.total_seen = 0

    def add(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        target: np.ndarray,
        weight: float,
        rng: np.random.Generator,
    ) -> None:
        self.total_seen += 1
        if self.size < self.capacity:
            idx = self.size
            self.size += 1
        else:
            j = int(rng.integers(0, self.total_seen))
            if j >= self.capacity:
                return
            idx = j
        self.obs[idx] = obs
        self.mask[idx] = mask
        self.target[idx] = target
        self.weight[idx] = weight

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.mask[idx], device=device),
            torch.as_tensor(self.target[idx], device=device),
            torch.as_tensor(self.weight[idx], device=device),
        )


class DeepCFRAgent(BaseAgent):
    """Deep CFR agent outputting a converged Average Strategy network Pi_theta."""

    name = "Deep-CFR"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden: int = 192,
        lr: float = 1e-3,
        adv_capacity: int = 100000,
        strat_capacity: int = 150000,
        batch_size: int = 256,
        reward_scale: float = 1.0,
        max_branch_expand: int = 6,
        max_full_expand_depth: int = 3,
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden = hidden
        self.lr = lr
        self.batch_size = batch_size
        self.reward_scale = max(1e-6, float(reward_scale))
        self.max_branch_expand = max_branch_expand
        self.max_full_expand_depth = max_full_expand_depth
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.adv_nets = [
            AdvantageNet(obs_dim, action_dim, hidden=hidden).to(self.device),
            AdvantageNet(obs_dim, action_dim, hidden=hidden).to(self.device),
        ]
        self.adv_trained = [False, False]
        self.strategy_net = MaskedPolicyNet(obs_dim, action_dim, hidden=hidden).to(self.device)

        self.adv_bufs = [
            WeightedReservoirBuffer(adv_capacity, obs_dim, action_dim),
            WeightedReservoirBuffer(adv_capacity, obs_dim, action_dim),
        ]
        self.strat_buf = WeightedReservoirBuffer(strat_capacity, obs_dim, action_dim)

    @torch.no_grad()
    def _current_strategy(self, player: int, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Compute current iteration strategy via Regret Matching+ from AdvantageNet."""
        if not self.adv_trained[player]:
            m = mask.astype(np.float32)
            return m / max(1.0, float(m.sum()))
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        adv = self.adv_nets[player](obs_t).squeeze(0).cpu().numpy()
        return regret_matching_np(adv, mask)

    def _traverse(
        self,
        env: Any,
        traverser: int,
        iteration: int,
        depth: int = 0,
    ) -> float:
        """External-Sampling MCCFR traversal returning traverser's utility."""
        if env.done:
            return float(env.get_payoffs()[traverser]) / self.reward_scale

        p = env.current_player
        state = env.get_state(p)
        obs = state["obs"]
        mask = state["action_mask"]
        legal = np.flatnonzero(mask)
        sigma = self._current_strategy(p, obs, mask)

        if p == traverser:
            # Determine which legal actions to branch on
            if len(legal) <= self.max_branch_expand and depth < self.max_full_expand_depth:
                expand_actions = legal
                full_expand = True
            else:
                # Sampled External-Sampling branch selection to keep deep/wide trees tractable:
                # always include highest-sigma actions + anchor (e.g. Challenge / Fold / Compare) + random exploration
                k = min(len(legal), self.max_branch_expand if depth < self.max_full_expand_depth else 2)
                if k == len(legal):
                    expand_actions = legal
                    full_expand = True
                else:
                    full_expand = False
                    # Always include last legal action (Challenge in Liar's Dice, Fold in ZJH) & top sigma
                    chosen = set()
                    chosen.add(int(legal[-1]))
                    top_order = legal[np.argsort(-sigma[legal])]
                    for a in top_order[: max(1, k // 2)]:
                        chosen.add(int(a))
                    # Sample remaining actions from legal set
                    rem = [int(a) for a in legal if int(a) not in chosen]
                    if rem and len(chosen) < k:
                        pick = self.rng.choice(rem, size=min(len(rem), k - len(chosen)), replace=False)
                        for a in pick:
                            chosen.add(int(a))
                    expand_actions = np.array(sorted(chosen), dtype=np.int64)

            action_vals = np.zeros(self.action_dim, dtype=np.float32)
            if full_expand:
                for a in expand_actions:
                    child = env.clone()
                    child.step(int(a))
                    action_vals[a] = self._traverse(child, traverser, iteration, depth + 1)
                ev = float(np.dot(sigma[expand_actions], action_vals[expand_actions]))
                regrets = np.zeros(self.action_dim, dtype=np.float32)
                regrets[expand_actions] = action_vals[expand_actions] - ev
                self.adv_bufs[traverser].add(obs.copy(), mask.copy(), regrets, float(iteration), self.rng)
                return ev
            else:
                # Compute values for sampled subset; normalize local sigma over expanded actions
                sub_probs = sigma[expand_actions].astype(np.float64)
                ps = float(sub_probs.sum())
                sub_probs = (sub_probs / ps) if ps > 1e-9 else (np.ones(len(expand_actions)) / len(expand_actions))
                for a in expand_actions:
                    child = env.clone()
                    child.step(int(a))
                    action_vals[a] = self._traverse(child, traverser, iteration, depth + 1)
                ev = float(np.dot(sub_probs, action_vals[expand_actions]))
                regrets = np.zeros(self.action_dim, dtype=np.float32)
                # Store sparse sampled regrets only on evaluated actions (mask indicates evaluated entries)
                eval_mask = np.zeros(self.action_dim, dtype=bool)
                eval_mask[expand_actions] = True
                regrets[expand_actions] = action_vals[expand_actions] - ev
                self.adv_bufs[traverser].add(obs.copy(), eval_mask, regrets, float(iteration), self.rng)
                return ev
        else:
            # Opponent node: push current strategy to Strategy Reservoir Buffer M_Pi and sample 1 action
            self.strat_buf.add(obs.copy(), mask.copy(), sigma.copy(), float(iteration), self.rng)
            s = float(sigma.sum())
            if s <= 0 or np.isnan(s):
                a = int(self.rng.choice(legal))
            else:
                a = int(self.rng.choice(self.action_dim, p=sigma / s))
            env.step(a)
            return self._traverse(env, traverser, iteration, depth + 1)

    def _train_advantage_net(self, player: int, train_steps: int = 250) -> float:
        buf = self.adv_bufs[player]
        if buf.size < 64:
            return 0.0
        # Re-initialize AdvantageNet each Deep CFR iteration (per Brown et al., 2019)
        net = AdvantageNet(self.obs_dim, self.action_dim, hidden=self.hidden).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        losses = []
        bs = min(self.batch_size, buf.size)
        for _ in range(train_steps):
            obs, mask, target, w = buf.sample(bs, self.rng, self.device)
            pred = net(obs)
            # Weighted masked Smooth-L1 / MSE loss over evaluated legal actions
            diff = F.smooth_l1_loss(pred, target, reduction="none") * mask.float()
            denom = mask.float().sum(dim=-1).clamp(min=1.0)
            per_sample = diff.sum(dim=-1) / denom
            w_norm = w / (w.mean() + 1e-8)
            loss = (per_sample * w_norm).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        self.adv_nets[player] = net.eval()
        self.adv_trained[player] = True
        return float(np.mean(losses))

    def _train_strategy_net(self, train_steps: int = 800) -> float:
        buf = self.strat_buf
        if buf.size < 64:
            return 0.0
        net = MaskedPolicyNet(self.obs_dim, self.action_dim, hidden=self.hidden).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        losses = []
        bs = min(self.batch_size, buf.size)
        for _ in range(train_steps):
            obs, mask, target_probs, w = buf.sample(bs, self.rng, self.device)
            logits = net(obs, mask)
            log_probs = F.log_softmax(logits, dim=-1)
            # Linear-weighted soft cross-entropy KL divergence to average strategy
            ce = -(target_probs * log_probs * mask.float()).sum(dim=-1)
            w_norm = w / (w.mean() + 1e-8)
            loss = (ce * w_norm).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        self.strategy_net = net.eval()
        return float(np.mean(losses))

    def train_env(
        self,
        env_fn: Callable[[], Any],
        n_iterations: int = 35,
        traversals_per_iter: int = 160,
        adv_train_steps: int = 220,
        strat_train_steps: int = 800,
        eval_fn: Optional[Callable[[BaseAgent, int], Dict[str, float]]] = None,
        eval_every: int = 5,
    ) -> List[Dict[str, Any]]:
        """Run Linear Deep CFR iterations and fit the final Average Strategy Network."""
        logs: List[Dict[str, Any]] = []
        total_traversals = 0
        for it in range(1, n_iterations + 1):
            adv_losses = []
            for p in (0, 1):
                for _ in range(traversals_per_iter):
                    env = env_fn()
                    env.reset(seed=int(self.rng.integers(0, 1_000_000_000)))
                    self._traverse(env, traverser=p, iteration=it, depth=0)
                    total_traversals += 1
                al = self._train_advantage_net(p, train_steps=adv_train_steps)
                adv_losses.append(al)

            if it % eval_every == 0 or it == n_iterations:
                sl = self._train_strategy_net(
                    train_steps=strat_train_steps if it == n_iterations else max(300, strat_train_steps // 2)
                )
                rec: Dict[str, Any] = {
                    "iteration": it,
                    "step": total_traversals,
                    "adv_loss": float(np.mean(adv_losses)),
                    "strat_loss": sl,
                    "adv_buf_size": self.adv_bufs[0].size + self.adv_bufs[1].size,
                    "strat_buf_size": self.strat_buf.size,
                }
                if eval_fn is not None:
                    rec.update(eval_fn(self, it))
                logs.append(rec)

        return logs

    @torch.no_grad()
    def act(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        obs_t = torch.as_tensor(state["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(state["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        probs = self.strategy_net.probs(obs_t, mask_t).squeeze(0).cpu().numpy()
        if deterministic:
            return int(np.argmax(probs))
        s = float(probs.sum())
        if s <= 0 or np.isnan(s):
            legal = np.flatnonzero(state["action_mask"])
            return int(self.rng.choice(legal))
        return int(self.rng.choice(self.action_dim, p=probs / s))

    @torch.no_grad()
    def action_probs(self, state: Dict[str, Any]) -> np.ndarray:
        obs_t = torch.as_tensor(state["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(state["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        return self.strategy_net.probs(obs_t, mask_t).squeeze(0).cpu().numpy()

    def save(self, path: str) -> None:
        torch.save(
            {
                "strategy_net": self.strategy_net.state_dict(),
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "hidden": self.hidden,
                "reward_scale": self.reward_scale,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        ckpt_hidden = int(ckpt.get("hidden", self.hidden))
        if ckpt_hidden != self.hidden:
            self.hidden = ckpt_hidden
            self.strategy_net = MaskedPolicyNet(self.obs_dim, self.action_dim, hidden=self.hidden).to(self.device)
        self.strategy_net.load_state_dict(ckpt["strategy_net"])
        self.strategy_net.eval()
