"""Method Layer Algorithm 3: Neural Fictitious Self-Play (NFSP, Heinrich & Silver 2016).

Combines:
  - Approximate Best-Response RL learner: Masked Dueling Double DQN on circular buffer M_RL
  - Average Policy supervised learner: MaskedPolicyNet on exact Reservoir Sampling buffer M_SL
  - Anticipatory parameter eta: each episode each player follows BR with prob eta, else Average Policy Pi
  - At test time, acts from the mixed Average Strategy Pi (converges toward Nash Equilibrium).
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseAgent
from .masked_dqn import ReplayBuffer
from .networks import DuelingQNet, MaskedPolicyNet


class ReservoirSLBuffer:
    """Exact Algorithm-R Reservoir Sampling buffer for NFSP Supervised Average Policy."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.mask = np.zeros((capacity, action_dim), dtype=bool)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.size = 0
        self.total_seen = 0

    def add(self, obs: np.ndarray, mask: np.ndarray, act: int, rng: np.random.Generator) -> None:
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
        self.act[idx] = act

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.mask[idx], device=device),
            torch.as_tensor(self.act[idx], device=device),
        )


class NFSPAgent(BaseAgent):
    """Neural Fictitious Self-Play agent with Dueling BR-DQN and Reservoir SL Average Policy."""

    name = "NFSP"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden: int = 192,
        lr_rl: float = 1e-3,
        lr_sl: float = 1e-3,
        gamma: float = 0.99,
        eta: float = 0.20,
        rl_capacity: int = 80000,
        sl_capacity: int = 150000,
        batch_size: int = 256,
        tau: float = 0.005,
        reward_scale: float = 1.0,
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden = hidden
        self.gamma = gamma
        self.eta = eta
        self.batch_size = batch_size
        self.tau = tau
        self.reward_scale = max(1e-6, float(reward_scale))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.q_net = DuelingQNet(obs_dim, action_dim, hidden=hidden).to(self.device)
        self.target_q_net = copy.deepcopy(self.q_net).to(self.device)
        self.sl_net = MaskedPolicyNet(obs_dim, action_dim, hidden=hidden).to(self.device)

        self.opt_rl = torch.optim.Adam(self.q_net.parameters(), lr=lr_rl)
        self.opt_sl = torch.optim.Adam(self.sl_net.parameters(), lr=lr_sl)

        self.rl_buf = ReplayBuffer(rl_capacity, obs_dim, action_dim)
        self.sl_buf = ReservoirSLBuffer(sl_capacity, obs_dim, action_dim)
        self.epsilon = 0.15

    @torch.no_grad()
    def _act_br(self, state: Dict[str, Any], explore: bool = True) -> int:
        mask = state["action_mask"]
        legal = np.flatnonzero(mask)
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.choice(legal))
        obs_t = torch.as_tensor(state["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        return int(torch.argmax(self.q_net(obs_t, mask_t).squeeze(0)).item())

    @torch.no_grad()
    def _act_avg(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        obs_t = torch.as_tensor(state["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(state["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        probs = self.sl_net.probs(obs_t, mask_t).squeeze(0).cpu().numpy()
        if deterministic:
            return int(np.argmax(probs))
        s = float(probs.sum())
        if s <= 0 or np.isnan(s):
            legal = np.flatnonzero(state["action_mask"])
            return int(self.rng.choice(legal))
        probs = probs / s
        return int(self.rng.choice(self.action_dim, p=probs))

    def act(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        # At evaluation time, NFSP plays its converged Average Policy (mixed Nash approximation)
        return self._act_avg(state, deterministic=deterministic)

    @torch.no_grad()
    def action_probs(self, state: Dict[str, Any]) -> np.ndarray:
        obs_t = torch.as_tensor(state["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(state["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        return self.sl_net.probs(obs_t, mask_t).squeeze(0).cpu().numpy()

    def _update_rl(self) -> float:
        if self.rl_buf.size < max(self.batch_size, 1000):
            return 0.0
        obs, mask, act, rew, next_obs, next_mask, done = self.rl_buf.sample(
            self.batch_size, self.rng, self.device
        )
        q_sa = self.q_net(obs, mask).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_act = self.q_net(next_obs, next_mask).argmax(dim=1, keepdim=True)
            next_q = self.target_q_net(next_obs, next_mask).gather(1, next_act).squeeze(1)
            next_q = torch.where(done > 0.5, torch.zeros_like(next_q), next_q)
            scaled_rew = torch.clamp(rew / self.reward_scale, -15.0, 15.0)
            target = scaled_rew + self.gamma * next_q

        loss = F.smooth_l1_loss(q_sa, target)
        self.opt_rl.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
        self.opt_rl.step()

        with torch.no_grad():
            for p_tgt, p_src in zip(self.target_q_net.parameters(), self.q_net.parameters()):
                p_tgt.data.mul_(1.0 - self.tau).add_(self.tau * p_src.data)
        return float(loss.item())

    def _update_sl(self) -> float:
        if self.sl_buf.size < max(self.batch_size, 500):
            return 0.0
        obs, mask, act = self.sl_buf.sample(self.batch_size, self.rng, self.device)
        logits = self.sl_net(obs, mask)
        loss = F.cross_entropy(logits, act)
        self.opt_sl.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.sl_net.parameters(), 5.0)
        self.opt_sl.step()
        return float(loss.item())

    def train_env(
        self,
        env_fn: Callable[[], Any],
        total_steps: int = 120000,
        eval_fn: Optional[Callable[[BaseAgent, int], Dict[str, float]]] = None,
        eval_interval: int = 15000,
        eps_start: float = 0.25,
        eps_end: float = 0.03,
        update_every: int = 4,
    ) -> List[Dict[str, Any]]:
        """Run genuine two-player NFSP self-play training."""
        env = env_fn()
        assert env.num_players == 2, "NFSP is designed for 2-player competitive games."
        logs: List[Dict[str, Any]] = []
        steps_done = 0
        zero_obs = np.zeros(self.obs_dim, dtype=np.float32)
        zero_mask = np.zeros(self.action_dim, dtype=bool)
        rl_losses, sl_losses = [], []

        while steps_done < total_steps:
            st = env.reset()
            # Anticipatory mode selection independently per player at episode start
            # Before SL buffer warms up, use BR more often so initial actions are informative
            eff_eta = 0.6 if self.sl_buf.size < 2000 else self.eta
            use_br = [self.rng.random() < eff_eta, self.rng.random() < eff_eta]

            pending: List[Optional[Tuple[np.ndarray, np.ndarray, int]]] = [None, None]
            acc_rew = np.zeros(2, dtype=np.float64)

            while not env.done and steps_done < total_steps:
                p = env.current_player
                progress = min(1.0, steps_done / max(1.0, total_steps * 0.8))
                self.epsilon = eps_start + progress * (eps_end - eps_start)

                if pending[p] is not None:
                    p_obs, p_mask, p_act = pending[p]
                    self.rl_buf.add(
                        p_obs, p_mask, p_act, float(acc_rew[p]),
                        st["obs"].copy(), st["action_mask"].copy(), False,
                    )
                    acc_rew[p] = 0.0

                if use_br[p]:
                    a = self._act_br(st, explore=True)
                    # Record BR actions into Reservoir SL buffer M_SL
                    self.sl_buf.add(st["obs"].copy(), st["action_mask"].copy(), a, self.rng)
                else:
                    a = self._act_avg(st, deterministic=False)

                pending[p] = (st["obs"].copy(), st["action_mask"].copy(), a)
                steps_done += 1

                st, rew, done, _ = env.step(a)
                acc_rew[0] += float(rew[0])
                acc_rew[1] += float(rew[1])

                if steps_done % update_every == 0:
                    rl_l = self._update_rl()
                    sl_l = self._update_sl()
                    if rl_l > 0:
                        rl_losses.append(rl_l)
                    if sl_l > 0:
                        sl_losses.append(sl_l)

                if steps_done > 0 and steps_done % eval_interval == 0:
                    rec: Dict[str, Any] = {
                        "step": steps_done,
                        "rl_loss": float(np.mean(rl_losses[-200:])) if rl_losses else 0.0,
                        "sl_loss": float(np.mean(sl_losses[-200:])) if sl_losses else 0.0,
                    }
                    if eval_fn is not None:
                        rec.update(eval_fn(self, steps_done))
                    logs.append(rec)

            if env.done:
                for q in (0, 1):
                    if pending[q] is not None:
                        p_obs, p_mask, p_act = pending[q]
                        self.rl_buf.add(
                            p_obs, p_mask, p_act, float(acc_rew[q]),
                            zero_obs, zero_mask, True,
                        )

        return logs

    def save(self, path: str) -> None:
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "sl_net": self.sl_net.state_dict(),
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "hidden": self.hidden,
                "reward_scale": self.reward_scale,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_q_net.load_state_dict(ckpt["q_net"])
        self.sl_net.load_state_dict(ckpt["sl_net"])
        self.sl_net.eval()
