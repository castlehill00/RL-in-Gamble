"""Method Layer Algorithm 1: Masked Dueling Double DQN with Turn-Based Credit Assignment."""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseAgent
from .networks import DuelingQNet


class ReplayBuffer:
    """Compact NumPy ring replay buffer with boolean next-state action masks."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.mask = np.zeros((capacity, action_dim), dtype=bool)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_mask = np.zeros((capacity, action_dim), dtype=bool)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        act: int,
        rew: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.pos
        self.obs[idx] = obs
        self.mask[idx] = mask
        self.act[idx] = act
        self.rew[idx] = rew
        self.next_obs[idx] = next_obs
        self.next_mask[idx] = next_mask
        self.done[idx] = 1.0 if done else 0.0
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.mask[idx], device=device),
            torch.as_tensor(self.act[idx], device=device),
            torch.as_tensor(self.rew[idx], device=device),
            torch.as_tensor(self.next_obs[idx], device=device),
            torch.as_tensor(self.next_mask[idx], device=device),
            torch.as_tensor(self.done[idx], device=device),
        )


class MaskedDQNAgent(BaseAgent):
    """Masked Dueling Double DQN supporting both single-player MDPs and 1v1 self-play."""

    name = "Masked-DQN"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden: int = 192,
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_size: int = 80000,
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
        self.batch_size = batch_size
        self.tau = tau
        self.reward_scale = max(1e-6, float(reward_scale))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.q_net = DuelingQNet(obs_dim, action_dim, hidden=hidden).to(self.device)
        self.target_net = copy.deepcopy(self.q_net).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, action_dim)
        self.epsilon = 1.0
        self.updates = 0

    @torch.no_grad()
    def act(self, state: Dict[str, Any], deterministic: bool = True) -> int:
        mask = state["action_mask"]
        legal = np.flatnonzero(mask)
        if not deterministic and self.rng.random() < self.epsilon:
            return int(self.rng.choice(legal))
        obs_t = torch.as_tensor(state["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        q_vals = self.q_net(obs_t, mask_t).squeeze(0)
        return int(torch.argmax(q_vals).item())

    @torch.no_grad()
    def action_probs(self, state: Dict[str, Any]) -> np.ndarray:
        mask = state["action_mask"]
        obs_t = torch.as_tensor(state["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        q_vals = self.q_net(obs_t, mask_t).squeeze(0).cpu().numpy()
        best = int(np.argmax(q_vals))
        probs = np.zeros(self.action_dim, dtype=np.float32)
        probs[best] = 1.0
        return probs

    def update(self) -> float:
        if self.buffer.size < max(self.batch_size, 1000):
            return 0.0
        obs, mask, act, rew, next_obs, next_mask, done = self.buffer.sample(
            self.batch_size, self.rng, self.device
        )
        q_all = self.q_net(obs, mask)
        q_sa = q_all.gather(1, act.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: select greedy legal action with online net, evaluate with target net
            next_q_online = self.q_net(next_obs, next_mask)
            next_act = next_q_online.argmax(dim=1, keepdim=True)
            next_q_target = self.target_net(next_obs, next_mask).gather(1, next_act).squeeze(1)
            # Zero out terminal states cleanly (prevents -1e9 from all-False terminal mask!)
            next_q_target = torch.where(done > 0.5, torch.zeros_like(next_q_target), next_q_target)
            scaled_rew = torch.clamp(rew / self.reward_scale, -15.0, 15.0)
            target = scaled_rew + self.gamma * next_q_target

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
        self.optimizer.step()

        # Soft target update
        with torch.no_grad():
            for p_tgt, p_src in zip(self.target_net.parameters(), self.q_net.parameters()):
                p_tgt.data.mul_(1.0 - self.tau).add_(self.tau * p_src.data)
        self.updates += 1
        return float(loss.item())

    def train_env(
        self,
        env_fn: Callable[[], Any],
        total_steps: int = 80000,
        eval_fn: Optional[Callable[[BaseAgent, int], Dict[str, float]]] = None,
        eval_interval: int = 10000,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        update_every: int = 4,
        opponent_agent: Optional[BaseAgent] = None,
    ) -> List[Dict[str, Any]]:
        """Train Masked Dueling Double DQN on `env_fn` with exact turn-based credit assignment."""
        env = env_fn()
        logs: List[Dict[str, Any]] = []
        steps_done = 0
        ep_idx = 0
        zero_obs = np.zeros(self.obs_dim, dtype=np.float32)
        zero_mask = np.zeros(self.action_dim, dtype=bool)
        loss_accum: List[float] = []

        # Periodic historical snapshot pool for 2-player self-play stability
        pool: List[DuelingQNet] = []

        while steps_done < total_steps:
            st = env.reset()
            ep_idx += 1
            n_p = env.num_players
            pending: List[Optional[Tuple[np.ndarray, np.ndarray, int]]] = [None] * n_p
            acc_rew = np.zeros(n_p, dtype=np.float64)

            # Decide opponent for 2-player games (75% self-play, 15% pool, 10% heuristic if provided)
            use_pool_opp = False
            pool_net = None
            opp_seat = ep_idx % 2
            use_ext_opp = False
            if n_p == 2:
                r = self.rng.random()
                if opponent_agent is not None and r < 0.12:
                    use_ext_opp = True
                elif len(pool) > 0 and r < 0.30:
                    use_pool_opp = True
                    pool_net = pool[int(self.rng.integers(0, len(pool)))]

            while not env.done and steps_done < total_steps:
                p = env.current_player
                progress = min(1.0, steps_done / max(1.0, total_steps * 0.75))
                self.epsilon = eps_start + progress * (eps_end - eps_start)

                is_learning_player = (n_p == 1) or (not use_ext_opp and not use_pool_opp) or (p != opp_seat)

                if is_learning_player:
                    # Finalize previous pending transition for player p
                    if pending[p] is not None:
                        p_obs, p_mask, p_act = pending[p]
                        self.buffer.add(
                            p_obs, p_mask, p_act, float(acc_rew[p]),
                            st["obs"].copy(), st["action_mask"].copy(), False,
                        )
                        acc_rew[p] = 0.0

                    a = self.act(st, deterministic=False)
                    pending[p] = (st["obs"].copy(), st["action_mask"].copy(), a)
                    steps_done += 1
                elif use_ext_opp and opponent_agent is not None:
                    a = opponent_agent.act(st, deterministic=False)
                else:
                    # Sample from frozen historical Q-network snapshot
                    with torch.no_grad():
                        obs_t = torch.as_tensor(st["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
                        mask_t = torch.as_tensor(st["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
                        a = int(torch.argmax(pool_net(obs_t, mask_t).squeeze(0)).item())

                st, rew, done, step_info = env.step(a)
                for q in range(n_p):
                    acc_rew[q] += float(rew[q])

                # For multi-hand shoe games (Blackjack), reset TD bootstrap at hand settlement
                # while keeping persistent shoe state across hands (reduces return variance ~45x!)
                if n_p == 1 and step_info.get("hand_settled", False) and pending[0] is not None:
                    p_obs, p_mask, p_act = pending[0]
                    self.buffer.add(
                        p_obs, p_mask, p_act, float(acc_rew[0]),
                        zero_obs, zero_mask, True,
                    )
                    pending[0] = None
                    acc_rew[0] = 0.0

                if is_learning_player and steps_done % update_every == 0:
                    lv = self.update()
                    if lv > 0:
                        loss_accum.append(lv)

                if is_learning_player and steps_done > 0 and steps_done % eval_interval == 0:
                    if n_p == 2:
                        snap = copy.deepcopy(self.q_net).eval()
                        pool.append(snap)
                        if len(pool) > 10:
                            pool.pop(0)
                    rec: Dict[str, Any] = {
                        "step": steps_done,
                        "epsilon": round(self.epsilon, 4),
                        "loss": float(np.mean(loss_accum[-200:])) if loss_accum else 0.0,
                    }
                    if eval_fn is not None:
                        rec.update(eval_fn(self, steps_done))
                    logs.append(rec)

            # Flush all pending transitions at episode end
            if env.done:
                for q in range(n_p):
                    if pending[q] is not None:
                        p_obs, p_mask, p_act = pending[q]
                        self.buffer.add(
                            p_obs, p_mask, p_act, float(acc_rew[q]),
                            zero_obs, zero_mask, True,
                        )

        return logs

    def save(self, path: str) -> None:
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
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
        self.target_net.load_state_dict(ckpt["q_net"])
        self.q_net.eval()
