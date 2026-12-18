"""Method Layer Algorithm 2: Masked PPO with Historical Opponent Pool Self-Play & BR Exploiter Mode."""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseAgent
from .networks import MaskedActorCriticNet


class MaskedPPOAgent(BaseAgent):
    """Masked PPO supporting:
      - Single-player MDPs (Blackjack)
      - 1v1 Historical Opponent Pool Self-Play (use_opponent_pool=True)
      - 1v1 Naive Self-Play ablation (use_opponent_pool=False)
      - Best-Response Exploiter training against a frozen opponent (br_opponent=<agent>)
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden: int = 192,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.015,
        vf_coef: float = 0.5,
        ppo_epochs: int = 4,
        minibatch_size: int = 256,
        reward_scale: float = 1.0,
        device: Optional[str] = None,
        seed: int = 42,
        name: str = "Masked-PPO",
    ) -> None:
        self.name = name
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden = hidden
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.reward_scale = max(1e-6, float(reward_scale))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.net = MaskedActorCriticNet(obs_dim, action_dim, hidden=hidden).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)

    @torch.no_grad()
    def act(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        obs_t = torch.as_tensor(state["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(state["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        dist, _ = self.net.get_dist_and_value(obs_t, mask_t)
        if deterministic:
            return int(torch.argmax(dist.logits, dim=-1).item())
        return int(dist.sample().item())

    @torch.no_grad()
    def action_probs(self, state: Dict[str, Any]) -> np.ndarray:
        obs_t = torch.as_tensor(state["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(state["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        logits, _ = self.net(obs_t, mask_t)
        return F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    @torch.no_grad()
    def _act_with_meta(self, obs: np.ndarray, mask: np.ndarray):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        dist, val = self.net.get_dist_and_value(obs_t, mask_t)
        act = dist.sample()
        logp = dist.log_prob(act)
        return int(act.item()), float(logp.item()), float(val.item())

    def _compute_gae_and_update(self, trajectories: List[List[Dict[str, Any]]]) -> Dict[str, float]:
        """Compute exact per-player per-episode GAE and run PPO minibatch epochs."""
        obs_l, mask_l, act_l, logp_l, ret_l, adv_l = [], [], [], [], [], []
        for traj in trajectories:
            T = len(traj)
            if T == 0:
                continue
            rews = np.clip(
                np.array([step["rew"] / self.reward_scale for step in traj], dtype=np.float32),
                -15.0,
                15.0,
            )
            vals = np.array([step["val"] for step in traj], dtype=np.float32)
            dones = np.array([step["done"] for step in traj], dtype=np.float32)

            adv = np.zeros(T, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(T)):
                next_val = 0.0 if (t == T - 1 or dones[t] > 0.5) else vals[t + 1]
                non_term = 1.0 - dones[t]
                delta = rews[t] + self.gamma * next_val * non_term - vals[t]
                last_gae = delta + self.gamma * self.gae_lambda * non_term * last_gae
                adv[t] = last_gae
            rets = adv + vals

            for t in range(T):
                obs_l.append(traj[t]["obs"])
                mask_l.append(traj[t]["mask"])
                act_l.append(traj[t]["act"])
                logp_l.append(traj[t]["logp"])
                ret_l.append(rets[t])
                adv_l.append(adv[t])

        n = len(obs_l)
        if n == 0:
            return {"pg_loss": 0.0, "vf_loss": 0.0, "entropy": 0.0}

        obs_t = torch.as_tensor(np.asarray(obs_l, dtype=np.float32), device=self.device)
        mask_t = torch.as_tensor(np.asarray(mask_l, dtype=bool), device=self.device)
        act_t = torch.as_tensor(np.asarray(act_l, dtype=np.int64), device=self.device)
        old_logp_t = torch.as_tensor(np.asarray(logp_l, dtype=np.float32), device=self.device)
        ret_t = torch.as_tensor(np.asarray(ret_l, dtype=np.float32), device=self.device)
        adv_t = torch.as_tensor(np.asarray(adv_l, dtype=np.float32), device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        pg_losses, vf_losses, ents = [], [], []
        for _ in range(self.ppo_epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, self.minibatch_size):
                idx = perm[start : start + self.minibatch_size]
                dist, val = self.net.get_dist_and_value(obs_t[idx], mask_t[idx])
                new_logp = dist.log_prob(act_t[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - old_logp_t[idx])
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = F.smooth_l1_loss(val, ret_t[idx])
                loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ents.append(float(entropy.item()))

        return {
            "pg_loss": float(np.mean(pg_losses)),
            "vf_loss": float(np.mean(vf_losses)),
            "entropy": float(np.mean(ents)),
        }

    def train_env(
        self,
        env_fn: Callable[[], Any],
        total_steps: int = 120000,
        rollout_steps: int = 2048,
        use_opponent_pool: bool = True,
        anchor_opponent: Optional[BaseAgent] = None,
        br_opponent: Optional[BaseAgent] = None,
        eval_fn: Optional[Callable[[BaseAgent, int], Dict[str, float]]] = None,
        eval_interval: int = 12000,
    ) -> List[Dict[str, Any]]:
        """Train Masked PPO with per-player GAE and optional Historical Opponent Pool / BR mode."""
        env = env_fn()
        logs: List[Dict[str, Any]] = []
        pool: List[MaskedActorCriticNet] = []
        steps_done = 0
        next_eval_step = eval_interval
        ep_idx = 0
        update_idx = 0
        init_ent = self.ent_coef

        while steps_done < total_steps:
            trajectories: List[List[Dict[str, Any]]] = []
            batch_steps = 0

            # Gentle entropy annealing over training
            prog = min(1.0, steps_done / max(1.0, float(total_steps)))
            self.ent_coef = init_ent * (1.0 - 0.65 * prog)

            while batch_steps < rollout_steps and steps_done < total_steps:
                st = env.reset()
                ep_idx += 1
                n_p = env.num_players
                per_player_traj: List[List[Dict[str, Any]]] = [[] for _ in range(n_p)]
                acc_rew = np.zeros(n_p, dtype=np.float64)

                # Opponent selection for 2-player games
                opp_mode = "self"
                pool_net = None
                opp_seat = ep_idx % 2
                if n_p == 2:
                    if br_opponent is not None:
                        opp_mode = "br_fixed"
                    elif use_opponent_pool:
                        r = self.rng.random()
                        if anchor_opponent is not None and r < 0.10:
                            opp_mode = "anchor"
                        elif len(pool) > 0 and r < 0.35:
                            opp_mode = "pool"
                            pool_net = pool[int(self.rng.integers(0, len(pool)))]

                while not env.done:
                    p = env.current_player
                    is_learner = (n_p == 1) or (opp_mode == "self") or (p != opp_seat)

                    if is_learner:
                        # Attach accumulated inter-turn rewards to previous step of player p
                        if per_player_traj[p]:
                            per_player_traj[p][-1]["rew"] += float(acc_rew[p])
                            acc_rew[p] = 0.0
                        a, logp, val = self._act_with_meta(st["obs"], st["action_mask"])
                        per_player_traj[p].append({
                            "obs": st["obs"].copy(),
                            "mask": st["action_mask"].copy(),
                            "act": a,
                            "logp": logp,
                            "val": val,
                            "rew": 0.0,
                            "done": 0.0,
                        })
                        batch_steps += 1
                        steps_done += 1
                    elif opp_mode == "br_fixed" and br_opponent is not None:
                        a = br_opponent.act(st, deterministic=False)
                    elif opp_mode == "anchor" and anchor_opponent is not None:
                        a = anchor_opponent.act(st, deterministic=False)
                    else:
                        with torch.no_grad():
                            obs_t = torch.as_tensor(st["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
                            mask_t = torch.as_tensor(st["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
                            dist, _ = pool_net.get_dist_and_value(obs_t, mask_t)
                            a = int(dist.sample().item())

                    st, rew, done, step_info = env.step(a)
                    for q in range(n_p):
                        acc_rew[q] += float(rew[q])

                    # For multi-hand shoe games (Blackjack), terminate GAE at each settled hand
                    # while keeping persistent shoe state across hands (exact single-hand credit!)
                    if n_p == 1 and step_info.get("hand_settled", False) and per_player_traj[0]:
                        per_player_traj[0][-1]["rew"] += float(acc_rew[0])
                        per_player_traj[0][-1]["done"] = 1.0
                        trajectories.append(per_player_traj[0])
                        per_player_traj[0] = []
                        acc_rew[0] = 0.0

                # Attach terminal rewards & done flags
                for q in range(n_p):
                    if per_player_traj[q]:
                        per_player_traj[q][-1]["rew"] += float(acc_rew[q])
                        per_player_traj[q][-1]["done"] = 1.0
                        trajectories.append(per_player_traj[q])

            metrics = self._compute_gae_and_update(trajectories)
            update_idx += 1

            # Push snapshot to historical opponent pool
            if env.num_players == 2 and use_opponent_pool and br_opponent is None and update_idx % 4 == 0:
                pool.append(copy.deepcopy(self.net).eval())
                if len(pool) > 12:
                    pool.pop(0)

            if steps_done >= next_eval_step or steps_done >= total_steps:
                rec: Dict[str, Any] = {"step": steps_done, **metrics}
                if eval_fn is not None:
                    rec.update(eval_fn(self, steps_done))
                logs.append(rec)
                next_eval_step += eval_interval

        self.ent_coef = init_ent
        return logs

    def save(self, path: str) -> None:
        torch.save(
            {
                "net": self.net.state_dict(),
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
            self.net = MaskedActorCriticNet(self.obs_dim, self.action_dim, hidden=self.hidden).to(self.device)
        self.net.load_state_dict(ckpt["net"])
        self.net.eval()
