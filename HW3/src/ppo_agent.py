# ppo_agent.py
import numpy as np
import torch
from typing import Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
from buffer import Buffer
from policies import ActorCritic

class PPOAgent:
    def __init__(self, env_info, lr=3e-4, gamma=0.99, gae_lambda=0.95, 
                 clip_coef=0.2, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5,
                 update_epochs=10, minibatch_size=64, rollout_steps=4096, device="cpu"):
        self.device = torch.device(device)
        policy = ActorCritic(
            env_info["obs_dim"],
            env_info["act_dim"],
            env_info["act_low"],
            env_info["act_high"],
            hidden=(64, 64),
        )
        self.actor = policy.to(device)
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        
        # PPO hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.rollout_steps = rollout_steps
        
        # PPO with KL penalty parameters
        self.beta = .5  # Initial KL penalty coefficient
        self.target_kl = 0.01  # Target KL divergence
        
        # Internal state for rollout collection
        self._curr_policy_rollout = []
        self._rollout_buffer = Buffer(
            size=rollout_steps*50,
            obs_dim=policy.obs_dim,
            act_dim=policy.act_dim,
            device=device
        )
        self._steps_collected_with_curr_policy = 0
        self._policy_iteration = 1
    
    def act(self, obs):
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            dist, value = self.actor(obs_t)
            action = dist.sample()      
            log_prob = dist.log_prob(action)
            
            return {
                "action": action.squeeze(0).cpu().numpy(),
                "log_prob": float(log_prob.squeeze(0).item()),
                "value": float(value.squeeze(0).item())
            }

    def step(self, transition: Dict[str, Any]) -> Dict[str, float]:
        """
        PPO-specific step: collect transitions until rollout is full, then update.
        
        transition should contain:
        - obs, action, reward, next_obs, done, truncated
        - log_prob, value (from act() call)
        """
        # Add to current rollout
        self._curr_policy_rollout.append(transition.copy())
        self._steps_collected_with_curr_policy += 1
        stop = transition['done'] or transition['truncated']
        ret = {}
        # ---------------- Problem 1.3.1: PPO Update ----------------
        ### BEGIN STUDENT SOLUTION - 1.3.1 ###
        
        # Check if episode terminated or we have enough steps
        if stop or self._steps_collected_with_curr_policy >= self.rollout_steps:
            # Compute advantages and returns using GAE
            advantages, returns = self._compute_gae(self._curr_policy_rollout)
            
            # Prepare batch for training
            batch = self._prepare_batch(advantages, returns)
            
            # Add rollout to buffer
            self._rollout_buffer.add_batch(batch)
            
            # Reset rollout collection
            self._curr_policy_rollout = []
            self._steps_collected_with_curr_policy = 0
            
            # Check if we should perform update
            if self._rollout_buffer.size >= self.rollout_steps:
                ret = self._perform_update()
                self._policy_iteration += 1
                return ret

        ### END STUDENT SOLUTION - 1.3.1 ###

        return ret  # Leave this as an empty dictionary if no update is performed

    def _perform_update(self) -> Dict[str, float]:
        """Perform PPO update using collected rollout"""
        all_stats = []

        # To log metrics correctly, make sure you have the following lines in this function
        # loss, stats = self._ppo_loss(minibatch)
        # all_stats.append(stats)
        
        # ---------------- Problem 1.3.2: PPO Update ----------------
        ### BEGIN STUDENT SOLUTION - 1.3.2 ###
        
        # Sample data from buffer for current policy iteration
        buffer_data = self._rollout_buffer.sample(
            num_samples=self.rollout_steps,
            filter={"iteration": [self._policy_iteration]}
        )
        
        # Normalize advantages for stability
        advantages = buffer_data["advantages"]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        buffer_data["advantages"] = advantages
        
        # Perform multiple epochs of updates on the collected data
        for epoch in range(self.update_epochs):
            # Create minibatches for this epoch
            batch_size = len(buffer_data["obs"])
            indices = torch.randperm(batch_size, device=self.device)
            
            for start_idx in range(0, batch_size, self.minibatch_size):
                end_idx = min(start_idx + self.minibatch_size, batch_size)
                minibatch_indices = indices[start_idx:end_idx]
                
                # Create minibatch
                minibatch = {
                    "obs": buffer_data["obs"][minibatch_indices],
                    "actions": buffer_data["actions"][minibatch_indices],
                    "log_probs": buffer_data["log_probs"][minibatch_indices],
                    "advantages": buffer_data["advantages"][minibatch_indices],
                    "returns": buffer_data["returns"][minibatch_indices]
                }
                
                # Compute loss and stats
                loss, stats = self._ppo_loss(minibatch)
                all_stats.append(stats)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                
                # Optimizer step
                self.optimizer.step()

        ### EXPERIMENT 1.6 CODE ###

        ### EXPERIMENT 1.6 CODE END ###
    
        ### END STUDENT SOLUTION - 1.3.2 ###
        
        # ---------------- Problem 1.4.2: KL Divergence Beta Update ----------------
        ### BEGIN STUDENT SOLUTION - 1.4.2 ###
        
        # Update beta based on KL divergence
        if all_stats:
            # Get the average KL divergence from the last update
            avg_kl = np.mean([s["kl"] for s in all_stats])
            
            # Adjust beta based on KL divergence
            if avg_kl > 2.0 * self.target_kl:
                # KL is too high, increase beta to penalize more
                self.beta = min(self.beta * 1.5, 1.0)
            elif avg_kl < 0.5 * self.target_kl:
                # KL is too low, decrease beta to penalize less
                self.beta = max(self.beta / 1.5, 0.01)

        ### END STUDENT SOLUTION - 1.4.2 ###
        
        if all_stats:
            return {k: np.mean([s[k] for s in all_stats]) for k in all_stats[0].keys()}
        else:
            return {}
        
    def _compute_gae(self, rollout) -> Tuple[np.ndarray, np.ndarray]:
        T = len(rollout)
        rewards = np.array([t["reward"] for t in rollout])
        values = np.array([t["value"] for t in rollout])
        dones = np.array([t["done"] for t in rollout])  # Get done flag for each timestep
        
        # Get the final value for bootstrap
        next_obs = rollout[-1]["next_obs"]
        with torch.no_grad():
            obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            _, final_v = self.actor(obs_t)
            final_v = float(final_v.squeeze(0).item())
        
        advantages = np.zeros(T, dtype=np.float32)
        returns = np.zeros(T, dtype=np.float32)

        # ---------------- Problem 1.2: Compute GAE ----------------
        ### BEGIN STUDENT SOLUTION - 1.2 ###
        
        # Initialize the last advantage to 0
        last_advantage = 0.0
        
        # Compute advantages and returns using GAE
        for t in reversed(range(T)):
            if t == T - 1:
                # For the last timestep, check if it's terminal
                if dones[t]:
                    # Terminal state: no bootstrap value
                    next_value = 0.0
                else:
                    # Non-terminal: use final value for bootstrapping
                    next_value = final_v
                next_done = dones[t]
            else:
                # For non-final timesteps, use next timestep's value
                next_value = values[t + 1]
                next_done = dones[t + 1]
            
            # Compute TD error: δ_t = r_t + γ * V(s_{t+1}) * (1 - done) - V(s_t)
            # If next state is terminal (done=True), V(s_{t+1}) = 0
            delta = rewards[t] + self.gamma * next_value * (1 - next_done) - values[t]
            
            # Compute advantage using GAE: A_t = δ_t + (γλ) * A_{t+1} * (1 - done)
            # If current state is terminal, no future advantage
            advantages[t] = last_advantage = delta + self.gamma * self.gae_lambda * (1 - next_done) * last_advantage
            
            # Compute returns: G_t = A_t + V(s_t)
            returns[t] = advantages[t] + values[t]

        ### END STUDENT SOLUTION - 1.2 ###
        
        return advantages, returns
    
    def _ppo_loss(self, batch):
        """Standard PPO loss computation"""
        obs = batch["obs"]
        actions = batch["actions"]
        old_log_probs = batch["log_probs"]
        advantages = batch["advantages"]
        returns = batch["returns"]

        # Forward pass
        dist, values = self.actor(obs)
        log_probs = dist.log_prob(actions)
        if log_probs.ndim > 1:
            log_probs = log_probs.sum(dim=-1)
            
        policy_loss = 0 # Placeholder
        total_loss = 0 # Placeholder
        ratio = 0 # Placeholder

        # ---------------- Problem 1.4.2: KL Divergence Policy Loss ----------------
        ### BEGIN STUDENT SOLUTION - 1.4.2 ###
        
        # Compute KL divergence penalty
        # KL divergence between old and new policy: KL(π_old || π_new) = E[log π_old(a|s) - log π_new(a|s)]
        kl_div = old_log_probs - log_probs
        kl_penalty = self.beta * kl_div.mean()
        
        # Add KL penalty to policy loss
        policy_loss = policy_loss + kl_penalty

        ### END STUDENT SOLUTION - 1.4.2 ###
        
        # ---------------- Problem 1.1.1: PPO Clipped Surrogate Objective Loss ----------------
        ### BEGIN STUDENT SOLUTION - 1.1.1 ###
        
        # Compute the importance sampling ratio
        ratio = torch.exp(log_probs - old_log_probs)
        
        # Compute the clipped surrogate objective
        # L^CLIP(θ) = E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        ### END STUDENT SOLUTION - 1.1.1 ###
        
        
        entropy = dist.entropy()
        if entropy.ndim > 1:
            entropy = entropy.sum(dim=-1)

        entropy_loss = 0 # Placeholder
        value_loss = 0 # Placeholder

        # ---------------- Problem 1.1.2: PPO Total Loss (Include Entropy Bonus and Value Loss) ----------------
        ### BEGIN STUDENT SOLUTION - 1.1.2 ###
        
        # Compute value function loss: L^VF(θ) = (V_θ(s_t) - V_t^targ)^2
        value_loss = ((values - returns) ** 2).mean()
        
        # Compute entropy bonus: S[π_θ](s_t) = -Σ_a π_θ(a|s_t) log π_θ(a|s_t)
        # Note: entropy is already computed as -Σ_a π_θ(a|s_t) log π_θ(a|s_t)
        entropy_bonus = entropy.mean()
        
        # Combined PPO loss: L^CLIP+VF+S(θ) = E[L^CLIP(θ) - c1*L^VF(θ) + c2*S[π_θ](s_t)]
        # Note: policy_loss is already negative (we want to maximize it, but PyTorch minimizes)
        # So we have: total_loss = policy_loss - vf_coef*value_loss + ent_coef*entropy_bonus
        total_loss = policy_loss - self.vf_coef * value_loss + self.ent_coef * entropy_bonus

        ### END STUDENT SOLUTION - 1.1.2 ###

        # Stats
        with torch.no_grad():
            approx_kl = (old_log_probs - log_probs).mean()
            clipfrac = ((ratio - 1.0).abs() > self.clip_coef).float().mean()
        
        return total_loss, {
            "loss": float(total_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(-entropy_loss.item()),
            "kl": float(approx_kl.item()),
            "clipfrac": float(clipfrac.item()),
        }
        
    def _prepare_batch(self, advantages, returns):
        """Collate the current rollout into a batch for the buffer"""
        obs = torch.stack([torch.as_tensor(t["obs"], dtype=torch.float32) for t in self._curr_policy_rollout])
        next_obs = torch.stack([torch.as_tensor(t["next_obs"], dtype=torch.float32) for t in self._curr_policy_rollout])
        actions = torch.stack([torch.as_tensor(t["action"], dtype=torch.float32) for t in self._curr_policy_rollout])
        log_probs = torch.tensor([t["log_prob"] for t in self._curr_policy_rollout], dtype=torch.float32)
        values = torch.tensor([t["value"] for t in self._curr_policy_rollout], dtype=torch.float32)
        rewards = torch.tensor([t["reward"] for t in self._curr_policy_rollout], dtype=torch.float32)
        
        return {
            "obs": obs.to(self.device),
            "next_obs": next_obs.to(self.device),
            "actions": actions.to(self.device),
            "log_probs": log_probs.to(self.device),
            "rewards": rewards.to(self.device),
            "values": values.to(self.device),
            "dones": torch.tensor([t["done"] for t in self._curr_policy_rollout], dtype=torch.float32, device=self.device),
            "advantages": torch.as_tensor(advantages, dtype=torch.float32, device=self.device),
            "returns": torch.as_tensor(returns, dtype=torch.float32, device=self.device),
            "iteration": torch.full((len(self._curr_policy_rollout),), self._policy_iteration, dtype=torch.int32, device=self.device)
        }