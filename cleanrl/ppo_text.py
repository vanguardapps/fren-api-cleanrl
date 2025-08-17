# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
import gymnasium as gym
import numpy as np
import os
import pandas as pd
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import time
import tyro
from dataclasses import dataclass
from dotenv import load_dotenv
from gymnasium.envs.registration import register
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizer,
)
from typing import Callable, Optional, TypedDict, Union

load_dotenv()

hf_token = os.environ['HF_TOKEN']

df = pd.read_json("data/math_problems.jsonl", lines=True)


def reward_estimator(observation: str, action: str) -> float:
    """
    A simple reward estimator that does trimmed, lowercase string comparison between the expected action and the actual action.
    """
    action_trimmed = action[len(observation) :].strip().lower()
    # print(f"Action prior to trimming: {action}")
    # print(f"Evaluating action: {action_trimmed} for observation: {observation}")
    result_df = df[df['query'] == observation]
    if result_df.empty:
        return 0.0
    expected_action = str(result_df.iloc[0]['reference'].item()).strip().lower()
    # print(f"Expected action: {expected_action}")
    if action_trimmed == expected_action:
        return 1.0
    return 0.0


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Text environment specific arguments
    model_name: str = "gpt2"
    """Name of the HuggingFace model to use."""
    reward_estimator: Callable[[str, str], float] = reward_estimator
    """Function to estimate reward given observation and action."""
    total_sequence_len: int = 256
    """Total sequence length for tokenization and model input."""

    # Algorithm specific arguments
    env_id: str = "HFTextGenEnv-v0"
    """the id of the environment"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1  # TODO: Make `num_envs` higher after debugging algorithm
    """the number of parallel game environments"""
    num_iterations: int = 2
    """the number of iterations to train the agent for"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 5
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""


def assign_new_pad_token(tokenizer: PreTrainedTokenizer):
    tokenizer.add_special_tokens({"pad_token": "<|pad|>"})


class HFTextGenEnv(gym.Env):
    def __init__(self):
        self.dataframe = df
        self.total_sequence_len = args.total_sequence_len
        self.model_name = args.model_name
        self.reward_estimator = args.reward_estimator

        self.np_random, _ = gym.utils.seeding.np_random(0)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)

        if self.tokenizer.pad_token is None:
            assign_new_pad_token(self.tokenizer)

        vocab_size = len(self.tokenizer)

        self.observation_space = gym.spaces.Dict(
            {
                "prompt_len": gym.spaces.Discrete(self.total_sequence_len),
                "sequence": gym.spaces.MultiDiscrete(
                    [vocab_size] * self.total_sequence_len
                ),
            }
        )
        self.action_space = gym.spaces.MultiDiscrete(
            [vocab_size] * self.total_sequence_len
        )

    def _get_string_observation(self) -> str:
        idx = self.np_random.integers(len(self.dataframe))
        print('next idx', idx)
        return self.dataframe.iloc[idx]["query"]

    def _get_reward(self, observation: str, action: str) -> float:
        return self.reward_estimator(observation, action)

    def _get_info(self) -> dict:
        return {}

    def _encode_query(self, query: Union[str, list[str]]) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        encodings = self.tokenizer(
            query,
            return_tensors="np",
            max_length=self.total_sequence_len,
            truncation=True,
            padding="max_length",
            return_attention_mask=False,
        )["input_ids"]

        # Return single array if input was a string, otherwise batch
        return encodings[0] if isinstance(query, str) else encodings

    def _decode_response(
        self, response: Union[np.ndarray, list[np.ndarray]]
    ) -> Union[str, list[str]]:
        if isinstance(response, np.ndarray) and response.ndim == 1:
            return self.tokenizer.decode(response, skip_special_tokens=True)
        else:
            return self.tokenizer.batch_decode(response, skip_special_tokens=True)

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[np.ndarray, str]:
        self.np_random, _ = gym.utils.seeding.np_random(seed)
        super().reset(seed=seed)

        self.str_observation = self._get_string_observation()
        self.prompt_len = len(self.tokenizer(self.str_observation).input_ids)
        observation = {
            "prompt_len": self.prompt_len,
            "sequence": self._encode_query(self.str_observation),
        }
        info = self._get_info()

        return observation, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, str]:
        assert action.shape[0] == self.total_sequence_len

        # Uncomment to debug the decoded action
        # print('decoded action', self.tokenizer.decode(action, skip_special_tokens=True))

        eos_token_present = np.where(action == self.tokenizer.eos_token_id)[0].size != 0
        action_space_full = np.where(action == self.tokenizer.pad_token_id)[0].size == 0

        observation = {"prompt_len": self.prompt_len, "sequence": action}
        str_action = self._decode_response(action)

        reward = self._get_reward(self.str_observation, str_action)
        terminated = True if eos_token_present or action_space_full else False
        truncated = False
        info = self._get_info()

        return (observation, reward, terminated, truncated, info)


def make_env(env_id, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env

    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def assign_new_pad_token(tokenizer: PreTrainedTokenizer):
    tokenizer.add_special_tokens({"pad_token": "<|pad|>"})


class Agent(nn.Module):
    @staticmethod
    def _entropy(probs, log_probs):
        return torch.sum(-probs * log_probs)

    @staticmethod
    def _compute_attention_mask(
        token_ids: torch.Tensor, pad_token_id: int
    ) -> torch.Tensor:
        return torch.where(token_ids != pad_token_id, 1, 0)

    def __init__(self, envs):
        super().__init__()
        self.model_name = args.model_name
        self.total_sequence_len = args.total_sequence_len
        self.num_envs = args.num_envs

        self.actor = AutoModelForCausalLM.from_pretrained(
            self.model_name, token=hf_token
        )
        self.actor_config = AutoConfig.from_pretrained(
            self.model_name, trust_remote_code=True
        )

        hidden_dim = self.actor_config.hidden_size

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            assign_new_pad_token(self.tokenizer)
            self.actor.resize_token_embeddings(len(self.tokenizer))

        self.pad_token_id = self.tokenizer.pad_token_id

        self.critic = nn.Sequential(
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def to(self, device):
        """Override to ensure actor and critic are moved to the same device."""
        self.device = device
        return super().to(device)

    def get_value(self, obs):
        obs = obs.long()
        attention_mask = Agent._compute_attention_mask(obs, self.pad_token_id)
        output = self.actor(
            input_ids=obs, attention_mask=attention_mask, output_hidden_states=True
        )
        last_hidden_state = output.hidden_states[-1]
        return self.critic(last_hidden_state[:, -1, :]).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        """Forward pass through the RL module."""
        obs = obs.long()
        attention_mask = Agent._compute_attention_mask(obs, self.pad_token_id)  # (E, T)
        valid_lens = attention_mask.sum(
            dim=1
        )  # (E,) Possible for these to be as high as self.total_sequence_len (out of bounds)
        output = self.actor(
            input_ids=obs, attention_mask=attention_mask, output_hidden_states=True
        )

        self.num_envs = (
            obs.shape[0] if self.num_envs is None else self.num_envs
        )  # This is E in shape notation

        logits = output.logits  # (E, T, V)
        last_logits = logits[:, -1, :]  # (E, V)
        probs = F.softmax(last_logits, dim=1)  # (E, V)

        # Compute log probabilities for the last token in the sequence
        log_probs = F.log_softmax(last_logits, dim=1).to(self.device)

        next_tokens = None  # Will be set if action is None
        if action is None:
            # Sample next tokens from the distribution
            next_tokens = torch.multinomial(probs, num_samples=1)  # (E, 1)

            # Append next tokens to batch of sequences directly after the last valid token in each
            extended = obs.clone()  # B, T
            extended = torch.cat(
                (
                    extended,
                    torch.zeros((extended.shape[0], 1), dtype=extended.dtype).to(
                        self.device
                    ),
                ),
                dim=1,
            )  # (E, T+1) Add a dummy slot on end for potential out of bounds index to go
            index = valid_lens.unsqueeze(1)  # (E, 1)
            extended.scatter_(1, index=index, src=next_tokens)  # Mutating `extended`
            extended = extended[
                :, :-1
            ]  # (E, T) Lop off the dummy slot added above now that `scatter_` is complete
            action = extended  # (E, T)

        if next_tokens is None:
            next_tokens = action[:, -1].unsqueeze(
                1
            )  # (E, 1) Get the last token in the sequence

        log_probs_gathered = log_probs.gather(1, next_tokens).squeeze(-1)  # (E,)
        probs_gathered = probs.gather(1, next_tokens).squeeze(-1)  # (E,)

        # Pad resulting action to match specified observation space in environment
        pad_len = self.total_sequence_len - action.shape[1]
        action = F.pad(
            action, (0, pad_len if pad_len > 0 else 0), value=self.pad_token_id
        )

        last_hidden_state = output.hidden_states[-1]
        values = self.critic(last_hidden_state[:, -1, :]).squeeze(-1)

        entropy = Agent._entropy(probs_gathered, log_probs_gathered)

        return action, log_probs_gathered, entropy, values


if __name__ == "__main__":
    args = tyro.cli(Args)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    register(
        id=args.env_id,
        entry_point="__main__:HFTextGenEnv",
    )

    envs = gym.vector.SyncVectorEnv(
        [
            make_env(args.env_id, i, args.capture_video, run_name)
            for i in range(args.num_envs)
        ],
    )

    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Start the training loop
    global_step = 0
    start_time = time.time()
    obs_dict, _ = envs.reset(seed=args.seed)
    next_obs = obs_dict[
        'sequence'
    ]  # NOTE: Somehow the dict keys are hoisted to the top level by the vectorized env
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    prompt_len = obs_dict['prompt_len']  # (num_envs,)

    for iteration in range(1, args.num_iterations + 1):
        # Initialize lists to store data for this iteration
        obs = []
        actions = []
        logprobs = []
        rewards = []
        dones = []
        values = []

        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        done = False
        step = 0
        while not done:
            global_step += args.num_envs
            obs.append(next_obs)
            dones.append(next_done)

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values.append(value)
            actions.append(action)
            logprobs.append(logprob)

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(
                action.cpu().numpy()
            )
            next_obs = next_obs[
                'sequence'
            ]  # NOTE: Again, due to hoisting of dict keys, this is now a tensor of shape (num_envs, total_sequence_len)
            next_done = np.logical_or(terminations, truncations)
            rewards.append(torch.tensor(reward).to(device).view(-1))
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(
                next_done
            ).to(device)

            step += 1
            done = next_done.all().item()  # Check if all environments are done

            computed_num_steps = step  # Number of steps taken in this iteration

            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        print(
                            f"global_step={global_step}, episodic_return={info['episode']['r']}"
                        )
                        writer.add_scalar(
                            "charts/episodic_return", info["episode"]["r"], global_step
                        )
                        writer.add_scalar(
                            "charts/episodic_length", info["episode"]["l"], global_step
                        )

        # Convert accumulated lists to tensors
        obs = torch.stack(obs, dim=0).to(device)  # (computed_num_steps, num_envs, T)
        actions = torch.stack(actions, dim=0).to(
            device
        )  # (computed_num_steps, num_envs, T)
        logprobs = torch.stack(logprobs, dim=0).to(
            device
        )  # (computed_num_steps, num_envs)
        rewards = torch.stack(rewards, dim=0).to(
            device
        )  # (computed_num_steps, num_envs)
        dones = torch.stack(dones, dim=0).to(device)  # (computed_num_steps, num_envs)
        values = torch.stack(values, dim=0).to(device)  # (computed_num_steps, num_envs)

        # Back up rewards into average reward scalar
        iter_avg_reward = rewards.mean().item()

        if iteration == 1:
            # Initialize global average reward on first iteration
            global_avg_reward = iter_avg_reward
        else:
            # Update global average reward based on most recent iteration
            previous_iteration = iteration - 1
            global_avg_reward = (
                global_avg_reward * previous_iteration
                + iter_avg_reward
                - global_avg_reward
            ) / previous_iteration

        # print('rewards', rewards)
        # print('global_avg_reward', global_avg_reward)

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0

            # NOTE: Why do you think this array is reversed?
            for t in reversed(range(computed_num_steps)):
                if t == computed_num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = (
                    rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                )  # NOTE: Does this delta computation not produce a bug due to stilwhat is oom gpul having a non-zero value on a terminal state?
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values

        # Arrive at dynamic batch size and minibatch size
        batch_size = int(args.num_envs * computed_num_steps)
        minibatch_size = int(batch_size // args.num_minibatches)

        # flatten the batch
        b_obs = obs.reshape(
            (batch_size,) + envs.single_observation_space['sequence'].shape
        )  # (B, ...(observation_shape))
        b_logprobs = logprobs.reshape(batch_size)  # (B,)
        b_actions = actions.reshape(
            (batch_size,) + envs.single_action_space.shape
        )  # (B, ...(action_shape))
        b_advantages = advantages.reshape(batch_size)  # (B,)
        b_returns = returns.reshape(batch_size)  # (B,)
        b_values = values.reshape(batch_size)  # (B,)

        # Optimizing the policy and value network
        b_inds = np.arange(batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):

                # Uncomment to debug GPU memory usage
                # print(torch.cuda.memory_summary(device=device, abbreviated=True))

                # TODO: ROY NEXT: Now that we are logging rewards and global average reward, we can see that no rewards are being received.
                # This is likely due to the reward estimator not being set up correctly, or the model being so wild that it never produces a valid action.
                # We can debug this by printing the actions and rewards at each step, and we should start with this and get to the bottom of it.

                end = start + minibatch_size
                mb_inds = b_inds[start:end]
                prompt_len_inds = mb_inds % args.num_envs
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds],
                    action=b_actions.long()[mb_inds],
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [
                        ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()
                    ]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()
                torch.cuda.empty_cache()  # Added to help manage GPU memory usage (reaches peak in 2nd iteration)

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar(
            "charts/learning_rate", optimizer.param_groups[0]["lr"], global_step
        )
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        writer.add_scalar("charts/average_reward", global_avg_reward, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar(
            "charts/SPS", int(global_step / (time.time() - start_time)), global_step
        )

    envs.close()
    writer.close()
