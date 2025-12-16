import gymnasium as gym

from src.utils.config import Config


class MountainCarEnv:
    """Thin wrapper around Gymnasium MountainCar to expose sizes and map."""

    NUM_DIVISIONS = 20  # state space discretized from 0-19

    def __init__(self, render: bool, cfg: Config):
        self.cfg = cfg

        # MountainCar Environment
        self.env = gym.make("MountainCar-v0", render_mode="rgb_array" if render else None, max_episode_steps=cfg.max_episode_steps)

        self.num_actions = self.env.action_space.n
        self.num_obs_space = self.env.observation_space.shape[0]
