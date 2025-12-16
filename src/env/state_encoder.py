from typing import Tuple

import numpy as np
import torch

from src.env.mountain_car_env import MountainCarEnv


class StateEncoder:
    """Encodes continuous MountainCar states into discretized (pos_bin, vel_bin) for the agent."""

    def __init__(self, env: MountainCarEnv):
        self.env = env
        self.pos_space = np.linspace(env.env.observation_space.low[0], env.env.observation_space.high[0], MountainCarEnv.NUM_DIVISIONS + 1)[1:-1]     # length K-1
        self.vel_space = np.linspace(env.env.observation_space.low[1], env.env.observation_space.high[1], MountainCarEnv.NUM_DIVISIONS + 1)[1:-1]

    '''
    Converts a state (position, velocity) to a Tuple
    Example:
    Input = (0.3, -0.03)
    Return = [16, 6]
    '''
    def state_to_tuple(self, state) -> Tuple[int, int]:
        p_bin = int(np.digitize(float(state[0]), self.pos_space).item())
        v_bin = int(np.digitize(float(state[1]), self.vel_space).item())
        return p_bin, v_bin

    def meta_state(self, state) -> torch.Tensor:
        p, v = self.state_to_tuple(state)
        return torch.tensor([float(p), float(v)], dtype=torch.float32)

    def ctrl_state(self, state, goal_idx: int) -> torch.Tensor:
        p, v = self.state_to_tuple(state)
        subgoal_onehot = np.zeros(MountainCarEnv.NUM_DIVISIONS, dtype=np.float32)
        subgoal_onehot[goal_idx] = 1.0
        vec = np.concatenate(([float(p), float(v)], subgoal_onehot))
        return torch.tensor(vec, dtype=torch.float32)
