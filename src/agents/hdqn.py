from src.agents.controllers.controller import Controller
from src.agents.controllers.fixed_meta_controller import FixedMetaController
from src.agents.controllers.meta_controller import MetaController
from src.agents.controllers.simple_controller import SimpleController
from src.agents.epsilon_scheduler import EpsilonSchedulers
from src.agents.replay_memory import ReplayMemory
from src.env.mountain_car_env import MountainCarEnv
from src.env.state_encoder import StateEncoder
from src.utils.config import Config


class HDQN:
    """
    Hierarchical Deep Q-Network (HDQN) agent for MountainCar.

    Structure:
    - Meta-controller selects a subgoal (positional bin 0..19)
      - either learned via DQN (set-of-subgoals variant)
      - or a fixed sequential list (fixed-order variant)
    - Controller selects primitive actions to reach the chosen subgoal.

    This class wires both levels together, manages replay buffers and performs updates.
    """
    def __init__(self, cfg: Config, env: MountainCarEnv, subgoals: list[int], fixed_variant: bool, simple_controller: bool):
        self.cfg = cfg
        self.env = env
        self.fixed_variant = fixed_variant
        self.simple_controller = simple_controller

        self.state_encoder = StateEncoder(self.env)
        self.schedulers = EpsilonSchedulers(cfg, env.NUM_DIVISIONS)

        # controllers
        meta_in = self.env.num_obs_space
        meta_out = self.env.NUM_DIVISIONS
        ctrl_in = meta_in + meta_out  # [pos_bin, vel_bin] + one-hot(goal)
        ctrl_out = self.env.num_actions
        self.meta = FixedMetaController(subgoals) if fixed_variant else MetaController(meta_in, meta_out, cfg, self.state_encoder, subgoals)
        self.ctrl = SimpleController(self.state_encoder) if simple_controller else Controller(ctrl_in, ctrl_out, cfg, self.state_encoder)

        # buffers
        # Meta replay buffer is not used in fixed-order variant because no meta DQN is trained.
        self.memory_meta = None if fixed_variant else ReplayMemory(self.cfg.replay_size_meta)
        # Controller replay buffer is not used in simple controller variant because no DQN is trained.
        self.memory_ctrl = None if simple_controller else ReplayMemory(self.cfg.replay_size_ctrl)

        # step counters (for target syncing)
        self.step_count_meta = 0
        self.step_count_ctrl = 0

    def advance_step_counters(self):
        self.step_count_meta += 1
        self.step_count_ctrl += 1

    def subgoal_achieved(self, state: int, goal_idx: int) -> bool:
        pos_idx, _ = self.state_encoder.state_to_tuple(state)
        achieved = pos_idx == goal_idx

        # move onto next subgoal for fixed order meta
        if achieved and self.fixed_variant:
            self.meta.subgoal_done()

        return achieved

    def store_meta_transition(self, old_state, goal_idx, new_state, meta_reward, terminated):
        if not self.fixed_variant:  # only store if not fixed order meta controller
            self.memory_meta.append((old_state, goal_idx, new_state, meta_reward, terminated))

    def store_ctrl_transition(self, state, goal_idx, action, new_state, intrinsic_reward, terminated):
        if not self.simple_controller:  # only store if not using SimpleController
            self.memory_ctrl.append((state, goal_idx, action, new_state, intrinsic_reward, terminated))

    def update_controllers(self):
        # Update Meta Controller (if not fixed order meta controller)
        if not self.fixed_variant and len(self.memory_meta) > self.cfg.batch_size_meta:
            batch = self.memory_meta.sample(self.cfg.batch_size_meta)
            self.meta.optimize(batch)

            # Sync target network
            if self.step_count_meta > self.cfg.target_sync_meta:
                self.meta.sync_target()
                self.step_count_meta = 0

        # Update Controller (it not SimpleController)
        if not self.simple_controller and len(self.memory_ctrl) > self.cfg.batch_size_ctrl:
            batch = self.memory_ctrl.sample(self.cfg.batch_size_ctrl)
            self.ctrl.optimize(batch)

            # Sync target network
            if self.step_count_ctrl > self.cfg.target_sync_ctrl:
                self.ctrl.sync_target()
                self.step_count_ctrl = 0

    def reset_fixed_meta(self):
        if self.fixed_variant:
            self.meta.reset_counter()
