class SimpleController:

    def __init__(self, state_encoder):
        self.state_encoder = state_encoder

    def select_action(self, state, goal_idx: int, _) -> int:
        s = self.state_encoder.meta_state(state)

        if s[0] == goal_idx:
            action = 1  # idle
        elif s[0] < goal_idx:
            action = 2  # right
        else:
            action = 0  # left

        return action
