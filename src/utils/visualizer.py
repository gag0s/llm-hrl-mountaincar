import cv2
import numpy as np

from src.env.state_encoder import StateEncoder


class Visualizer:
    """
    Handles rendering overlays for HDQN evaluation:
      - translucent red band for the current subgoal bin
      - action indicator (LEFT / IDLE / RIGHT)
    Keeps all OpenCV code here so eval loop stays clean.
    """

    def __init__(self, env, state_encoder, show):
        """
        Args:
            env: the (training) env, used only for x bounds.
            show: whether to create the OpenCV window (set False for headless).
        """
        self.env = env
        self.state_encoder = state_encoder
        self.window_name = "Agent Evaluation"
        self.opacity = 0.2
        self.show_window = show

        self.x_min = self.env.env.observation_space.low[0]
        self.x_max = self.env.env.observation_space.high[0]
        self.divisions = self.env.NUM_DIVISIONS
        self.pos_edges = np.linspace(self.x_min, self.x_max, self.divisions+1)[1:-1]

        # Optionally open window up front
        if self.show_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 640, 480)

    def close(self):
        if self.show_window:
            cv2.destroyWindow(self.window_name)

    def _world_to_px(self, x_world: float, width: int) -> int:
        """Map world x in [x_min, x_max] to pixel column in [0, width]."""
        # clamp to avoid nan/inf from the +/-inf bin edges
        x = np.clip(x_world, self.x_min, self.x_max)
        return int((x - self.x_min) / (self.x_max - self.x_min) * width)

    def bin_bounds(self, i: int):
        """Inclusive left, inclusive right state-space bounds of position bin i (0..K-1)."""
        if i == 0:
            left = self.x_min
        else:
            left = self.pos_edges[i - 1]
        if i == self.divisions - 1:
            right = self.x_max
        else:
            right = self.pos_edges[i]
        return left, right

    def overlay_subgoal_band(self, frame, goal_idx: int):
        """
        Paint the current subgoal's position-bin region as a translucent red vertical band.
        """
        H, W, _ = frame.shape

        # state-space bounds for this bin
        x_left, x_right = self.bin_bounds(goal_idx)
        lo = self.x_min
        hi = self.x_max

        # map state x ∈ [lo, hi] to pixel x ∈ [0, W]
        def x_to_px(x):
            t = (x - lo) / (hi - lo)
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            return int(t * W)

        left_edge = x_to_px(x_left)
        right_edge = x_to_px(x_right)

        # draw translucent band
        overlay = frame.copy()
        cv2.rectangle(overlay, (left_edge, 0), (right_edge, H), (0, 0, 255), -1)
        blended = cv2.addWeighted(overlay, self.opacity, frame, 1.0 - self.opacity, 0)
        return blended

    @staticmethod
    def draw_action_indicator(frame, action: int):
        """
        Draw LEFT / IDLE / RIGHT indicator in the bottom-right corner.
        MountainCar actions: 0=LEFT, 1=IDLE, 2=RIGHT
        """
        H, W, _ = frame.shape

        # bottom-right anchor
        margin = 40
        cx = W - margin - 60
        cy = H - margin

        thickness = 3
        tip_len = 0.3
        font_scale = 0.6
        color_text = (5, 5, 5)

        if action == 0:  # LEFT
            start = (cx + 60, cy)
            end = (cx - 60, cy)
            cv2.arrowedLine(frame, start, end, (255, 215, 0), thickness, tipLength=tip_len)
            cv2.putText(frame, "LEFT", (cx - 30, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color_text, 2)
        elif action == 1:  # IDLE
            cv2.circle(frame, (cx, cy), 8, (200, 200, 200), -1)
            cv2.putText(frame, "IDLE", (cx - 30, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color_text, 2)
        else:  # RIGHT
            start = (cx - 60, cy)
            end = (cx + 60, cy)
            cv2.arrowedLine(frame, start, end, (0, 255, 0), thickness, tipLength=tip_len)
            cv2.putText(frame, "RIGHT", (cx - 40, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color_text, 2)

        return frame

    def annotate(self, frame, goal_idx: int, state_pos: float, action: int):
        """
        Full annotation step:
          1) subgoal band
          2) text with goal + current position
          3) action indicator
        """
        frame = self.overlay_subgoal_band(frame, goal_idx)

        # Text: goal + current position
        cv2.putText(frame,
                    f"Goal {goal_idx} | Pos {state_pos:.2f}",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (5, 5, 5),
                    2)

        # Action indicator
        frame = self.draw_action_indicator(frame, action)
        return frame

    def show(self, frame, delay_ms: int = 30) -> bool:
        """
        Show frame in a window. Returns True if user pressed 'q' to quit.
        """
        if not self.show_window:
            return False
        cv2.imshow(self.window_name, frame)
        return (cv2.waitKey(delay_ms) & 0xFF) == ord('q')
