import json

from src.llm.llm import BaseLLM


class PromptBox:
    """
    PromptBox = "glue" between the HRL agent and the LLM.

    Responsibilities:
    - build a natural-language prompt (env description + formatting rules + optional feedback)
    - call the LLM
    - parse the LLM response into a machine-readable subgoal list (list[int])

    Note:
    The prompt requests a JSON array list like [5, 48, 24, 63] (compatible with Python list syntax).
    """
    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def get_subgoals(self, feedback) -> list[int]:
        """Public entry point: returns a validated list[int] of subgoal indices."""

        prompt = self._get_prompt(feedback)
        response = self.llm.get_response(prompt)

        try:
            result = json.loads(response)
            # Ensure the LLM returned the exact contract: JSON/Python list of ints.
            if isinstance(result, list) and all(isinstance(x, int) for x in result):
                return result
            else:
                raise ValueError("LLM Response is not a list of integers.")

        except Exception as e:
            raise ValueError(f"Expected a JSON list of ints, but got unparsable output: {response}") from e

    def _get_prompt(self, feedback) -> str:
        """Build the full prompt string (base env info + optional feedback)."""

        prompt = f"""
        You have to propose subgoals to solve the mountaincar game from gymnasium.
        The space is divided into 20 bins, so a subgoal is a number between 0-19 (included).
        The goal is to reach bin 19.
        Your starting position is bin 7.
        On your left is a mountain, as well as on your right.
        To reach bin 19, you need to swing from left to right, and back, to build momentum and climb the mountain.

        The list has to contain at least 1, but maximum 20 numbers.
        Put them into the same order, that the agent has to reach them.
        You can freely choose how many numbers you want to put into the list.
        The list has to contain the number 19 (goal bin).

        No duplicates allowed.

        The set of subgoals you choose will be fed into the meta-controller of the HDQN algorithm.
        You can assume the controller can reach a subgoal if it has enough momentum.
        The agent starts at the bottom bin 7, and has only enough momentum to get to bin 5 on the left mountain, or bin
        9 on the right. As it build up momentum going back and forth, he can reach further bins. For example, if the
        agent is at bin 10, it can already reach bin 1 on the left. If the agent is at bin 3 on the left, it can reach
        (most of the time) bin 19 on the right.
        The meta-controller can only choose your set of subgoals.

        Give me a set of subgoals, which are fast and achievable. The penalty for not achieving goal 19 is big.

        Respond with a valid JSON array of integers.
        Example: [9, 5, 14, 2, 19]
        """

        # Only add feedback after the first iteration (when data exists).
        if feedback is not None:
            prompt += "\n"
            prompt += feedback

        return prompt
