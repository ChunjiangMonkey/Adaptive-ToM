"""
Zero-order Theory-of-Mind agent for the grid-world benchmark.
"""

from LLM_agent.base_agent import LLMAgent


class ToM0Agent(LLMAgent):
    """
    Agent that plans solely based on its own observations without modeling partners.
    """

    def __init__(self, **kwargs):
        """
        Initialize ToM0 agent settings and prompt template.
        """
        super().__init__(**kwargs)
        self.information = "I will provide my observation and my available actions. "
        self._generate_message()

    def _state_to_description(self, step, pos, av_action, env_string):
        """
        Convert the current state into a detailed prompt for the LLM.

        Args:
            step: Current timestep.
            pos: Tuple of player positions.
            av_action: Available actions list for each player.
            env_string: Text rendering of the environment grid.

        Returns:
            String describing the observation for LLM inference.
        """
        self.save_string(step, "env", env_string)
        description = "The information of game is as follows.\n"
        description += self._add_history(pos) + "\n"
        description += f"My partner {self.player_names[self.partner_player_id]} is at {pos[self.partner_player_id]}.\n"
        available_actions = ", ".join(av_action[self.player_id])
        description += f"In this step, my available actions is: [{available_actions}]."
        return description
