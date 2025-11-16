import os
from LLM_agent.base_agent import LLMAgent, bcolors


class ToM0Agent(LLMAgent):
    """
    Zero-order Theory of Mind agent.
    This agent does not model the partner's mental state and acts based only on its own observations.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.information = "I will provide my observation and my available actions. "
        self._generate_message()

    def _state_to_description(self, step, game_state, av_action, env_string):
        """
        Generate state description for zero-order ToM agent.
        Only includes own observations and available actions.
        
        Args:
            step: Current game step
            game_state: Current game state
            av_action: Available actions
            env_string: Environment description string
            
        Returns:
            Formatted state description for LLM
        """
        self.save_string(step, "env", env_string)
        description = "## Game State\n"
        description += self._add_history(game_state) + "\n"
        
        # Sort available actions for consistent presentation
        sorted_av_action = [
            sorted(av_action_i, key=lambda x: x[0], reverse=True)
            for av_action_i in av_action
        ]
        available_actions = ", ".join(sorted_av_action[self.player_id])
        description += f"**Available Actions**. In this step, my available actions is as follows: [{available_actions}]"
        return description
