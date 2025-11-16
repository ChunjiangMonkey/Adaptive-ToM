"""
First-order Theory-of-Mind agent that predicts partner actions with a ToM0 model.
"""

import os
from LLM_agent.base_agent import LLMAgent
from LLM_agent.tom_0th_agent import ToM0Agent


class ToM1Agent(LLMAgent):
    """
    Agent that reasons about a partner modeled as a zero-order thinker.
    """

    def __init__(self, **kwargs):
        """
        Initialize the agent and construct the internal partner model.
        """
        super().__init__(**kwargs)
        inner_agent_save_path = os.path.join(self.save_path, f"{self.player_id+1}'s_tom_0_agent")
        if not self.debug_mode:
            os.makedirs(inner_agent_save_path, exist_ok=True)

        self.partner = ToM0Agent(
            pid=self.pid,
            player_id=1 - self.player_id,
            player_type="0th_tom",
            game_name=self.game_name,
            model_name=self.model_name,
            save_path=inner_agent_save_path,
            public_save_path=self.public_save_path,
            debug_mode=self.debug_mode,
            horizon=self.horizon,
            add_last_action=self.add_last_action,
        )
        self.information = "I will provide my observation, my partner's action and my available actions. "
        self._generate_message()

    def _infer_partner_action(self, step, pos, av_action, env_string):
        """
        Query the embedded ToM0 agent to estimate the partner's next move.

        Args:
            step: Current timestep.
            pos: Tuple of player positions.
            av_action: Available actions for each player.
            env_string: Textual rendering of the environment.

        Returns:
            Predicted partner action string.
        """
        self.partner.ego_history = self.partner_history
        self.partner.partner_history = self.ego_history
        self.save_string(step, "Internal agent inference", f"time {step}")
        action = self.partner.act(step, pos, av_action, env_string)
        return action

    def _state_to_description(self, step, pos, av_action, env_string):
        """
        Generate the prompt string that includes inferred partner intent.

        Args:
            step: Current timestep.
            pos: Tuple of player positions.
            av_action: Available actions for each player.
            env_string: Text environment render.

        Returns:
            Prompt string for the LLM.
        """
        self.save_string(step, "env", env_string)
        description = "The information of game is as follows.\n"
        description += self._add_history(pos) + "\n"
        partner_action = self._infer_partner_action(step, pos, av_action, env_string)
        self.predicted_partner_action.append(partner_action)
        if self.add_last_action:
            description += f"In this step, {self.player_names[self.partner_player_id]}'s action may be **{partner_action}**.\n"
        else:
            description += f"My partner {self.player_names[self.partner_player_id]} is at {pos[self.partner_player_id]}. In this step, {self.player_names[self.partner_player_id]}'s action may be **{partner_action}**.\n"
        available_actions = ", ".join(av_action[self.player_id])
        description += f"In this step, my available actions is: [{available_actions}]."
        return description
