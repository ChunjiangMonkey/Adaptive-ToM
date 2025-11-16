"""
Second-order Theory-of-Mind agent stacking an internal ToM1 partner model.
"""

import os
from LLM_agent.base_agent import LLMAgent
from LLM_agent.tom_1st_agent import ToM1Agent


class ToM2Agent(LLMAgent):
    """
    Agent that simulates a partner capable of first-order reasoning.
    """

    def __init__(self, **kwargs):
        """
        Initialize the nested ToM1 partner used for prediction.
        """
        super().__init__(**kwargs)

        inner_agent_save_path = os.path.join(self.save_path, f"{self.player_id+1}'s_tom_1_agent")
        if not self.debug_mode:
            os.makedirs(inner_agent_save_path, exist_ok=True)

        self.partner = ToM1Agent(
            pid=self.pid,
            player_id=1 - self.player_id,
            player_type="1st_tom",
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
        Predict the partner's move by delegating to the internal ToM1 agent.

        Args:
            step: Current timestep.
            pos: Tuple of player positions.
            av_action: Available actions for both players.
            env_string: Textual render of the state.

        Returns:
            Action predicted for the partner.
        """
        self.partner.ego_history = self.partner_history
        self.partner.partner_history = self.ego_history
        self.save_string(step, "Internal agent inference", f"time {step}")
        action = self.partner.act(step, pos, av_action, env_string)
        return action

    def _state_to_description(self, step, pos, av_action, env_string):
        """
        Build a prompt that includes the second-order prediction.

        Args:
            step: Current timestep.
            pos: Tuple of player positions.
            av_action: Available actions for each player.
            env_string: Text environment representation.

        Returns:
            Prompt text submitted to the LLM.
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
