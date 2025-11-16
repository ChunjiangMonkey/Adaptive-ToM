import os
from LLM_agent.base_agent import LLMAgent
from LLM_agent.tom_1st_agent import ToM1Agent


class ToM2Agent(LLMAgent):
    """
    Second-order Theory of Mind agent.
    This agent models the partner as a first-order ToM agent and predicts their actions accordingly.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Create save path for internal ToM1 agent
        inner_agent_save_path = os.path.join(
            self.save_path, f"player_{self.player_id+1}'s_tom_1_agent"
        )
        if not self.debug_mode:
            os.makedirs(inner_agent_save_path, exist_ok=True)

        # Initialize internal ToM1 agent to model partner
        self.partner = ToM1Agent(
            pid=self.pid,
            player_id=1 - self.player_id,
            player_type="1st_tom",
            model_name=self.model_name,
            alg=self.alg,
            save_path=inner_agent_save_path,
            public_save_path=self.public_save_path,
            debug_mode=self.debug_mode,
            cook_time=self.cook_time,
            add_obj_pos=self.add_obj_pos,
            layout_name=self.layout_name,
            add_partner_state_for_tom_0=self.add_partner_state_for_tom_0,
        )

        self.information = "I will provide my observation, my partner's action and my available actions. "
        self._generate_message()
        self.add_partner_state = True

    def _infer_partner_action(self, step, game_state, av_action, env_string):
        """
        Infer partner action using internal ToM1 agent.
        
        Args:
            step: Current game step
            game_state: Current game state
            av_action: Available actions
            env_string: Environment description string
            
        Returns:
            Predicted partner action
        """
        # Swap histories to model partner's perspective
        self.partner.ego_history = self.partner_history
        self.partner.partner_history = self.ego_history
        self.save_string(step, "Internal agent inference", f"time {step}")
        action = self.partner.act(step, game_state, av_action, env_string)
        return action

    def _state_to_description(self, step, game_state, av_action, env_string):
        """
        Generate state description for second-order ToM agent.
        Includes own observations, predicted partner action, and available actions.
        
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
        
        # Infer partner action using internal ToM1 agent
        partner_action = self._infer_partner_action(
            step, game_state, av_action, env_string
        )
        self.predicted_partner_action.append(partner_action)
        description += f"\n## Predicted Partner Action\nIn this step, my partner's action is **{partner_action}**.\n"
        
        # Sort available actions for consistent presentation
        sorted_av_action = [
            sorted(av_action_i, key=lambda x: x[0], reverse=True)
            for av_action_i in av_action
        ]
        available_actions = ", ".join(sorted_av_action[self.player_id])
        description += f"**Available Actions**. In this step, my available actions is as follows: [{available_actions}]"
        return description
