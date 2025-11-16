import os
from LLM_agent.tom_1st_agent import ToM1Agent
from LLM_agent.base_agent import LLMAgent


class ToM2Agent(LLMAgent):
    """Second-order Theory of Mind agent that models partner as a ToM1 agent.
    
    This agent assumes its partner is a ToM1 agent and uses that model to predict
    the partner's actions. It maintains an internal ToM1 agent to simulate
    the partner's decision-making process.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Create inner ToM1 agent to model partner's behavior
        inner_agent_save_path = os.path.join(
            self.save_path, f"player_{self.player_id+1}'s_tom_1_agent"
        )
        if not self.debug_mode:
            os.makedirs(inner_agent_save_path, exist_ok=True)

        self.partner = ToM1Agent(
            pid=self.pid,
            player_id=1 - self.player_id,
            game=self.game,
            model_name=self.model_name,
            player_type="1st_tom",
            use_history=self.use_history,
            save_path=inner_agent_save_path,
            public_save_path=self.public_save_path,
            debug_mode=self.debug_mode,
            use_memory_one=self.use_memory_one,
            use_non_coordiantion_opening=self.use_non_coordiantion_opening,
        )

        self.information = "I will provide you with my partner's choice for the current round."
        self._generate_message()

    def _infer_partner_action(self, round):
        """Use internal ToM1 agent to predict partner's action.
        
        Args:
            round: Current round number
            
        Returns:
            Predicted partner action
        """
        # Update inner agent's memory with current state
        self.partner.ego_action_dict = self.partner_action_dict
        self.partner.partner_action_dict = self.ego_action_dict
        self.partner.ego_action_list = self.partner_action_list
        self.partner.partner_action_list = self.ego_action_list

        self.save_string(round, "inner tom 1 agent", "")
        action = self.partner.act(round)
        return action

    def _state_to_description(self, round):
        """Generate state description by predicting partner's action using ToM1 model.
        
        Args:
            round: Current round number
            
        Returns:
            State description with predicted partner action
        """
        partner_action = self._infer_partner_action(round)
        self.predicted_partner_action.append(partner_action)
        description = f"My partner chooses option {partner_action} in this round. "
        return description
