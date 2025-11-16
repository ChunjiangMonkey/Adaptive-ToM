import os
from LLM_agent.base_agent import LLMAgent


class ToM0Agent(LLMAgent):
    """Zero-order Theory of Mind agent that uses partner's past actions for prediction.
    
    This agent models the partner as a simple reactive agent that chooses actions
    based on historical patterns without considering the agent's own reasoning.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.information = "I will provide you with my partner's past choices."
        self._generate_message()

    def _state_to_description(self, round):
        """Generate state description based on partner's action history.
        
        Args:
            round: Current round number
            
        Returns:
            Description of partner's historical behavior
        """
        if self.use_memory_one:
            # Memory-one setting: only use last round's information
            if self.ego_action_list:
                ego_action = self.ego_action_list[-1]
                partner_action = self.partner_action_list[-1]
                description = f"""In last round, my partner chose {partner_action}. """
            else:
                description = "This is the beginning of the game, so there is no past information. "
        else:
            if self.use_history:
                # Use full history of actions
                description = ""
                for i, (ego_action, partner_action) in enumerate(
                    zip(self.ego_action_list, self.partner_action_list)
                ):
                    description += f"""In round {i}, I chose {ego_action} and my partner chose {partner_action}. """
            else:
                # Use action frequency counts
                description = f"""Based on previous observations, my partner chose the option J {self.partner_action_dict["J"]} times and option F {self.partner_action_dict["F"]} times. """
        return description
