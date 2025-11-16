import copy
import math
import os
import concurrent.futures
import numpy as np
from LLM_agent.tom_0th_agent import ToM0Agent
from LLM_agent.tom_1st_agent import ToM1Agent
from LLM_agent.tom_2nd_agent import ToM2Agent
from LLM_agent.base_agent import LLMAgent


def softmax(x, eta=1.0):
    """Apply softmax function with temperature parameter eta.
    
    Args:
        x: Input array of values
        eta: Temperature parameter (higher = more uniform distribution)
        
    Returns:
        Softmax probabilities as numpy array
    """
    x = np.array(x)
    exp_x = np.exp(-eta * x)
    return exp_x / exp_x.sum()


class AdaptiveAgent(LLMAgent):
    """Adaptive agent that maintains multiple ToM levels and learns to weight them optimally.
    
    This agent maintains three different Theory of Mind models (0th, 1st, 2nd order)
    and uses online learning algorithms (FTL or Hedge) to adaptively weight their
    predictions based on performance.
    """

    def __init__(self, alg, **kwargs):
        super().__init__(**kwargs)
        self.alg = alg

        # Define available ToM agent types
        agent_mapping = [ToM0Agent, ToM1Agent, ToM2Agent]
        self.partner_type = ["0th_tom", "1st_tom", "2nd_tom"]

        # Create save paths for each ToM level
        partner_save_path = [None, None, None]
        for i, partner_type in enumerate(self.partner_type):
            partner_save_path[i] = os.path.join(
                self.save_path, f"player_{self.player_id+1}'s_{partner_type}_partner"
            )
            if not self.debug_mode:
                os.makedirs(partner_save_path[i], exist_ok=True)

        # Initialize partner agents for each ToM level
        self.partner = [None, None, None]
        for i, partner_type in enumerate(self.partner_type):
            self.partner[i] = agent_mapping[i](
                pid=self.pid,
                player_id=1 - self.player_id,
                game=self.game,
                model_name=self.model_name,
                player_type=self.partner_type[i],
                use_history=self.use_history,
                save_path=partner_save_path[i],
                public_save_path=self.public_save_path,
                debug_mode=self.debug_mode,
                use_memory_one=self.use_memory_one,
                use_non_coordiantion_opening=self.use_non_coordiantion_opening,
            )

        # Initialize confidence tracking and learning parameters
        self.tom_confindence = [0, 0, 0]  # Confidence scores for each ToM level
        self.tom_confindence_list = []  # History of confidence scores
        self.loss = 1  # Loss penalty for incorrect predictions
        self.information = "I will provide you with my partner's choice for the current round."
        self._generate_message()
        self.prediction_candidate_list = []  # Store predictions from all ToM levels
        self.prob_list = []  # Store probability distributions over ToM levels

    def _infer_partner_action(self, round, tom_level):
        """Use a specific ToM level agent to infer partner's action.
        
        Args:
            round: Current round number
            tom_level: ToM level to use (0, 1, or 2)
            
        Returns:
            Predicted partner action
        """
        # Update the ToM agent's memory with current state
        self.partner[tom_level].ego_action_dict = self.partner_action_dict
        self.partner[tom_level].partner_action_dict = self.ego_action_dict
        self.partner[tom_level].ego_action_list = self.partner_action_list
        self.partner[tom_level].partner_action_list = self.ego_action_list

        self.save_string(round, f"inner tom {tom_level} agent", "")
        action = self.partner[tom_level].act(round)
        return action

    def update_tom_confidence(self, true_action):
        """Update confidence scores based on prediction accuracy.
        
        Args:
            true_action: Actual action taken by partner
        """
        assert len(self.prediction_candidate_list) > 0
        self.tom_confindence_list.append(copy.deepcopy(self.tom_confindence))

        # Update confidence based on prediction accuracy
        for i in range(len(self.partner_type)):
            if self.prediction_candidate_list[-1][i] != true_action:
                self.tom_confindence[i] += self.loss

    def _generate_prediction_candidates(self, round):
        """Generate predictions from all ToM levels using parallel execution.
        
        Args:
            round: Current round number
            
        Returns:
            List of predictions from all ToM levels
        """
        with concurrent.futures.ThreadPoolExecutor() as executor:
            prediction_candidate = list(
                executor.map(
                    lambda tom_level: self._infer_partner_action(round, tom_level),
                    range(len(self.partner)),
                )
            )
        return prediction_candidate

    def _state_to_description(self, round):
        """Generate state description by combining predictions from all ToM levels.
        
        Args:
            round: Current round number
            
        Returns:
            State description string for LLM
        """
        prediction_candidate = self._generate_prediction_candidates(round)
        self.prediction_candidate_list.append(prediction_candidate)

        # Select prediction based on learning algorithm
        if self.alg == "FTL":
            # Follow The Leader: select ToM level with lowest confidence (best performance)
            selected_index = self.tom_confindence.index(min(self.tom_confindence))
            prob = [0] * len(self.tom_confindence)
            prob[selected_index] = 1
            self.prob_list.append(prob)
            selected_prediction = prediction_candidate[selected_index]
        elif self.alg == "Hedge":
            # Hedge algorithm: use softmax weighting based on confidence
            eta = 1
            prob = softmax(self.tom_confindence, eta)
            self.prob_list.append(prob)
            selected_prediction = prediction_candidate[
                np.random.choice(len(self.tom_confindence), p=prob)
            ]
        else:
            raise ValueError("Invalid algorithm")

        self.predicted_partner_action.append(selected_prediction)
        description = f"My partner chooses option {selected_prediction} in this round. "
        return description
