import copy
import math
import os
import numpy as np
import concurrent.futures
from LLM_agent.base_agent import LLMAgent
from LLM_agent.tom_0th_agent import ToM0Agent
from LLM_agent.tom_1st_agent import ToM1Agent
from LLM_agent.tom_2nd_agent import ToM2Agent


def softmax(x, eta):
    """
    Compute softmax function for multi-armed bandit algorithm.
    
    Args:
        x: Input values (losses)
        eta: Temperature parameter for softmax
        
    Returns:
        Probability distribution over actions
    """
    x = np.array(x)
    exp_x = np.exp(-eta * x)
    return exp_x / exp_x.sum()


class AdaptiveAgent(LLMAgent):
    """
    Adaptive Theory of Mind agent that maintains multiple ToM levels
    and uses online learning algorithms to select the best one.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Initialize different ToM level agents
        agent_mapping = [ToM0Agent, ToM1Agent, ToM2Agent]
        self.partner_type = ["0th_tom", "1st_tom", "2nd_tom"]
        partner_save_path = [None, None, None]
        
        # Create save paths for each ToM level
        for i, partner_type in enumerate(self.partner_type):
            partner_save_path[i] = os.path.join(
                self.save_path, f"{self.player_id+1}'s_{partner_type}_partner"
            )
            if not self.debug_mode:
                os.makedirs(partner_save_path[i], exist_ok=True)

        # Initialize partner agents for each ToM level
        self.partner = [None, None, None]
        for i, partner_type in enumerate(self.partner_type):
            self.partner[i] = agent_mapping[i](
                pid=self.pid,
                player_id=1 - self.player_id,
                player_type=self.partner_type[i],
                model_name=self.model_name,
                alg=self.alg,
                save_path=partner_save_path[i],
                public_save_path=self.public_save_path,
                debug_mode=self.debug_mode,
                cook_time=self.cook_time,
                add_obj_pos=self.add_obj_pos,
                layout_name=self.layout_name,
                add_partner_state_for_tom_0=self.add_partner_state_for_tom_0,
            )

        # Loss tracking for online learning algorithms
        self.tom_loss = [0, 0, 0]  # Loss for each ToM level
        self.tom_loss_list = []    # History of losses

        # Action observation tracking
        self.obs_action = [0, 0, 0]
        self.obs_action_list = []

        # Probability distribution over ToM levels
        self.prob_list = []

        # Learning rate for loss updates
        self.l = 1
        self.information = "I will provide my observation, my partner's action and my available actions. "
        self._generate_message()
        self.prediction_candidate_list = []

    def update_tom_loss(self, true_action, to_legal_action=None):
        """
        Update loss for each ToM level based on prediction accuracy.
        
        Args:
            true_action: The actual action taken by the partner
            to_legal_action: Optional mapping from predicted to legal actions
        """
        assert len(self.prediction_candidate_list) > 0
        self.tom_loss_list.append(copy.deepcopy(self.tom_loss))
        for i in range(len(self.partner_type)):
            if to_legal_action is not None:
                if to_legal_action[self.prediction_candidate_list[-1][i]] != true_action:
                    self.tom_loss[i] += self.l
            else:
                if self.prediction_candidate_list[-1][i] != true_action:
                    self.tom_loss[i] += self.l

    def _infer_partner_action(self, step, game_state, av_action, env_string, tom_level):
        """
        Infer partner action using a specific ToM level agent.
        
        Args:
            step: Current game step
            game_state: Current game state
            av_action: Available actions
            env_string: Environment description string
            tom_level: ToM level to use for inference
            
        Returns:
            Predicted partner action
        """
        self.partner[tom_level].ego_history = self.partner_history
        self.partner[tom_level].partner_history = self.ego_history
        self.save_string(step, f"inner tom {tom_level} agent", f"time {step}")
        action = self.partner[tom_level].act(step, game_state, av_action, env_string)
        return action

    def _generate_prediction_candidates(self, step, game_state, av_action, env_string):
        """
        Generate action predictions from all ToM levels in parallel.
        
        Args:
            step: Current game step
            game_state: Current game state
            av_action: Available actions
            env_string: Environment description string
            
        Returns:
            List of predicted actions from each ToM level
        """
        with concurrent.futures.ThreadPoolExecutor() as executor:
            prediction_candidate = list(
                executor.map(
                    lambda tom_level: self._infer_partner_action(
                        step, game_state, av_action, env_string, tom_level
                    ),
                    range(len(self.partner)),
                )
            )
        return prediction_candidate

    def _state_to_description(self, step, game_state, av_action, env_string):
        """
        Generate state description with adaptive ToM prediction.
        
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
        
        # Generate predictions from all ToM levels
        prediction_candidate = self._generate_prediction_candidates(
            step, game_state, av_action, env_string
        )
        self.prediction_candidate_list.append(prediction_candidate)
        
        # Select prediction based on algorithm
        if self.alg == "FTL":
            # Follow the Leader: select ToM level with minimum loss
            selected_index = self.tom_loss.index(min(self.tom_loss))
            prob = [0] * len(self.tom_loss)
            prob[selected_index] = 1
            self.prob_list.append(prob)
            selected_prediction = prediction_candidate[selected_index]
        elif self.alg == "Hedge":
            # Hedge algorithm: use softmax over losses
            eta = 1
            prob = softmax(self.tom_loss, eta)
            self.prob_list.append(prob)
            selected_prediction = prediction_candidate[
                np.random.choice(len(self.tom_loss), p=prob)
            ]
        else:
            raise ValueError("Invalid algorithm")
            
        self.predicted_partner_action.append(selected_prediction)
        description += f"\n### Predicted Partner Action\nIn this step, my partner's action is **{selected_prediction}**.\n"
        
        # Format available actions
        sorted_av_action = [
            sorted(av_action_i, key=lambda x: x[0], reverse=True)
            for av_action_i in av_action
        ]
        available_actions = ", ".join(sorted_av_action[self.player_id])
        description += f"**Available Actions**. In this step, my available actions is as follows: [{available_actions}]"
        return description
