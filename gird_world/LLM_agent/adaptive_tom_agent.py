"""
Adaptive Theory-of-Mind agent that blends predictions from multiple ToM levels.
"""

import concurrent.futures
import copy
import os
import numpy as np
from LLM_agent.base_agent import LLMAgent
from LLM_agent.tom_0th_agent import ToM0Agent
from LLM_agent.tom_1st_agent import ToM1Agent
from LLM_agent.tom_2nd_agent import ToM2Agent


def softmax(x, eta):
    """
    Apply a temperature-scaled softmax transformation.

    Args:
        x: Iterable of scores.
        eta: Temperature parameter.

    Returns:
        Probability distribution over the input vector.
    """
    x = np.array(x)
    exp_x = np.exp(-eta * x)
    return exp_x / exp_x.sum()


class AdaptiveAgent(LLMAgent):
    """
    Learns a distribution over ToM hypotheses using online learning algorithms.
    """

    def __init__(self, alg, **kwargs):
        """
        Initialize inner ToM agents and bookkeeping structures.

        Args:
            alg: Adaptive algorithm identifier (FTL or Hedge).
            **kwargs: Arguments forwarded to LLMAgent.
        """
        super().__init__(**kwargs)
        self.alg = alg
        agent_mapping = [ToM0Agent, ToM1Agent, ToM2Agent]
        self.partner_type = ["0th_tom", "1st_tom", "2nd_tom"]
        partner_save_path = [None, None, None]
        for i, partner_type in enumerate(self.partner_type):
            partner_save_path[i] = os.path.join(self.save_path, f"{self.player_id+1}'s_{partner_type}_partner")
            if not self.debug_mode:
                os.makedirs(partner_save_path[i], exist_ok=True)

        self.partner = [None, None, None]
        for i, partner_type in enumerate(self.partner_type):
            self.partner[i] = agent_mapping[i](
                pid=self.pid,
                player_id=1 - self.player_id,
                player_type=self.partner_type[i],
                game_name=self.game_name,
                model_name=self.model_name,
                save_path=partner_save_path[i],
                public_save_path=self.public_save_path,
                debug_mode=self.debug_mode,
                horizon=self.horizon,
                add_last_action=self.add_last_action,
            )

        self.tom_loss = [0, 0, 0]
        self.tom_loss_list = []
        self.prob_list = []
        self.l = 1
        self.information = "I will provide my observation, my partner's action and my available actions. "
        self._generate_message()
        self.prediction_candidate_list = []

    def update_tom_loss(self, true_action):
        """
        Update cumulative loss for each ToM hypothesis based on observed partner action.

        Args:
            true_action: Action executed by the partner.
        """
        assert len(self.prediction_candidate_list) > 0
        self.tom_loss_list.append(copy.deepcopy(self.tom_loss))
        for i in range(len(self.partner_type)):
            if self.prediction_candidate_list[-1][i] != true_action:
                self.tom_loss[i] += self.l

    def _infer_partner_action(self, step, pos, av_action, env_string, tom_level):
        """
        Predict partner actions using a specific ToM level.

        Args:
            step: Current timestep.
            pos: Tuple of player positions.
            av_action: Available actions for all players.
            env_string: Text render of the current state.
            tom_level: Index of the ToM hypothesis to evaluate.

        Returns:
            Predicted action string for the partner.
        """
        self.partner[tom_level].ego_history = self.partner_history
        self.partner[tom_level].partner_history = self.ego_history
        self.save_string(step, f"inner tom {tom_level} agent", f"time {step}")
        action = self.partner[tom_level].act(step, pos, av_action, env_string)
        return action

    def _generate_prediction_candidates(self, step, pos, av_action, env_string):
        """
        Generate predicted partner actions across all ToM hypotheses.

        Args:
            step: Current timestep.
            pos: Tuple of player positions.
            av_action: Available actions for all players.
            env_string: Text render of the environment.

        Returns:
            List of predicted partner actions, one per ToM level.
        """
        with concurrent.futures.ThreadPoolExecutor() as executor:
            prediction_candidate = list(
                executor.map(
                    lambda tom_level: self._infer_partner_action(step, pos, av_action, env_string, tom_level),
                    range(len(self.partner)),
                )
            )
        return prediction_candidate

    def _state_to_description(self, step, pos, av_action, env_string):
        """
        Compose the prompt incorporating adaptive predictions.

        Args:
            step: Current timestep.
            pos: Tuple of player positions.
            av_action: Available actions for each player.
            env_string: Text environment depiction.

        Returns:
            Prompt string containing the selected partner prediction.
        """
        self.save_string(step, "env", env_string)
        description = "The information of game is as follows.\n"
        description += self._add_history(pos) + "\n"
        prediction_candidate = self._generate_prediction_candidates(step, pos, av_action, env_string)
        self.prediction_candidate_list.append(prediction_candidate)
        if self.alg == "FTL":
            selected_index = self.tom_loss.index(min(self.tom_loss))
            prob = [0] * len(self.tom_loss)
            prob[selected_index] = 1
            self.prob_list.append(prob)
            selected_prediction = prediction_candidate[selected_index]
        elif self.alg == "Hedge":
            eta = 1
            prob = softmax(self.tom_loss, eta)
            self.prob_list.append(prob)
            selected_prediction = prediction_candidate[np.random.choice(len(self.tom_loss), p=prob)]
        else:
            raise ValueError("Invalid algorithm")
        self.predicted_partner_action.append(selected_prediction)
        if self.add_last_action:
            description += (
                f"In this step, {self.player_names[self.partner_player_id]}'s action may be **{selected_prediction}**.\n"
            )
        else:
            description += f"My partner {self.player_names[self.partner_player_id]} is at {pos[self.partner_player_id]}. In this step, {self.player_names[self.partner_player_id]}'s action may be **{selected_prediction}**.\n"
        available_actions = ", ".join(av_action[self.player_id])
        description += f"In this step, my available actions is: [{available_actions}]."
        return description
