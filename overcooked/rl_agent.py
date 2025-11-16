import numpy as np
import tensorflow as tf
from tensorflow.python.saved_model import tag_constants
import os
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from overcooked_ai_py.mdp.actions import Direction, Action
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState
from overcooked_ai_py.agents.agent import GreedyHumanModel, RandomAgent
from overcooked_ai_py.agents.agent import AgentFromPolicy
from overcooked_ai_py.planning.planners import MediumLevelPlanner, NO_COUNTERS_PARAMS
from overcooked_ai_py.utils import load_pickle, load_dict_from_file
from collections import defaultdict
from collections import defaultdict, namedtuple
from typing import Union


def make_rl_agent(mdp, player_id, layout_name, player_type):
    if player_type == "random":
        player = RandomAgent()
        player.set_mdp(mdp)
        player.set_agent_index(player_id)
    elif player_type == "greedy":
        MLAM_PARAMS = {
            "start_orientations": False,
            "wait_allowed": True,
            "counter_goals": [],
            "counter_drop": [],
            "counter_pickup": [],
            "same_motion_goals": True,
        }

        counter_locations = mdp.get_counter_locations()
        MLAM_PARAMS["counter_goals"] = counter_locations
        MLAM_PARAMS["counter_drop"] = counter_locations
        MLAM_PARAMS["counter_pickup"] = counter_locations
        mlam = MediumLevelPlanner.from_pickle_or_compute(
            mdp, MLAM_PARAMS, force_compute=True
        )
        player = GreedyHumanModel(mlam)
        player.set_mdp(mdp)
        player.set_agent_index(player_id)

    elif player_type in ["PBT0", "PBT1", "PBT2"]:
        agent_path = f"model/{layout_name}/{player_type}"
        config = load_dict_from_file(agent_path + "/params.txt")
        player = get_agent_from_saved_model(agent_path, config["sim_threads"])
        player.set_mdp(mdp)
        player.set_agent_index(player_id)
    else:
        raise ValueError(
            f"Invalid player_type: '{player_type}'. Expected one of ['PBT0', 'PBT1', 'PBT2']."
        )

    return player

### inherit for RL agents
def get_agent_from_saved_model(save_dir, sim_threads):
    """Get Agent corresponding to a saved model"""
    # NOTE: Could remove dependency on sim_threads if get the sim_threads from config or dummy env
    state_policy, processed_obs_policy = get_model_policy_from_saved_model(
        save_dir, sim_threads
    )
    return AgentFromPolicy(state_policy, processed_obs_policy)


def get_model_policy_from_saved_model(save_dir, sim_threads):
    """Get a policy function from a saved model"""
    if tf.__version__.startswith("1"):
        predictor = tf.contrib.predictor.from_saved_model(save_dir)
        step_fn = lambda obs: predictor({"obs": obs})["action_probs"]
    elif tf.__version__.startswith("2"):
        model = tf.saved_model.load(export_dir=save_dir, tags=[tag_constants.SERVING])
        predictor = model.signatures["serving_default"]
        step_fn = lambda obs: predictor(
            **{"obs": tf.convert_to_tensor(obs, dtype=tf.float32)}
        )["action_probs"]
    return get_model_policy(step_fn, sim_threads)


def get_model_policy(step_fn, sim_threads, is_joint_action=False):
    def encoded_state_policy(observations, stochastic=True, return_action_probs=False):
        """Takes in SIM_THREADS many losslessly encoded states and returns corresponding actions"""
        action_probs_n = step_fn(observations)

        if return_action_probs:
            return action_probs_n

        if stochastic:
            action_idxs = [
                np.random.choice(len(Action.ALL_ACTIONS), p=action_probs)
                for action_probs in action_probs_n
            ]
        else:
            action_idxs = [np.argmax(action_probs) for action_probs in action_probs_n]

        return np.array(action_idxs)

    def state_policy(
        mdp_state, mdp, agent_index, stochastic=True, return_action_probs=False
    ):
        """Takes in a Overcooked state object and returns the corresponding action"""
        obs = mdp.lossless_state_encoding(mdp_state)[agent_index]
        padded_obs = np.array([obs] + [np.zeros(obs.shape)] * (sim_threads - 1))

        action_probs = step_fn(padded_obs)[0]  # Discards all padding predictions
        if isinstance(action_probs, tf.Tensor):
            action_probs = action_probs.numpy()

        if return_action_probs:
            return action_probs

        if stochastic:
            action_idx = np.random.choice(len(action_probs), p=action_probs)
        else:
            action_idx = np.argmax(action_probs)

        if is_joint_action:
            action_idxs = Action.INDEX_TO_ACTION_INDEX_PAIRS[action_idx]
            joint_action = [Action.INDEX_TO_ACTION[i] for i in action_idxs]
            return joint_action

        return Action.INDEX_TO_ACTION[action_idx]

    return state_policy, encoded_state_policy