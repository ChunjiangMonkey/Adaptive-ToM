import argparse
import copy
import datetime
import json
import os
import pytz
import tqdm
from multiprocessing import Pool
from functools import partial
import numpy as np
import random

# Import environment and agent classes
from overcooked_env.overcooked_grid import OvercookedCoordinationEnv
from LLM_agent.tom_0th_agent import ToM0Agent
from LLM_agent.tom_1st_agent import ToM1Agent
from LLM_agent.tom_2nd_agent import ToM2Agent
from LLM_agent.adaptive_tom_agent import AdaptiveAgent
from rl_agent import make_rl_agent


def save_string(save_path, step, title, string):
    """
    Save string to log file.
    
    Args:
        save_path: Path to save the log file
        step: Current step number
        title: Title for the log entry
        string: Content to save
    """
    file_path = os.path.join(save_path, "env_log.txt")
    with open(file_path, "a") as f:
        if step:
            f.write(f"==== time {step} ====\n")
        if title:
            f.write(f"==== {title} ====\n")
        if string:
            f.write(f"{string}\n")
        f.write("\n")


def run(args):
    """
    Run a single experiment with specified parameters.
    
    Args:
        args: Parsed command line arguments
    """
    # Extract arguments
    pid = args.pid
    player1_type = args.player1_type
    player2_type = args.player2_type
    model_name = args.model_name
    exp_name = args.exp_name
    debug_mode = args.debug_mode
    horizon = args.horizon
    adaptive_alg = args.adaptive_alg
    cook_time = args.cook_time
    add_obj_pos = args.add_obj_pos
    layout_name = "symmetric_room"
    use_score_of_fixed_horizon = args.use_score_of_fixed_horizon
    add_partner_state_for_tom_0 = args.add_partner_state_for_tom_0
    use_horizon_score = args.use_score_of_fixed_horizon
    use_counter = args.use_counter
    player_types = [player1_type, player2_type]

    # Setup save path and save arguments
    save_path = os.path.join(
        "results",
        exp_name,
        f"{player1_type}_vs_{player2_type}_{model_name}",
    )
    if not debug_mode:
        save_path = os.path.join(save_path, f"{pid}")
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, "args.json"), "w") as file:
            json.dump(vars(args), file, indent=4)

    # Initialize environment
    env = OvercookedCoordinationEnv(
        layout_name=layout_name, max_steps=horizon, add_obj_pos=add_obj_pos, use_counter=use_counter
    )

    # Agent mapping for different ToM levels
    agent_mapping = {
        "0th_tom": ToM0Agent,
        "1st_tom": ToM1Agent,
        "2nd_tom": ToM2Agent,
        "adaptive_tom": AdaptiveAgent,
    }
    
    # Initialize Player 1
    if "tom" in player1_type:
        player1 = agent_mapping[player1_type](
            pid=pid,
            player_id=0,
            player_type=player1_type,
            model_name=model_name,
            save_path=save_path,
            public_save_path=save_path,
            debug_mode=debug_mode,
            alg=adaptive_alg,
            cook_time=cook_time,
            add_obj_pos=add_obj_pos,
            layout_name=layout_name,
            add_partner_state_for_tom_0=add_partner_state_for_tom_0,
            use_horizon_score=use_horizon_score,
            use_counter=use_counter,
        )
    else:
        # Initialize RL agent
        mdp = env.mdp
        player1 = make_rl_agent(mdp, 0, layout_name, player1_type)
        
    # Initialize Player 2
    if "tom" in player2_type:
        player2 = agent_mapping[player2_type](
            pid=pid,
            player_id=1,
            player_type=player2_type,
            model_name=model_name,
            save_path=save_path,
            public_save_path=save_path,
            debug_mode=debug_mode,
            alg=adaptive_alg,
            cook_time=cook_time,
            add_obj_pos=add_obj_pos,
            layout_name=layout_name,
            add_partner_state_for_tom_0=add_partner_state_for_tom_0,
            use_horizon_score=use_horizon_score,
            use_counter=use_counter,
        )
    else:
        # Initialize RL agent
        mdp = env.mdp
        player2 = make_rl_agent(mdp, 1, layout_name, player2_type)

    players = [player1, player2]

    # Start game loop
    game_state, av_action = env.reset()
    t = 1
    end_step = [0, 0]
    done = False
    pbar = tqdm.tqdm(total=horizon)
    true_socre = 0
    first_complete_time = -1
    
    while t <= horizon:
        # Render environment and log state
        env_string = env.render()
        env_string += f"\n==== Toal Score: {true_socre} ====\n"
        if debug_mode:
            print(env_string)
        else:
            if "tom" in player1_type:
                player1.save_string(t, "env", env_string, True)
            elif "tom" in player2_type:
                player2.save_string(t, "env", env_string, True)
            else:
                save_string(save_path, t, "env", env_string)
                
        # Get actions from both players
        joint_action = [None, None]
        for i in range(2):
            if not debug_mode:
                if "tom" in player_types[i]:
                    players[i].save_string(None, f"player{i+1}", None, True)
                    action = players[i].act(t, game_state, av_action, env_string)
                    joint_action[i] = env.to_mdp_action[i][action]
                else:
                    # RL agent action
                    mdp_state = env.mdp_state
                    joint_action[i] = players[i].action(mdp_state)
            else:
                if end_step[i] == 0:
                    end_step[i] = t
                joint_action[i] = "stay"

        # Update adaptive ToM loss if applicable
        for i in range(2):
            if player_types[i] == "adaptive_tom":
                players[i].update_tom_loss(joint_action[1 - i], env.to_mdp_action[1 - i])

        # Execute joint action
        game_state, reward, av_action = env.step(joint_action)
        
        # Track first completion time
        if reward > 0 and first_complete_time == -1:
            first_complete_time = t
            with open(os.path.join(save_path, "first_complete_time.txt"), "w") as f:
                f.write(str(first_complete_time))
                
        true_socre += reward
        
        # Update player memory
        player_1_info = {
            "prev_state": game_state["players"][0],
            "action": joint_action[0],
        }
        player_2_info = {
            "prev_state": game_state["players"][1],
            "action": joint_action[1],
        }
        
        # Check termination condition
        if not use_score_of_fixed_horizon:
            done = reward > 0
            if done:
                break
        pbar.update(1)
        t += 1

    # Save final results
    if not debug_mode:
        with open(os.path.join(save_path, "score.txt"), "w") as f:
            if use_score_of_fixed_horizon:
                f.write(str(true_socre))
            else:
                f.write(str(t))

        with open(os.path.join(save_path, "game_end.txt"), "w") as f:
            if done:
                f.write("True")
            else:
                f.write("False")

        # Save adaptive ToM agent statistics
        for i in range(len(players)):
            if player_types[i] == "adaptive_tom":
                with open(os.path.join(save_path, f"player{i+1}_loss.txt"), "w") as file:
                    file.write(f"{players[i].tom_loss[0]},{players[i].tom_loss[1]},{players[i].tom_loss[2]}\n")
                with open(os.path.join(save_path, f"player{i+1}_loss_history.txt"), "w") as file:
                    for cs in players[i].tom_loss_list:
                        file.write(f"{cs[0]},{cs[1]},{cs[2]}\n")
                with open(os.path.join(save_path, f"player{i+1}_prob_history.txt"), "w") as file:
                    for p in players[i].prob_list:
                        file.write(f"{p[0]},{p[1]},{p[2]}\n")
                with open(
                    os.path.join(save_path, f"player{i+1}_prediction_candidate_history.txt"),
                    "w",
                ) as file:
                    for prediction_candidate in players[i].prediction_candidate_list:
                        file.write(f"{prediction_candidate[0]},{prediction_candidate[1]},{prediction_candidate[2]}\n")


if __name__ == "__main__":
    """
    Main entry point for running Overcooked coordination experiments.
    Parses command line arguments and runs the experiment.
    """
    parser = argparse.ArgumentParser(description="Run Overcooked benchmark with a specific model.")

    # Player type arguments
    parser.add_argument(
        "--player1_type",
        type=str,
        choices=[
            "0th_tom",
            "1st_tom",
            "2nd_tom",
            "adaptive_tom",
            "PBT0",
            "PBT1",
            "PBT2",
            "greedy",
        ],
        default="0th_tom",
        help="The type of the player1",
    )
    parser.add_argument(
        "--player2_type",
        type=str,
        choices=[
            "0th_tom",
            "1st_tom",
            "2nd_tom",
            "adaptive_tom",
            "PBT0",
            "PBT1",
            "PBT2",
            "greedy",
        ],
        default="0th_tom",
        help="The type of the player2",
    )

    # Adaptive algorithm argument
    parser.add_argument(
        "--adaptive_alg",
        type=str,
        choices=[
            "FTL",
            "Hedge",
            "None",
        ],
        default="Hedge",
        help="The learning algorithm of the adaptive agent",
    )

    # Model and experiment configuration
    parser.add_argument(
        "--model_name",
        type=str,
        default="llama",
        help="The name of the model to benchmark",
    )
    parser.add_argument("--exp_name", type=str, default="test", help="name of the experiment")
    parser.add_argument("--horizon", type=int, default=100, help="Max step for one episode")
    parser.add_argument("--pid", type=int, default=0, help="The pid of the experiment")
    parser.add_argument("--cook_time", type=int, default=20, help="The cook time of the soup")
    
    # Feature flags
    parser.add_argument(
        "--add_obj_pos",
        action="store_true",
        help="If add obj pos, the agent will add the position of the object to the action description",
    )
    parser.add_argument("--debug_mode", action="store_true", help="If debug, results will not be saved")
    parser.add_argument(
        "--use_score_of_fixed_horizon",
        action="store_true",
        help="Use score of whole one horizon",
    )
    parser.add_argument(
        "--add_partner_state_for_tom_0",
        action="store_true",
        help="Add partner state to the action description for tom_0",
    )
    parser.add_argument(
        "--use_counter",
        action="store_true",
        help="Use counters in prompts",
    )

    args = parser.parse_args()
    run(args)
