import argparse
import copy
import datetime
import json
import os
import numpy as np
import pytz
import tqdm
from multiprocessing import Pool
from functools import partial

from LLM_agent.tom_0th_agent import ToM0Agent
from LLM_agent.tom_1st_agent import ToM1Agent
from LLM_agent.tom_2nd_agent import ToM2Agent
from LLM_agent.adaptive_tom_agent import AdaptiveAgent


def make_agent(
    pid,
    player_id,
    game,
    model_name,
    player_type,
    use_history,
    save_path,
    debug_mode,
    use_memory_one,
    use_non_coordiantion_opening,
    adaptive_alg,
):
    """Factory function to create agents based on player type.

    Args:
        pid: Process ID for the experiment
        player_id: ID of the player (0 or 1)
        game: Game payoff matrix
        model_name: Name of the LLM model to use
        player_type: Type of agent (0th_tom, 1st_tom, 2nd_tom, adaptive)
        use_history: Whether to use full action history
        save_path: Path to save logs
        debug_mode: Whether to run in debug mode
        use_memory_one: Whether to use memory-one setting
        use_non_coordiantion_opening: Whether to use non-coordination opening
        adaptive_alg: Learning algorithm for adaptive agents

    Returns:
        Initialized agent instance

    Raises:
        ValueError: If player_type is not recognized
    """
    agent_mapping = {
        "0th_tom": ToM0Agent,
        "1st_tom": ToM1Agent,
        "2nd_tom": ToM2Agent,
        "adaptive": AdaptiveAgent,
    }

    if player_type in agent_mapping:
        if player_type == "adaptive":
            return agent_mapping[player_type](
                alg=adaptive_alg,
                pid=pid,
                player_id=player_id,
                game=game,
                model_name=model_name,
                player_type=player_type,
                use_history=use_history,
                save_path=save_path,
                public_save_path=save_path,
                debug_mode=debug_mode,
                use_memory_one=use_memory_one,
                use_non_coordiantion_opening=use_non_coordiantion_opening,
            )
        else:
            return agent_mapping[player_type](
                pid=pid,
                player_id=player_id,
                game=game,
                model_name=model_name,
                player_type=player_type,
                use_history=use_history,
                save_path=save_path,
                public_save_path=save_path,
                debug_mode=debug_mode,
                use_memory_one=use_memory_one,
                use_non_coordiantion_opening=use_non_coordiantion_opening,
            )
    else:
        raise ValueError(f"Unknown agent type: {player_type}")


def run(
    pid,
    player1_type,
    player2_type,
    game,
    horizon,
    model_name,
    use_history,
    save_path,
    debug_mode,
    use_memory_one,
    use_non_coordiantion_opening,
    adaptive_alg,
):
    """Main game execution function that runs a coordination game between two agents.

    Args:
        pid: Process ID for the experiment
        player1_type: Type of first player agent
        player2_type: Type of second player agent
        game: Game payoff matrix
        horizon: Number of rounds to play
        model_name: Name of the LLM model to use
        use_history: Whether to use full action history
        save_path: Path to save experiment results
        debug_mode: Whether to run in debug mode
        use_memory_one: Whether to use memory-one setting
        use_non_coordiantion_opening: Whether to use non-coordination opening
        adaptive_alg: Learning algorithm for adaptive agents
    """
    player_types = [player1_type, player2_type]
    players = [None, None]

    # Initialize both players
    for i, player_type in enumerate(player_types):
        players[i] = make_agent(
            pid=pid,
            player_id=i,
            game=game,
            model_name=model_name,
            player_type=player_type,
            use_history=use_history,
            save_path=save_path,
            debug_mode=debug_mode,
            use_memory_one=use_memory_one,
            use_non_coordiantion_opening=use_non_coordiantion_opening,
            adaptive_alg=adaptive_alg,
        )

    # Initialize action history and optional non-coordination opening
    a_history = []
    if use_non_coordiantion_opening:
        action_set = ["J", "F"] if len(game) == 2 else ["J", "F", "T"]
        start_action = np.random.choice(action_set)
        for i in range(len(players)):
            players[i].update_memory(start_action, start_action)

    # Main game loop
    for t in tqdm.tqdm(range(1, horizon + 1)):
        joint_action = [None, None]

        # Log round information
        if not debug_mode:
            players[0].save_string(t, None, None, True)

        # Get actions from both players
        for i in range(len(players)):
            if not debug_mode:
                players[i].save_string(None, f"player{i+1}", None, True)
            joint_action[i] = players[i].act(t)

        # Update game history and player memories
        a_history.append(joint_action)
        for i in range(len(players)):
            players[i].update_memory(joint_action[i], joint_action[1 - i])
            # Update ToM confidence for adaptive agents
            if player_types[i] == "adaptive":
                players[i].update_tom_confidence(joint_action[1 - i])

    # Save game results and agent-specific data
    if not debug_mode:
        # Save action history
        with open(os.path.join(save_path, "action.csv"), "w") as file:
            for row in a_history:
                file.write(",".join(map(str, row)) + "\n")

        # Save agent-specific data
        for i in range(len(players)):
            if player_types[i] == "adaptive":
                # Save confidence scores
                with open(os.path.join(save_path, f"player{i+1}_confidence.csv"), "w") as file:
                    file.write(
                        f"{players[i].tom_confindence[0]},{players[i].tom_confindence[1]},{players[i].tom_confindence[2]}\n"
                    )
                # Save confidence history
                with open(
                    os.path.join(save_path, f"player{i+1}_confidence_history.csv"), "w"
                ) as file:
                    for cs in players[i].tom_confindence_list:
                        file.write(f"{cs[0]},{cs[1]},{cs[2]}\n")
                # Save probability history
                with open(os.path.join(save_path, f"player{i+1}_prob_history.csv"), "w") as file:
                    for p in players[i].prob_list:
                        file.write(f"{p[0]},{p[1]},{p[2]}\n")
                # Save prediction candidates history
                with open(
                    os.path.join(save_path, f"player{i+1}_prediction_candidate_history.csv"), "w"
                ) as file:
                    for prediction_candidate in players[i].prediction_candidate_list:
                        file.write(
                            f"{prediction_candidate[0]},{prediction_candidate[1]},{prediction_candidate[2]}\n"
                        )

            # Save prediction vs true action for ToM agents
            if player_types[i] in ["adaptive", "1st_tom", "2nd_tom"]:
                with open(
                    os.path.join(save_path, f"player{i+1}_prediction_vs_true_action.csv"), "w"
                ) as file:
                    for p_a, true_a in zip(
                        players[i].predicted_partner_action, players[i].partner_action_list[1:]
                    ):
                        file.write(f"{p_a},{true_a}\n")


if __name__ == "__main__":
    """Main entry point for running coordination game experiments.

    Parses command line arguments and runs the coordination game experiment
    with specified agent types and configuration parameters.
    """
    parser = argparse.ArgumentParser(description="Run Matrix Game benchmark with a specific model.")

    # Experiment configuration
    parser.add_argument("--exp_name", type=str, default="run", help="name of the experiment")
    parser.add_argument("--pid", type=int, default=0, help="The pid of the experiment")

    # Player configuration
    parser.add_argument(
        "--player1_type",
        type=str,
        choices=["0th_tom", "1st_tom", "2nd_tom", "adaptive"],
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
            "adaptive",
        ],
        default="0th_tom",
        help="The type of the player2",
    )
    parser.add_argument(
        "--adaptive_alg",
        type=str,
        choices=[
            "FTL",
            "Hedge",
        ],
        default="Hedge",
        help="The learning algorithm of the adaptive agent",
    )

    # Game configuration
    parser.add_argument("--horizon", type=int, default=20, help="Max step for one episode")
    parser.add_argument(
        "--model_name",
        type=str,
        default="llama",
        help="The name of the model to benchmark",
    )

    # Experimental settings
    parser.add_argument(
        "--use_history",
        action="store_true",
        help="Whether use history to infer the partner's action",
    )
    parser.add_argument(
        "--debug_mode", action="store_true", help="If debug, results will not be saved"
    )
    parser.add_argument(
        "--use_player_id_as_name", action="store_true", help="Whether use player id as name"
    )
    parser.add_argument(
        "--use_non_coordiantion_opening",
        action="store_true",
        help="Whether use non-coordination opening",
    )
    parser.add_argument(
        "--memory_setting",
        type=str,
        default="memory_one",
        choices=["memory_one", "memory_N"],
        help="Whether use Memory-one setting",
    )
    parser.add_argument(
        "--use_3_action",
        action="store_true",
        help="Whether use 3-action setting, if not, use 2-action setting",
    )
    args = parser.parse_args()

    # Parse command line arguments
    exp_name = args.exp_name
    pid = args.pid
    player1_type = args.player1_type
    player2_type = args.player2_type

    # Set up game matrix based on action setting
    if args.use_3_action:
        game = [[0, 5, 5], [5, 0, 5], [5, 5, 0]]
    else:
        game = [[0, 5], [5, 0]]

    horizon = args.horizon
    model_name = args.model_name
    use_history = args.use_history
    debug_mode = args.debug_mode
    memory_setting = args.memory_setting
    use_memory_one = memory_setting == "memory_one"
    use_non_coordiantion_opening = args.use_non_coordiantion_opening
    adaptive_alg = args.adaptive_alg

    # Set up save path and create directories
    save_path = os.path.join(
        "results",
        exp_name,
        f"{player1_type}_vs_{player2_type}_{model_name}{'_use_history' if use_history else ''}{'_use_memory_one' if use_memory_one else ''}{'_use_non_coordiantion_opening' if use_non_coordiantion_opening else ''}",
    )

    if not debug_mode:
        save_path = os.path.join(save_path, f"{pid}")
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, "args.json"), "w") as file:
            json.dump(vars(args), file, indent=4)
    # Run the experiment
    run(
        pid=pid,
        player1_type=player1_type,
        player2_type=player2_type,
        game=game,
        horizon=horizon,
        model_name=model_name,
        use_history=use_history,
        save_path=save_path,
        debug_mode=debug_mode,
        use_memory_one=use_memory_one,
        use_non_coordiantion_opening=use_non_coordiantion_opening,
        adaptive_alg=adaptive_alg,
    )
