import argparse
import json
import os
import tqdm
from games import Game1, Game2
from LLM_agent.tom_0th_agent import ToM0Agent
from LLM_agent.tom_1st_agent import ToM1Agent
from LLM_agent.tom_2nd_agent import ToM2Agent
from LLM_agent.adaptive_tom_agent import AdaptiveAgent

"""
Entry point for running grid-world coordination benchmarks with LLM-based agents.
"""


def make_agent(
    pid,
    player_id,
    player_type,
    game_name,
    model_name,
    save_path,
    debug_mode,
    horizon,
    add_last_action,
    adaptive_alg,
):
    """
    Create a ToM agent instance for the specified configuration.

    Args:
        pid: Experiment process identifier.
        player_id: Index of the controlled player.
        player_type: Selected agent flavor.
        game_name: Grid-world layout identifier.
        model_name: Backend LLM model name.
        save_path: Directory for persisting logs.
        debug_mode: Whether execution is in debug mode.
        horizon: Maximum number of environment steps.
        add_last_action: Whether to include action history in prompts.
        adaptive_alg: Online learning algorithm for adaptive agents.

    Returns:
        Instantiated agent ready for interaction with the environment.
    """
    agent_mapping = {
        "0th_tom": ToM0Agent,
        "1st_tom": ToM1Agent,
        "2nd_tom": ToM2Agent,
        "adaptive": AdaptiveAgent,
    }
    if player_type not in agent_mapping:
        raise ValueError(f"Unknown agent type: {player_type}")
    if player_type == "adaptive":
        return agent_mapping[player_type](
            alg=adaptive_alg,
            pid=pid,
            player_id=player_id,
            player_type=player_type,
            game_name=game_name,
            model_name=model_name,
            save_path=save_path,
            public_save_path=save_path,
            debug_mode=debug_mode,
            horizon=horizon,
            add_last_action=add_last_action,
        )
    return agent_mapping[player_type](
        pid=pid,
        player_id=player_id,
        player_type=player_type,
        game_name=game_name,
        model_name=model_name,
        save_path=save_path,
        public_save_path=save_path,
        debug_mode=debug_mode,
        horizon=horizon,
        add_last_action=add_last_action,
    )


def run(
    pid,
    player1_type,
    player2_type,
    game_name,
    model_name,
    save_path,
    debug_mode,
    add_last_action,
    horizon,
    adaptive_alg,
):
    """
    Execute one grid-world experiment with the requested configuration.

    Args:
        pid: Experiment process identifier.
        player1_type: Agent type for player 1.
        player2_type: Agent type for player 2.
        game_name: Selected grid-world layout.
        model_name: Backend LLM model name.
        save_path: Directory for persisting logs and metrics.
        debug_mode: Whether to disable persistence for debugging.
        add_last_action: Whether to feed recent actions into prompts.
        horizon: Maximum allowed steps for the rollout.
        adaptive_alg: Learning algorithm for adaptive ToM agents.
    """
    player_types = [player1_type, player2_type]
    player1 = make_agent(
        pid,
        0,
        player1_type,
        game_name,
        model_name,
        save_path,
        debug_mode,
        horizon,
        add_last_action,
        adaptive_alg,
    )
    player2 = make_agent(
        pid,
        1,
        player2_type,
        game_name,
        model_name,
        save_path,
        debug_mode,
        horizon,
        add_last_action,
        adaptive_alg,
    )
    players = [player1, player2]
    env = Game1() if game_name == "game1" else Game2()
    pos, done, info, av_action = env.reset()
    t = 1
    pbar = tqdm.tqdm(total=horizon)
    while not all(done) and t <= horizon:
        print("av_action", av_action)
        prev_pos_1, prev_pos_2 = pos
        env_string = env.render()
        if debug_mode:
            print(env_string)
        else:
            player1.save_string(t, "env", env_string, True)
        joint_action = [None, None]
        for i in range(2):
            if not debug_mode:
                players[i].save_string(None, f"player{i+1}", None, True)
            joint_action[i] = players[i].act(t, pos, av_action, env_string)

        for i in range(2):
            if player_types[i] == "adaptive":
                players[i].update_tom_loss(joint_action[1 - i])
        pos, done, info, av_action = env.step(joint_action)
        player_1_info = {"prev_pos": prev_pos_1, "action": joint_action[0]}
        player_2_info = {"prev_pos": prev_pos_2, "action": joint_action[1]}
        player1.update_memory(player_1_info, player_2_info)
        player2.update_memory(player_2_info, player_1_info)

        pbar.update(1)
        t += 1

    if not debug_mode:
        with open(os.path.join(save_path, "score.txt"), "w") as f:
            f.write(str(t))

        with open(os.path.join(save_path, "game_end.txt"), "w") as f:
            if all(done):
                f.write("True")

        for i in range(len(players)):
            if player_types[i] == "adaptive":
                with open(os.path.join(save_path, f"player{i+1}_loss.txt"), "w") as file:
                    file.write(f"{players[i].tom_loss[0]},{players[i].tom_loss[1]},{players[i].tom_loss[2]}\n")
                with open(os.path.join(save_path, f"player{i+1}_loss_history.txt"), "w") as file:
                    for cs in players[i].tom_loss_list:
                        file.write(f"{cs[0]},{cs[1]},{cs[2]}\n")
                with open(os.path.join(save_path, f"player{i+1}_prob_history.txt"), "w") as file:
                    for p in players[i].prob_list:
                        file.write(f"{p[0]},{p[1]},{p[2]}\n")
                with open(os.path.join(save_path, f"player{i+1}_prediction_candidate_history.txt"), "w") as file:
                    for prediction_candidate in players[i].prediction_candidate_list:
                        file.write(f"{prediction_candidate[0]},{prediction_candidate[1]},{prediction_candidate[2]}\n")

            if player_types[i] in ["adaptive", "1st_tom", "2nd_tom"]:
                partner_action_list = [d["action"] for d in players[i].partner_history]
                with open(os.path.join(save_path, f"player{i+1}_prediction_vs_true_action.txt"), "w") as file:
                    for p_a, true_a in zip(players[i].predicted_partner_action, partner_action_list):
                        file.write(f"{p_a},{true_a}\n")


if __name__ == "__main__":
    """
    Parse command line arguments and trigger a grid-world rollout.
    """
    parser = argparse.ArgumentParser(description="Run grid-world benchmark with a specific model.")

    parser.add_argument(
        "--player1_type",
        type=str,
        choices=[
            "0th_tom",
            "1st_tom",
            "2nd_tom",
            "adaptive",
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
            "adaptive",
        ],
        default="0th_tom",
        help="The type of the player2",
    )

    parser.add_argument(
        "--game_name",
        type=str,
        choices=[
            "game1",
            "game2",
        ],
        default="game1",
        help="The name of the game",
    )
    parser.add_argument(
        "--adaptive_alg",
        type=str,
        default="Hedge",
        help="The learning algorithm of the adaptive agent",
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="llama",
        help="The name of the model to benchmark",
    )
    parser.add_argument("--exp_name", type=str, help="name of the experiment")
    parser.add_argument("--horizon", type=int, default=20, help="Max step for one episode")
    parser.add_argument("--pid", type=int, default=0, help="The pid of the experiment")
    parser.add_argument("--add_last_action", action="store_true", help="Whether add the last actions")
    parser.add_argument("--debug_mode", action="store_true", help="If debug, results will not be saved")

    args = parser.parse_args()

    exp_name = args.exp_name
    horizon = args.horizon
    pid = args.pid
    player1_type = args.player1_type
    player2_type = args.player2_type
    game_name = args.game_name
    model_name = args.model_name
    debug_mode = args.debug_mode
    add_last_action = args.add_last_action
    adaptive_alg = args.adaptive_alg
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

    run(
        pid=pid,
        player1_type=player1_type,
        player2_type=player2_type,
        game_name=game_name,
        model_name=model_name,
        save_path=save_path,
        debug_mode=debug_mode,
        add_last_action=add_last_action,
        horizon=horizon,
        adaptive_alg=adaptive_alg,
    )
