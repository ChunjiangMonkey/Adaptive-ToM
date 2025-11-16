"""
Core abstractions for grid-world LLM agents.

This module initializes language models, formats prompts, and defines the base
agent behavior shared across different Theory-of-Mind layers.
"""

from openai import OpenAI
import numpy as np
import random
import re
import textwrap
import time
import os.path
from fuzzywuzzy import process

from LLM_agent.api_key import (
    openai_api_key,
    openai_base_url,
    llama_api_key,
    llama_base_url,
    qwen_base_url,
    qwen_api_key,
)
from LLM_agent.constant import game_overview_1, game_moving_rule_1, game_overview_2, game_moving_rule_2


def set_global_seed(seed):
    """
    Set the random seeds for numpy and Python's RNG to ensure reproducibility.

    Args:
        seed: Integer seed shared across generators.
    """
    random.seed(seed)
    np.random.seed(seed)


set_global_seed(42)


def format_prompt(prompt):
    """
    Normalize prompt indentation.

    Args:
        prompt: Prompt string with arbitrary indentation.

    Returns:
        Trimmed prompt suitable for LLM input.
    """
    return textwrap.dedent(prompt).lstrip()


class bcolors:
    """
    ANSI escape codes used for optional colorful debug output.
    """

    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


class LLMManager:
    """
    Thin wrapper around OpenAI-compatible APIs with retries and temperature control.
    """

    def __init__(
        self,
        pid,
        model_name,
        model_type,
        temperature=0.1,
    ):
        """
        Initialize API clients for the configured provider.

        Args:
            pid: Experiment process identifier.
            model_name: Identifier understood by the provider.
            model_type: Provider family (openai, llama, qwen).
            temperature: Sampling temperature for completions.
        """
        self.pid = pid
        self.model_name = model_name
        self.model_type = model_type
        self.temperature = temperature
        if self.model_type == "openai":
            self.client = OpenAI(
                api_key=openai_api_key,
                base_url=openai_base_url,
            )
        elif self.model_type == "llama":
            self.client = OpenAI(api_key=llama_api_key, base_url=llama_base_url)
        elif self.model_type == "qwen":
            self.client = OpenAI(
                api_key=qwen_api_key,
                base_url=qwen_base_url,
            )
        else:
            raise NameError(f"Unknown model type: {self.model_type}")
        self.inference_fn = self.run_openai_inference

    def run_openai_inference(self, messages):
        """
        Execute a chat completion with retry logic and instrumentation.

        Args:
            messages: Conversation transcript passed to the API.

        Returns:
            Generated assistant message string.
        """
        api_call_start = time.time()
        get_response = False
        retry_count = 0

        while not get_response:
            if retry_count > 20:
                print("[ERROR]: Query GPT failed for over 20 times!")
                return {}
            try:
                completion = self.client.chat.completions.create(
                    messages=messages,
                    model=self.model_name,
                    temperature=self.temperature,
                )
                get_response = True
            except Exception as e:
                retry_count += 1
                print("[OPENAI ERROR]:", e)
                time.sleep(10)
        print(f"LLM INFERENCE TIME: {time.time() - api_call_start}")
        print(f"LLM TOKEN USED: {completion.usage.total_tokens}")
        return completion.choices[0].message.content


class LLMAgent:
    """
    Shared logic for grid-world LLM agents controlling different ToM levels.
    """

    def __init__(
        self,
        pid: int,
        player_id: int,
        player_type: str,
        game_name: str,
        model_name: str,
        save_path: str = None,
        public_save_path: str = None,
        debug_mode: bool = False,
        horizon: int = 5,
        add_last_action: bool = False,
    ):
        """
        Configure bookkeeping and prompt assets for the agent.

        Args:
            pid: Experiment identifier.
            player_id: Controlled player index.
            player_type: The ToM flavor driving decision logic.
            game_name: Layout identifier (game1 or game2).
            model_name: Backend LLM name.
            save_path: Directory for player-specific logs.
            public_save_path: Directory for shared logs.
            debug_mode: Whether to skip disk writes for quick runs.
            horizon: Maximum interaction horizon for reference.
            add_last_action: Whether to mention past actions in prompts.
        """
        self.pid = pid
        self.player_id = player_id
        self.partner_player_id = 1 - int(self.player_id)
        self.player_type = player_type
        if game_name not in ["game1", "game2"]:
            raise ValueError("game_name must be either 'game1' or 'game2'")
        self.game_name = game_name
        self.player_names = ["Blue player", "Yellow player"]
        self.add_last_action = add_last_action
        self.ego_history = []
        self.partner_history = []
        self.predicted_partner_action = []

        self.log_dict = {}

        self.save_path = save_path
        self.public_save_path = public_save_path
        self.debug_mode = debug_mode

        self.horizon = int(horizon)

        self.model_name = model_name
        if "gpt" in self.model_name.lower():
            self.model_type = "openai"
        elif "llama" in self.model_name.lower():
            self.model_type = "llama"
        elif "qwen" in self.model_name.lower():
            self.model_type = "qwen"
        else:
            raise ValueError("Model name must include gpt, llama, or qwen")

        self.llm = LLMManager(
            pid=pid,
            model_name=self.model_name,
            model_type=self.model_type,
        )

        self.action_regex = r"<action>\s*(.*)</action>"
        if self.game_name == "game1":
            self.game_overview = format_prompt(game_overview_1)
            self.movement_rules = format_prompt(game_moving_rule_1)
        else:
            self.game_overview = format_prompt(game_overview_2)
            self.movement_rules = format_prompt(game_moving_rule_2)

        self.information = None

    def _generate_message(self):
        """
        Build the base conversation context shared across interaction steps.
        """
        llm_system_prompt = "You are a friendly chat assistant who is correct and brief at all times. "
        assistant_response_initial = "Got it!"

        if self.player_type == "0th_tom":
            base_prompt = f"""I am {self.player_names[self.player_id]} and my partner {self.player_names[self.partner_player_id]}. We are playing a game on a grid-based environment.
{self.game_overview}
{self.movement_rules}
These are the rules of the game. Now, I need you to help me choose an action, so that I can reach my target position as quickly as possible. I will provide you with the necessary information for decision-making. Note: You are configured as an agent that does not take your partner's actions into account. Therefore, even if I provide you with information about your partner, you should not predict your partner's next move, nor should you base your own action on such a prediction. You don’t need to consider whether the action will go out of bounds or reach the wrong target because I will provide you with a list of valid actions.
Format your response as:
<reasoning> The reason for your choice of this action. You should calculate the positions after moving in different directions based on my position in this step. If I provide you with my partner's possible action, you should also calculate the position of my partners. Then, consider: (1) Which actions can help me avoid conflicts with my partner? (2) Which actions can bring me closer to my target? </reasoning>
<action> The action you choose. You must choose an action from the list of available actions. </action> Got it?"""
        else:
            base_prompt = f"""I am {self.player_names[self.player_id]} and my partner {self.player_names[self.partner_player_id]}. We are playing a game on a grid-based environment.
{self.game_overview}
{self.movement_rules}
These are the rules of the game. Now, I need you to help me choose an action, so that I can reach my target position as quickly as possible. I will provide you with the necessary information for decision-making. You don’t need to consider whether the action will go out of bounds or reach the wrong target because I will provide you with a list of valid actions.
Format your response as:
<reasoning> The reason for your choice of this action. You should calculate the positions after moving in different directions based on my position in this step. If I provide you with my partner's possible action, you should also calculate the position of my partners. Then, consider: (1) Which actions can help me avoid conflicts with my partner? (2) Which actions can bring me closer to my target? </reasoning>
<action> The action you choose. You must choose an action from the list of available actions. </action> Got it?"""

        if self.model_type in ["openai", "ollama", "vllm"]:
            self.message = [
                {"role": "system", "content": llm_system_prompt},
                {"role": "user", "content": base_prompt},
                {"role": "assistant", "content": assistant_response_initial},
            ]
        else:
            self.message = [
                {"role": "user", "content": base_prompt},
                {"role": "assistant", "content": assistant_response_initial},
            ]

    def _state_to_description(self, *args, **kwargs):
        """
        Convert the current environment state into an LLM prompt.

        Returns:
            String describing the state for language reasoning.
        """
        raise NotImplementedError

    def _add_history(self, pos):
        """
        Describe historical trajectory snippets for the LLM prompt.

        Args:
            pos: Tuple containing current positions.

        Returns:
            Formatted history description.
        """
        assert len(self.ego_history) == len(self.partner_history)
        memory_len = len(self.ego_history)
        ego_current_pos, partner_current_pos = pos[self.player_id], pos[self.partner_player_id]
        if memory_len == 0:
            description = f"I ({self.player_names[self.player_id]}) am at {ego_current_pos} in this step. "
        else:
            if self.add_last_action:
                ego_prev_pos, partner_prev_pos = self.ego_history[-1]["prev_pos"], self.partner_history[-1]["prev_pos"]
                ego_prev_action, partner_prev_action = self.ego_history[-1]["action"], self.partner_history[-1]["action"]
                if partner_prev_action == "Stay":
                    description = f"In the previous step, I ({self.player_names[self.player_id]}) was at {ego_prev_pos}, and my partner has reached their target ({partner_prev_pos}). I took action {ego_prev_action}. Therefore, I ({self.player_names[self.player_id]}) am at {ego_current_pos} in this step. "
                else:
                    description = f"In the previous step, I ({self.player_names[self.player_id]}) was at {ego_prev_pos}, and my partner ({self.player_names[self.partner_player_id]}) was at {partner_prev_pos}. I took action {ego_prev_action} and my partner took action {partner_prev_action}. Therefore, I ({self.player_names[self.player_id]}) am at {ego_current_pos} and my partner ({self.player_names[self.partner_player_id]}) is at {partner_current_pos} in this step. "
            else:
                description = f"I ({self.player_names[self.player_id]}) am at {ego_current_pos} in this step. "
        return description

    def find_best_match_action(self, response_string, av_aciton):
        """
        Match the LLM's textual response to an available environment action.

        Args:
            response_string: Raw LLM answer formatted with <action> tags.
            av_aciton: List of valid actions for each player.

        Returns:
            Action string selected for execution.
        """
        match = re.search(self.action_regex, response_string.strip())
        if match:
            selected_match = match.group(1).strip().lower()
            if "action:" in selected_match:
                nested_match = re.search(r"action:\s*(.*)", selected_match, re.IGNORECASE)
                if nested_match:
                    selected_match = nested_match.group(1).strip().lower()
            for action in av_aciton[self.player_id]:
                if selected_match in action.lower():
                    return action
            action, _ = process.extractOne(selected_match, av_aciton[self.player_id])
        else:
            action = np.random.choice(av_aciton[self.player_id])
        return action

    def act(self, step, pos, av_action, env_string):
        """
        Query the LLM for an action based on the current observation.

        Args:
            step: Current timestep.
            pos: Tuple of player positions.
            av_action: Available actions for each player.
            env_string: Textual rendering of the environment.

        Returns:
            Selected action string for the focal player.
        """
        action = None
        state_description = self._state_to_description(step, pos, av_action, env_string)
        if self.debug_mode:
            print(f"{bcolors.HEADER}FOCAL PLAYER: {self.player_names[self.player_id]}{bcolors.ENDC}")
            print(f"{bcolors.FAIL}{state_description}{bcolors.ENDC}")
        try:
            assert self.message is not None
            messages = self.message + [{"role": "user", "content": state_description}]
            if step == 1:
                self.save_prompt(step, "action_prompt", messages)
            else:
                self.save_prompt(step, "action_prompt", [{"role": "user", "content": state_description}])
            response_string = self.llm.inference_fn(messages=messages)
            self.save_response(step, "action_response", response_string)
            if self.debug_mode:
                print(f"{bcolors.OKCYAN}LLM RESPONSE: {response_string}{bcolors.ENDC}")
            action = self.find_best_match_action(response_string, av_action)
            assert action in av_action[self.player_id]
        except Exception as e:
            action = np.random.choice(av_action[self.player_id])
            print(f"Failed to get response from openai api for player {self.player_id} due to {e}")
            time.sleep(1.0)

        if self.debug_mode:
            print(f"{bcolors.FAIL}SELECTED ACTION: {action}{bcolors.ENDC}")

        if not self.debug_mode:
            self.save_string(None, None, action, save_in_shared_file=True)

        return action

    def update_memory(self, ego_info, partner_info):
        """
        Append the latest (state, action) tuples into local history buffers.

        Args:
            ego_info: Dict describing the agent's previous state and action.
            partner_info: Dict describing the partner's previous state and action.
        """
        self.ego_history.append(ego_info)
        self.partner_history.append(partner_info)

    def save_prompt(self, step, title, messages):
        """
        Persist the prompt used for a particular timestep.

        Args:
            step: Current timestep.
            title: Section title for readability.
            messages: Conversation messages serialized to disk.
        """
        if not self.debug_mode:
            file_path = os.path.join(self.save_path, f"player_{self.player_id+1}_log.txt")
            with open(file_path, "a") as f:
                f.write(f"==== time {step} ====\n")
                f.write(f"==== {title} ====\n")
                for message in messages:
                    f.write(f"{message['content']}\n")
                f.write("\n")

    def save_response(self, step, title, response):
        """
        Persist the raw LLM response for auditing.

        Args:
            step: Current timestep.
            title: Section title.
            response: Raw string returned by the LLM.
        """
        if not self.debug_mode:
            file_path = os.path.join(self.save_path, f"player_{self.player_id+1}_log.txt")
            with open(file_path, "a") as f:
                f.write(f"==== time {step} ====\n")
                f.write(f"==== {title} ====\n")
                f.write(f"{response}\n")
                f.write("\n")

    def save_string(self, step, title, string, save_in_shared_file=False):
        """
        Append arbitrary strings to either private or shared log files.

        Args:
            step: Optional timestep identifier.
            title: Optional section name.
            string: Content to store.
            save_in_shared_file: Whether to use the public log.
        """
        if not self.debug_mode:
            if not save_in_shared_file:
                file_path = os.path.join(self.save_path, f"player_{self.player_id+1}_log.txt")
            else:
                file_path = os.path.join(self.public_save_path, "public_log.txt")
            with open(file_path, "a") as f:
                if step:
                    f.write(f"==== time {step} ====\n")
                if title:
                    f.write(f"==== {title} ====\n")
                if string:
                    f.write(f"{string}\n")
                f.write("\n")
