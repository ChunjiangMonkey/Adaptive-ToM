from openai import OpenAI, AzureOpenAI
import csv
from tqdm import tqdm
import numpy as np
import re
import sys
import json
import logging
import sys
import pandas as pd
import datetime
import random
import textwrap

from LLM_agent.api_key import (
    openai_api_key,
    openai_base_url,
    llama_api_key,
    llama_base_url,
    qwen_base_url,
    qwen_api_key,
)
from game_prompts.symmetric_room import (
    game_overview_with_counters as symmetric_room_with_counters,
    game_overview_without_counters as symmetric_room_without_counters,
)

import time
import os.path
from fuzzywuzzy import process


game_tips = """
## Game Tips
- Players can only move, turn, and interact with kitchen facilities. They cannot interact with each other.
- Each player can hold only one item at a time. If the player wants to pick up another item, they should put down the item they are holding on an empty Kitchen Counter. 
-  Only when the player holds the plate can they load soup. Once any player is holding a soup, they should deliver it to Delivery Area as soon as possible.
- Player cannot move into a tile occupied by the other player. For example, if player 2 is at (1, 1), player 1 cannot move to (1, 1). 
- Avoiding position conflicts with a teammate is often feasible. However, it can sometimes interrupt interactions with kitchen facilities and slow progress. For example, when a player holding the soup can 'interact with Delivery Area' to get score, they should do so promptly without worrying about their partner.
- Two players cannot swap positions in the same step. For example, consider the case where player 1 is at (2, 1), and player 2 is at (1, 1). If player 1 wants to move to (1, 1) and player 2 wants to move to (2, 1), movement is cancelled due to the collision between the two players. 
- When your target position is temporarily occupied by your partner, staying in place and waiting for them to leave the target location is a reasonable action.
"""

def set_global_seed(seed):
    """
    Set global random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)


set_global_seed(42)


def format_prompt(prompt):
    """
    Format prompt by removing leading whitespace and dedenting.
    
    Args:
        prompt: Raw prompt string
        
    Returns:
        Formatted prompt string
    """
    return textwrap.dedent(prompt).lstrip()


class bcolors:
    """
    ANSI color codes for terminal output formatting.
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
    Manages LLM API calls and handles different model providers.
    """
    def __init__(
        self,
        pid,
        model_name,
        model_type,
        temperature=0.1,
    ):
        """
        Initialize LLM manager with specified model configuration.
        
        Args:
            pid: Process ID
            model_name: Name of the model to use
            model_type: Type of model provider (openai, llama, qwen)
            temperature: Sampling temperature for generation
        """
        self.model_name = model_name
        self.model_type = model_type
        self.temperature = temperature
        
        # Initialize client based on model type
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
        Run inference using OpenAI-compatible API with retry logic.
        
        Args:
            messages: List of message dictionaries for the conversation
            
        Returns:
            Generated response text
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
        return completion.choices[0].message.content


class LLMAgent:
    """
    Base class for LLM-based agents in Overcooked experiments.
    Provides common functionality for all Theory of Mind agents.
    """
    def __init__(
        self,
        pid: int,
        player_id: int,
        player_type: str,
        model_name: str,
        alg: str = None,
        save_path: str = None,
        public_save_path: str = None,
        debug_mode: bool = False,
        cook_time: int = 10,
        add_obj_pos=False,
        layout_name="symmetric_room",
        add_partner_state_for_tom_0=False,
        use_horizon_score=False,
        use_counter=False,
    ):
        """
        Initialize LLM agent with specified configuration.
        
        Args:
            pid: Process ID for logging
            player_id: Player ID (0 or 1)
            player_type: Type of ToM agent (0th_tom, 1st_tom, 2nd_tom, adaptive_tom)
            model_name: Name of the LLM model to use
            alg: Algorithm for adaptive agents (FTL, Hedge)
            save_path: Path to save individual player logs
            public_save_path: Path to save shared logs
            debug_mode: Whether to run in debug mode (no file saving)
            cook_time: Time required to cook soup
            add_obj_pos: Whether to include object positions in descriptions
            layout_name: Name of the game layout
            add_partner_state_for_tom_0: Whether to add partner state for 0th ToM
            use_horizon_score: Whether to use horizon-based scoring
            use_counter: Whether to use kitchen counters in prompts
        """
        # Basic player information
        self.pid = pid
        self.player_id = player_id
        self.partner_player_id = 1 - int(self.player_id)
        self.player_type = player_type
        self.player_names = ["Player 1", "Player 2"]
        
        # History tracking
        self.ego_history = []
        self.partner_history = []
        self.predicted_partner_action = []
        
        # Game configuration
        self.cook_time = cook_time
        self.add_partner_state_for_tom_0 = add_partner_state_for_tom_0
        self.use_horizon_score = use_horizon_score

        # Partner state visibility configuration
        if self.player_type == "0th_tom":
            self.add_partner_state = self.add_partner_state_for_tom_0
        else:
            self.add_partner_state = True
            
        # Additional configuration
        self.add_obj_pos = add_obj_pos
        self.log_dict = {}
        self.layout_name = layout_name
        
        # Counter usage configuration
        self.use_counter = use_counter
            
        # Algorithm and paths
        self.alg = alg
        self.save_path = save_path
        self.public_save_path = public_save_path
        self.debug_mode = debug_mode

        # Model configuration
        self.model_name = model_name
        if "gpt" in self.model_name.lower():
            self.model_type = "openai"
        elif "llama" in self.model_name.lower():
            self.model_type = "llama"
        elif "qwen" in self.model_name.lower():
            self.model_type = "qwen"

        # Initialize LLM manager
        self.llm = LLMManager(
            pid=pid,
            model_name=self.model_name,
            model_type=self.model_type,
        )

        # Action parsing regex
        self.action_regex = r"<action>\s*(.*)</action>"
        
        # Load game rules based on layout
        game_overview_with_counters = symmetric_room_with_counters.format(cook_time=self.cook_time)
        game_overview_without_counters = symmetric_room_without_counters.format(cook_time=self.cook_time)

        # Set game rules and tips based on configuration
        if self.use_counter:
            self.game_rules = format_prompt(game_overview_with_counters)
        else:
            self.game_rules = format_prompt(game_overview_without_counters)

        self.game_tips = format_prompt(game_tips)

        # Cache configuration
        self.use_cache = False
        self.cache = {}

    def _generate_message(self):
        """
        Generate the initial conversation message for the LLM.
        Sets up the system prompt, user prompt, and assistant response.
        """
        llm_system_prompt = (
            "You are a friendly chat assistant who is correct and brief at all times. "
        )
        assistant_response_initial = f"""Got it!"""
        example = f"\n<current task> put onion on pot </current task>\n<reasoning> Because Pot doesn't have any onions, you should prepare some first. Moving to (1, 1) will bring you closer to an postion where you can interact with Onion Dispenser 1, so you should move to (1, 1). </reasoning>\n<action> move to (1, 1) </action> "

        # Generate task prompt based on layout and scoring mode
        if self.use_horizon_score:
            current_task_prompt = "The current task you think you should to complete, such as preparating ingredient, waiting for the soup to cook, preparing plate for delivery, or delivering soup. "

        else:
            current_task_prompt = "The current task you think you should to complete, such as preparating ingredient, waiting for the soup to cook, or delivering soup. "

        # Construct the base prompt with game rules and tips
        base_prompt = f"""I am {self.player_names[self.player_id]} and my partner is {self.player_names[self.partner_player_id]}. We are participating in a cooperative kitchen game similar to Overcooked.\nOur goal is to cook and serve as many onion soups as possible. The rules of the game is as follows.\n{self.game_rules}\nThere are some useful game tips.\n\n{self.game_tips}\nNow, I need you to help me choose an action, so that I can collaborate with my partner to complete the goal more efficiently. I will provide you with the necessary information of the game state for decision-making. To ensure your actions are fully executable, I will provide you with a list of valid actions to choose from, where every action I provide has been validated and is ready to be executed.\nFormat your response as:\n<current task> {current_task_prompt}</current task>\n<reasoning> The reason for your choice of this action.</reasoning>\n<action> The action you choose. You must choose an action from available actions.</action>\nHere is an example:{example}\nGot it?"""

        # Set up message format based on model type
        if self.model_type == "openai" or self.model_type == "ollama" or self.model_type == "vllm":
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
        Abstract method to convert game state to description.
        Must be implemented by subclasses.
        """
        raise NotImplementedError

    def _add_history(self, game_state):
        """
        Add player and facility state information to the description.
        
        Args:
            game_state: Current game state dictionary
            
        Returns:
            str: Formatted description of player and facility states
        """
        ego_player_name = self.player_names[self.player_id]
        partner_player_name = self.player_names[self.partner_player_id]

        # Extract player positions and orientations
        ego_pos = game_state["players"][self.player_id]["position"]
        partner_pos = game_state["players"][self.partner_player_id]["position"]
        ego_orientation = game_state["players"][self.player_id]["orientation"]
        partner_orientation = game_state["players"][self.partner_player_id]["orientation"]
        ego_facing_facility = game_state["players"][self.player_id]["facing_facility"]
        ego_facing_pos = game_state["players"][self.player_id]["facing_pos"]
        partner_facing_facility = game_state["players"][self.partner_player_id]["facing_facility"]
        partner_facing_pos = game_state["players"][self.partner_player_id]["facing_pos"]

        # Process held objects and standardize names
        ego_held_object = game_state["players"][self.player_id]["held_object"]
        if ego_held_object:
            if ego_held_object["name"] == "dish":
                ego_held_object["name"] = "a plate"
            elif ego_held_object["name"] == "soup":
                ego_held_object["name"] = "a soup"
            elif ego_held_object["name"] == "onion":
                ego_held_object["name"] = "an onion"
                
        partner_held_object = game_state["players"][self.partner_player_id]["held_object"]
        if partner_held_object:
            if partner_held_object["name"] == "dish":
                partner_held_object["name"] = "a plate"
            elif partner_held_object["name"] == "soup":
                partner_held_object["name"] = "a soup"
            elif partner_held_object["name"] == "onion":
                partner_held_object["name"] = "an onion"

        # Build player state description
        description = "### Player State"
        description += f"\nIn this step, my position is {ego_pos}. "
        if ego_facing_facility:
                description += f"\nI am facing {ego_facing_facility}."
        if ego_held_object:
                description += f"\nI am holding {ego_held_object['name']}."
        else:
            description += f"\nI am not holding any object."
            
        # Add partner state if configured
        if self.add_partner_state:
            description += f"\nMy partner's position is {partner_pos}. "
            if partner_facing_facility:
                    description += f"\nMy partner is facing {partner_facing_facility}."
            if partner_held_object:
                description += f"\nMy partner is holding {partner_held_object['name']}."
            else:
                description += f"\nMy partner is not holding any object."

        # Add kitchen facility state description
        description += "\n\n### Kitchen Facility State"

        # Add pot information
        for pot_info in game_state["pot"]:
            if pot_info["state"] == "empty":
                description += f"\n{pot_info['name']} is empty. {pot_info['name']} needs 3 more onions to start the cooking process. "
            else:
                soup_type, num_items, cook_time = pot_info["state"]
                if num_items == 1:
                    description += f"\nThere is one {soup_type} on {pot_info['name']}. {pot_info['name']} needs 2 more onions to start the cooking process. "
                elif num_items == 2:
                    description += f"\nThere are {num_items} {soup_type}s on {pot_info['name']}. {pot_info['name']} needs 1 more onion to start the cooking process. "
                else:
                    if cook_time == self.cook_time:
                        description += f"\nThe soup has been cooked on {pot_info['name']}. It needs to be loaded onto the plate as soon as possible. "
                    else:
                        description += f"\n{pot_info['name']} is cooking. The soup needs {self.cook_time - cook_time} more steps to be cooked on {pot_info['name']}. "

        # Add shared kitchen counter information
        for shared_kitchen_counter_info in game_state["shared_kitchen_counter"]:
            if shared_kitchen_counter_info["item"] == "empty":
                description += f"\n{shared_kitchen_counter_info['name']} is empty. Player can place an onion or a plate on it. "
            elif shared_kitchen_counter_info["item"] == "onion":
                description += f"\n{shared_kitchen_counter_info['name']} has an onion. Player can retrieve the onion from it. "
            elif shared_kitchen_counter_info["item"] == "plate":
                description += f"\n{shared_kitchen_counter_info['name']} has a plate. Player can retrieve the plate from it. "
                
        # Add regular kitchen counter information if enabled
        if self.use_counter:
            kitchen_counter_with_onion = [
                kitchen_counter_info["name"]
                for kitchen_counter_info in game_state["kitchen_counter"]
                if kitchen_counter_info["item"] == "onion"
            ]
            kitchen_counter_with_plate = [
                kitchen_counter_info["name"]
                for kitchen_counter_info in game_state["kitchen_counter"]
                if kitchen_counter_info["item"] == "plate"
            ]
            if kitchen_counter_with_onion or kitchen_counter_with_plate:
                if kitchen_counter_with_onion:
                    description += f"\nThe following Kitchen Counters each have one onion:"
                    for kitchen_counter_name in kitchen_counter_with_onion:
                        description += f"\n- {kitchen_counter_name}"
                if kitchen_counter_with_plate:
                    description += f"\nThe following Kitchen Counters each have one plate:"
                    for kitchen_counter_name in kitchen_counter_with_plate:
                        description += f"\n- {kitchen_counter_name}"
            else:
                description += f"\nAll Kitchen Counters are empty."
        return description

    def find_best_match_action(self, response_string, av_action):
        """
        Find the best matching action from LLM response.
        
        Args:
            response_string: Raw response from LLM
            av_action: List of available actions
            
        Returns:
            str: Best matching action from available actions
        """
        match = re.search(self.action_regex, response_string.strip())
        if match:
            selected_match = match.group(1).strip().lower()
            # Try exact substring matching first
            for action in av_action[self.player_id]:
                if selected_match.lower() in action.lower():
                    return action
            # Use fuzzy matching as fallback
            action, score = process.extractOne(selected_match, av_action[self.player_id])
        else:
            # Random action if no match found
            action = np.random.choice(av_action[self.player_id])
        return action

    def act(self, step, pos, av_action, env_string):
        """
        Main action selection method for the agent.
        
        Args:
            step: Current game step
            pos: Current game state
            av_action: Available actions
            env_string: Environment description string
            
        Returns:
            str: Selected action
        """
        # Return immediately if only one action available
        if len(av_action[self.player_id]) == 1:
            return av_action[self.player_id][0]
            
        action = None
        state_description = self._state_to_description(step, pos, av_action, env_string)
        
        # Debug output
        if self.debug_mode:
            print(
                f"{bcolors.HEADER}FOCAL PLAYER: {self.player_names[self.player_id]}{bcolors.ENDC}"
            )
            print(f"{bcolors.FAIL}{state_description}{bcolors.ENDC}")
            
        # Check cache first if enabled
        if self.use_cache and state_description in self.cache.keys():
            response_string = self.cache[state_description]
        else:
            try:
                assert self.message is not None
                messages = self.message + [{"role": "user", "content": state_description}]
                self.save_prompt(step, "action_prompt", messages)
                response_string = self.llm.inference_fn(messages=messages)
                if self.use_cache:
                    self.cache[state_description] = response_string

            except Exception as e:
                action = np.random.choice(av_action[self.player_id])
                print(
                    f"Failed to get response from openai api for player {self.player_id} due to {e}"
                )
                time.sleep(1.0)
                
        # Save response and extract action
        self.save_response(step, "action_response", response_string)
        if self.debug_mode:
            print(f"""{bcolors.OKCYAN}LLM RESPONSE: {response_string}{bcolors.ENDC}""")
        action = self.find_best_match_action(response_string, av_action)
        assert action in av_action[self.player_id]

        if self.debug_mode:
            print(f"{bcolors.FAIL}SELECTED ACTION: {action}{bcolors.ENDC}")

        # Save action to shared log
        if not self.debug_mode:
            self.save_string(None, None, action, save_in_shared_file=True)
        return action

    def update_memory(self, ego_info, partner_info):
        """
        Update agent's memory with new information.
        
        Args:
            ego_info: Information about self
            partner_info: Information about partner
        """
        self.ego_history.append(ego_info)
        self.partner_history.append(partner_info)

    def save_prompt(self, step, title, messages):
        """
        Save prompt messages to log file.
        
        Args:
            step: Current step number
            title: Title for the log entry
            messages: List of message dictionaries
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
        Save LLM response to log file.
        
        Args:
            step: Current step number
            title: Title for the log entry
            response: Response string from LLM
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
        Save arbitrary string to log file.
        
        Args:
            step: Current step number
            title: Title for the log entry
            string: String content to save
            save_in_shared_file: Whether to save to shared log file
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
