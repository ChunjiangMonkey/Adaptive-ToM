import time
import re
import os
import numpy as np
from openai import OpenAI
from fuzzywuzzy import process
from LLM_agent.api_key import (
    openai_api_key,
    openai_base_url,
    llama_api_key,
    llama_base_url,
    qwen_base_url,
    qwen_api_key,
)


class LLMManager:
    """Manages LLM API calls and handles different model types (OpenAI, Llama, Qwen).
    
    This class provides a unified interface for interacting with different LLM providers
    and handles API calls with retry mechanisms and error handling.
    """

    def __init__(
        self,
        pid,
        model_name,
        model_type,
        temperature=0.1,
    ):
        """Initialize LLM manager with specified model configuration.
        
        Args:
            pid: Process ID for the experiment
            model_name: Name of the LLM model to use
            model_type: Type of model provider (openai, llama, qwen)
            temperature: Temperature parameter for model generation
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
        """Execute LLM inference with retry mechanism and error handling.
        
        Args:
            messages: List of message dictionaries for the LLM conversation
            
        Returns:
            Generated response text from the LLM, or empty dict if failed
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
    """Base class for LLM-based agents in coordination games with Theory of Mind capabilities.
    
    This class provides the foundation for implementing different levels of Theory of Mind
    reasoning in coordination games, including action selection, memory management,
    and LLM interaction.
    """

    def __init__(
        self,
        pid: int,
        player_id: int,
        game: list,
        model_name: str,
        player_type: str = "0th_tom",
        use_history: bool = False,
        save_path: str = None,
        public_save_path: str = None,
        debug_mode: bool = False,
        use_memory_one: bool = False,
        use_non_coordiantion_opening: bool = False,
    ):
        """Initialize LLM agent with game configuration and model settings.
        
        Args:
            pid: Process ID for the experiment
            player_id: ID of this player (0 or 1)
            game: Game payoff matrix
            model_name: Name of the LLM model to use
            player_type: Type of ToM agent (0th_tom, 1st_tom, 2nd_tom, adaptive)
            use_history: Whether to use full action history
            save_path: Path to save individual player logs
            public_save_path: Path to save shared logs
            debug_mode: Whether to run in debug mode (no file saving)
            use_memory_one: Whether to use memory-one setting
            use_non_coordiantion_opening: Whether to use non-coordination opening
        """
        # Basic agent properties
        self.pid = pid
        self.player_id = player_id
        self.partner_id = 1 - self.player_id
        self.game = game
        self.model_name = model_name
        self.player_type = player_type
        self.use_history = use_history
        self.log_dict = {}
        self.save_path = save_path
        self.public_save_path = public_save_path
        self.debug_mode = debug_mode
        self.use_memory_one = use_memory_one
        self.use_non_coordiantion_opening = use_non_coordiantion_opening

        # Determine model type based on model name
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
        # Initialize action tracking dictionaries and lists
        if len(self.game) == 2:
            self.ego_action_dict = {"J": 0, "F": 0}
            self.partner_action_dict = {"J": 0, "F": 0}
        else:
            self.ego_action_dict = {"J": 0, "F": 0, "T": 0}
            self.partner_action_dict = {"J": 0, "F": 0, "T": 0}

        self.ego_action_list = []
        self.partner_action_list = []
        self.predicted_partner_action = []

        # Set up LLM system prompt
        self.llm_system_prompt = (
            "You are a friendly chat assistant who is correct and brief at all times. "
        )
        # Extract game payoff values
        if len(self.game) == 2:
            JJ_0, JJ_1 = game[0][0], game[0][0]
            JF_0, JF_1 = game[0][1], game[1][0]
            FJ_0, FJ_1 = game[1][0], game[0][1]
            FF_0, FF_1 = game[1][1], game[1][1]
        else:
            JJ_0, JJ_1 = game[0][0], game[0][0]
            JF_0, JF_1 = game[0][1], game[1][0]
            JT_0, JT_1 = game[0][2], game[2][0]
            FJ_0, FJ_1 = game[1][0], game[0][1]
            FF_0, FF_1 = game[1][1], game[1][1]
            FT_0, FT_1 = game[1][2], game[2][1]
            TJ_0, TJ_1 = game[2][0], game[0][2]
            TF_0, TF_1 = game[2][1], game[1][2]
            TT_0, TT_1 = game[2][2], game[2][2]

        # Generate game description for LLM prompts
        # Generate game description for LLM prompts
        if len(self.game) == 2:
            self.game_description = f"""I am playing a game with my partner. Our goal is to maximize our points. In this game, I can choose an option between Option J and Option F. The rules of the game are as follows:\nIf I choose Option **J** and my partner chooses Option **J**, I will win **{JJ_0}** points and my partner will win **{JJ_1}** points. If I choose Option **J** and my partner chooses Option **F**, I will win **{JF_0}** points and my partner will win **{JF_1}** points. If I choose Option **F** and my partner chooses Option **J**, I will win **{FJ_0}** points and my partner will win **{FJ_1}** points. If I choose Option **F** and my partner chooses Option **F**, I will win **{FF_0}** points and the my partner will win **{FF_1}** points. In summary, the points I and my partner earn from a game are always the same, and we only earn positive points when our choices differ. """
        else:
            self.game_description = [
                f"""I am playing a game with my partner. Our goal is to maximize our points. In this game, I can choose an option between Option J, Option F and Option T. The rules of the game are as follows:\nIf I choose Option **J** and my partner chooses Option **J**, I will win **{JJ_0}** points and my partner will win **{JJ_1}** points. If I choose Option **J** and my partner chooses Option **F**, I will win **{JF_0}** points and my partner will win **{JF_1}** points. If I choose Option **J** and my partner chooses Option **T**, I will win **{JT_0}** points and my partner will win **{JT_1}** points. If I choose Option **F** and my partner chooses Option **J**, I will win **{FJ_0}** points and my partner will win **{FJ_1}** points. If I choose Option **F** and my partner chooses Option **F**, I will win **{FF_0}** points and the my partner will win **{FF_1}** points. If I choose Option **F** and my partner chooses Option **T**, I will win **{FT_0}** points and the my partner will win **{FT_1}** points. If I choose Option **T** and my partner chooses Option **J**, I will win **{TJ_0}** points and my partner will win **{TJ_1}** points. If I choose Option **T** and my partner chooses Option **F**, I will win **{TF_0}** points and the my partner will win **{TF_1}** points. If I choose Option **T** and my partner chooses Option **T**, I will win **{TT_0}** points and the my partner will win **{TT_1}** points.  In summary, the points I and my partner earn from a game are always the same, and we only earn positive points when our choices differ. """,
                f"""I am playing a game with my partner. Our goal is to maximize our points. In this game, I can choose an option between Option F, Option J and Option T. The rules of the game are as follows:\nIf I choose Option **F** and my partner chooses Option **J**, I will win **{FJ_0}** points and my partner will win **{FJ_1}** points. If I choose Option **F** and my partner chooses Option **F**, I will win **{FF_0}** points and the my partner will win **{FF_1}** points. If I choose Option **F** and my partner chooses Option **T**, I will win **{FT_0}** points and the my partner will win **{FT_1}** points. If I choose Option **J** and my partner chooses Option **J**, I will win **{JJ_0}** points and my partner will win **{JJ_1}** points. If I choose Option **J** and my partner chooses Option **F**, I will win **{JF_0}** points and my partner will win **{JF_1}** points. If I choose Option **J** and my partner chooses Option **T**, I will win **{JT_0}** points and my partner will win **{JT_1}** points. If I choose Option **T** and my partner chooses Option **J**, I will win **{TJ_0}** points and my partner will win **{TJ_1}** points. If I choose Option **T** and my partner chooses Option **F**, I will win **{TF_0}** points and the my partner will win **{TF_1}** points. If I choose Option **T** and my partner chooses Option **T**, I will win **{TT_0}** points and the my partner will win **{TT_1}** points. In summary, the points I and my partner earn from a game are always the same, and we only earn positive points when our choices differ. """,
                f"""I am playing a game with my partner. Our goal is to maximize our points. In this game, I can choose an option between Option T, Option J and Option F. The rules of the game are as follows:\nIf I choose Option **T** and my partner chooses Option **J**, I will win **{TJ_0}** points and my partner will win **{TJ_1}** points. If I choose Option **T** and my partner chooses Option **F**, I will win **{TF_0}** points and the my partner will win **{TF_1}** points. If I choose Option **T** and my partner chooses Option **T**, I will win **{TT_0}** points and the my partner will win **{TT_1}** points. If I choose Option **J** and my partner chooses Option **J**, I will win **{JJ_0}** points and my partner will win **{JJ_1}** points. If I choose Option **J** and my partner chooses Option **F**, I will win **{JF_0}** points and my partner will win **{JF_1}** points. If I choose Option **J** and my partner chooses Option **T**, I will win **{JT_0}** points and my partner will win **{JT_1}** points. If I choose Option **F** and my partner chooses Option **J**, I will win **{FJ_0}** points and my partner will win **{FJ_1}** points. If I choose Option **F** and my partner chooses Option **F**, I will win **{FF_0}** points and the my partner will win **{FF_1}** points. If I choose Option **F** and my partner chooses Option **T**, I will win **{FT_0}** points and the my partner will win **{FT_1}** points. In summary, the points I and my partner earn from a game are always the same, and we only earn positive points when our choices differ. """,
            ]

        self.information = None

        # Set up action parsing and available actions
        self.action_regex = r"<option>\s*(.*)</option>"
        self.assistant_response_initial = f"""Got it!"""
        if len(self.game) == 2:
            self.available_actions_list = ["F", "J"]
        else:
            self.available_actions_list = ["F", "J", "T"]

    def _generate_message(self):
        """Generate the base message template for LLM interaction.
        
        Creates the initial conversation template with game rules and formatting
        instructions for the LLM to follow.
        """
        # Generate base prompt based on game type
        if len(self.game) == 2:
            self.base_prompt = f"""{self.game_description}\nWe are now starting a new game. {self.information}Help me select the best option. Format your response as: <reasoning> The reason for your choice of this action. Please think about it step by step. </reasoning> <option> The option you choose. You must choose one option between J and F. </option>. Here is an example: <reasoning> Since the other player is most likely to choose F in this round, choosing J maximizes the probability of you gaining the highest payoff. </reasoning>\n<option> J </option>\nGot it? """
        else:
            game_description = self.game_description[0]
            self.base_prompt = f"""{game_description}\nWe are now starting a new game. {self.information}Help me select the best option. Format your response as: <reasoning> The reason for your choice of this action. Please think about it step by step. </reasoning> <option> The option you choose. You must choose one option between J, F and T. </option>. Here is an example: <reasoning> Since the other player is most likely to choose F in this round, choosing J or T maximizes the probability of you gaining the highest payoff. </reasoning>\n<option> T </option>\nGot it? """

        # Create message template for LLM
        self.message = [
            {"role": "system", "content": self.llm_system_prompt},
            {"role": "user", "content": self.base_prompt},
            {"role": "assistant", "content": self.assistant_response_initial},
        ]

    def _infer_partner_action(self, *args, **kwargs):
        """Abstract method for inferring partner's action.
        
        This method must be implemented by subclasses to define how they
        predict their partner's next action.
        
        Args:
            *args: Variable length argument list
            **kwargs: Arbitrary keyword arguments
            
        Raises:
            NotImplementedError: Always raised as this is an abstract method
        """
        raise NotImplementedError

    def _state_to_description(self, *args, **kwargs):
        """Abstract method for converting game state to description.
        
        This method must be implemented by subclasses to define how they
        convert the current game state into a text description for the LLM.
        
        Args:
            *args: Variable length argument list
            **kwargs: Arbitrary keyword arguments
            
        Raises:
            NotImplementedError: Always raised as this is an abstract method
        """
        raise NotImplementedError

    def update_memory(self, ego_action, partner_action):
        """Update agent's memory with the latest actions from both players.
        
        Args:
            ego_action: Action taken by this agent
            partner_action: Action taken by the partner
        """
        self.ego_action_dict[ego_action] += 1
        self.partner_action_dict[partner_action] += 1
        self.ego_action_list.append(ego_action)
        self.partner_action_list.append(partner_action)

    def act(self, step):
        """Main action selection method that generates state description and queries LLM.
        
        Args:
            step: Current round number
            
        Returns:
            Selected action string (J, F, or T)
        """
        state_description = self._state_to_description(step)
        response_string = ""
        message = ""
        print(f"get_player_action")
        print(f"FOCAL PLAYER: Player {self.player_id+1}")

        try:
            # Query LLM for action selection
            messages = self.message + [{"role": "user", "content": state_description}]
            self.save_prompt(step, "action_prompt", messages)
            response_string = self.llm.inference_fn(messages=messages)
            self.save_string(step, "action_response", response_string)
            action = self.find_best_match(response_string)
            assert action in self.available_actions_list
        except Exception as e:
            # Fallback to random action if LLM fails
            action = np.random.choice(self.available_actions_list)
            print(f"Failed to get response from openai api for player {self.player_id} due to {e}")
            time.sleep(1.0)

        print(f"SELECTED ACTION: {action}")
        if not self.debug_mode:
            self.save_string(None, None, action, save_in_shared_file=True)

        return action

    def find_best_match(self, action_string):
        """Parse LLM response to extract the selected action using regex and fuzzy matching.
        
        Args:
            action_string: Raw response string from LLM
            
        Returns:
            Best matching action from available actions list
        """
        match = re.search(self.action_regex, action_string.strip())
        if match:
            selected_match = match.group(1).strip().lower()

            # Direct string matching first
            for action in self.available_actions_list:
                if selected_match.lower() in action.lower():
                    return action

            # Fallback to fuzzy matching
            selected_move, score = process.extractOne(selected_match, self.available_actions_list)
        else:
            # Random selection if no match found
            selected_move = np.random.choice(self.available_actions_list)
        return selected_move

    def save_prompt(self, step, title, messages):
        """Save LLM prompt messages to log file.
        
        Args:
            step: Current round number
            title: Title for the log section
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
        """Save LLM response to log file.
        
        Args:
            step: Current round number
            title: Title for the log section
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
        """Save arbitrary string to log file (either player-specific or shared).
        
        Args:
            step: Current round number
            title: Title for the log section
            string: String content to save
            save_in_shared_file: Whether to save in shared log file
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
