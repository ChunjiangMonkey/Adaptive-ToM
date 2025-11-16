import numpy as np
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState

# Mapping from custom layout names to overcooked_ai layout names
OLD_LAYOUTS_DICT = {
    "symmetric_room": "symmetric_room",
}

# Facility locations for different layouts
onion_dispenser_locations = {
    "symmetric_room": [(0, 1), (4, 1)],
}

plate_dispenser_locations = {
    "symmetric_room": [(0, 2), (4, 2)],
}

serving_area_locations = {
    "symmetric_room": [(2, 3)],
}

pot_locations = {
    "symmetric_room": [(2, 0)],
}

# Shared kitchen counters for forced coordination layout
shared_counter_locations = {
    "symmetric_room": [],
}

# Accessible kitchen counters for each layout
accessable_counter_locations = {
    "symmetric_room": [(1, 0), (3, 0), (1, 3), (3, 3)],
}


class OvercookedCoordinationEnv:
    """
    Custom Overcooked environment wrapper for coordination experiments.
    Provides enhanced state representation and action generation for LLM agents.
    """
    def __init__(self, layout_name, max_steps=100, add_obj_pos=True, use_counter=True):
        """
        Initialize the Overcooked coordination environment.
        
        Args:
            layout_name: Name of the layout to use
            max_steps: Maximum number of steps per episode
            add_obj_pos: Whether to include position information in object names
            use_counter: Whether to use kitchen counters in action generation
        """
        self.layout_name = layout_name
        self.max_steps = max_steps
        self.mdp = OvercookedGridworld.from_layout_name(OLD_LAYOUTS_DICT[layout_name])
        self.mdp_state = None
        self.state = None
        self.step_count = 0
        self.add_obj_pos = add_obj_pos
        self.all_directions = list(Direction.ALL_DIRECTIONS)
        
        # Disable counter usage for forced coordination layout
        self.use_counter = use_counter
            
        # Character to facility name mapping
        self.char_to_facility_name = {
            "O": "Onion Dispenser",
            "P": "Pot",
            "D": "Plate Dispenser",
            "S": "Serving Area",
            "X": "Kitchen Counter",
        }

        # Initialize facility counts
        self.pot_num = len(pot_locations[layout_name])
        self.kitchen_counter_num = len(accessable_counter_locations[layout_name])
        self.shared_kitchen_counter_num = len(shared_counter_locations[layout_name])
        self.onion_dispenser_num = len(onion_dispenser_locations[layout_name])
        self.plate_dispenser_num = len(plate_dispenser_locations[layout_name])
        self.serving_area_num = len(serving_area_locations[layout_name])

        # Initialize pot name to position mapping
        self.pot_name_to_pos = {}
        if self.pot_num > 1:
            for i, pos in enumerate(pot_locations[layout_name]):
                if self.add_obj_pos:
                    self.pot_name_to_pos[f"Pot {i+1} at {pos}"] = pos
                else:
                    self.pot_name_to_pos[f"Pot {i+1}"] = pos
        else:
            if self.add_obj_pos:
                self.pot_name_to_pos[f"Pot at {pot_locations[layout_name][0]}"] = pot_locations[layout_name][0]
            else:
                self.pot_name_to_pos["Pot"] = pot_locations[layout_name][0]

        # Initialize kitchen counter name to position mapping
        self.kitchen_counter_name_to_pos = {}
        if self.kitchen_counter_num > 1:
            for i, pos in enumerate(accessable_counter_locations[layout_name]):
                if self.add_obj_pos:
                    self.kitchen_counter_name_to_pos[f"Kitchen Counter {i+1} at {pos}"] = pos
                else:
                    self.kitchen_counter_name_to_pos[f"Kitchen Counter {i+1}"] = pos
        else:
            if self.add_obj_pos:
                self.kitchen_counter_name_to_pos[f"Kitchen Counter at {accessable_counter_locations[layout_name][0]}"] = (
                    accessable_counter_locations[layout_name][0]
                )
            else:
                self.kitchen_counter_name_to_pos["Kitchen Counter"] = accessable_counter_locations[layout_name][0]

        # Initialize shared kitchen counter name to position mapping
        self.shared_kitchen_counter_name_to_pos = {}
        if self.shared_kitchen_counter_num > 1:
            for i, pos in enumerate(shared_counter_locations[layout_name]):
                if self.add_obj_pos:
                    self.shared_kitchen_counter_name_to_pos[f"Shared Kitchen Counter {i+1} at {pos}"] = pos
                else:
                    self.shared_kitchen_counter_name_to_pos[f"Shared Kitchen Counter {i+1}"] = pos
        elif self.shared_kitchen_counter_num == 1:
            if self.add_obj_pos:
                self.shared_kitchen_counter_name_to_pos[
                    f"Shared Kitchen Counter at {shared_counter_locations[layout_name][0]}"
                ] = shared_counter_locations[layout_name][0]
            else:
                self.shared_kitchen_counter_name_to_pos["Shared Kitchen Counter"] = shared_counter_locations[layout_name][0]

        # Initialize onion dispenser name to position mapping
        self.onion_dispenser_name_to_pos = {}
        if self.onion_dispenser_num > 1:
            for i, pos in enumerate(onion_dispenser_locations[layout_name]):
                if self.add_obj_pos:
                    self.onion_dispenser_name_to_pos[f"Onion Dispenser {i+1} at {pos}"] = pos
                else:
                    self.onion_dispenser_name_to_pos[f"Onion Dispenser {i+1}"] = pos
        else:
            if self.add_obj_pos:
                self.onion_dispenser_name_to_pos[f"Onion Dispenser at {onion_dispenser_locations[layout_name][0]}"] = (
                    onion_dispenser_locations[layout_name][0]
                )
            else:
                self.onion_dispenser_name_to_pos["Onion Dispenser"] = onion_dispenser_locations[layout_name][0]
                
        # Initialize plate dispenser name to position mapping
        self.plate_dispenser_name_to_pos = {}
        if self.plate_dispenser_num > 1:
            for i, pos in enumerate(plate_dispenser_locations[layout_name]):
                if self.add_obj_pos:
                    self.plate_dispenser_name_to_pos[f"Plate Dispenser {i+1} at {pos}"] = pos
                else:
                    self.plate_dispenser_name_to_pos[f"Plate Dispenser {i+1}"] = pos
        else:
            if self.add_obj_pos:
                self.plate_dispenser_name_to_pos[f"Plate Dispenser at {plate_dispenser_locations[layout_name][0]}"] = (
                    plate_dispenser_locations[layout_name][0]
                )
            else:
                self.plate_dispenser_name_to_pos["Plate Dispenser"] = plate_dispenser_locations[layout_name][0]
                
        # Initialize serving area name to position mapping
        self.serving_area_name_to_pos = {}
        if self.serving_area_num > 1:
            for i, pos in enumerate(serving_area_locations[layout_name]):
                if self.add_obj_pos:
                    self.serving_area_name_to_pos[f"Serving Area {i+1} at {pos}"] = pos
                else:
                    self.serving_area_name_to_pos[f"Serving Area {i+1}"] = pos
        else:
            if self.add_obj_pos:
                self.serving_area_name_to_pos[f"Serving Area at {serving_area_locations[layout_name][0]}"] = (
                    serving_area_locations[layout_name][0]
                )
            else:
                self.serving_area_name_to_pos["Serving Area"] = serving_area_locations[layout_name][0]

        # Create reverse mapping from position to facility name
        self.pos_to_facility_name = {
            **{v: k for k, v in self.onion_dispenser_name_to_pos.items()},
            **{v: k for k, v in self.pot_name_to_pos.items()},
            **{v: k for k, v in self.plate_dispenser_name_to_pos.items()},
            **{v: k for k, v in self.serving_area_name_to_pos.items()},
            **{v: k for k, v in self.kitchen_counter_name_to_pos.items()},
            **{v: k for k, v in self.shared_kitchen_counter_name_to_pos.items()},
        }

    def reset(self):
        """
        Reset the environment to initial state.
        
        Returns:
            tuple: (state, available_actions)
        """
        self.mdp_state = self.mdp.get_standard_start_state()
        self.state = self.mdp_state.to_dict()
        self._update_state()
        self.av_actions = self.get_avaliabe_actions()
        return self.state, self.av_actions

    def step(self, joint_action):
        """
        Execute joint action and return next state.
        
        Args:
            joint_action: List of actions for each player
            
        Returns:
            tuple: (state, reward, available_actions)
        """
        state, sparse_reward, _ = self.mdp.get_state_transition(self.mdp_state, joint_action)
        self.mdp_state = state
        self.state = state.to_dict()
        self._update_state()
        self.av_actions = self.get_avaliabe_actions()

        return self.state, sparse_reward, self.av_actions

    def render(self):
        """
        Render the current state as a string.
        
        Returns:
            str: String representation of the current state
        """
        return self.mdp.state_string(self.mdp_state)

    def get_avaliabe_actions(self):
        """
        Generate available actions for each player.
        
        Returns:
            list: List of available actions for each player
        """
        self.to_mdp_action = [{}, {}]
        self.obj_pos_dict = {obj["position"]: {"name": obj["name"], "state": obj["state"]} for obj in self.state["objects"]}
        available_actions = [
            [f"stay at {self.state['players'][0]['position']}"],
            [f"stay at {self.state['players'][1]['position']}"],
        ]
        self.to_mdp_action[0][f"stay at {self.state['players'][0]['position']}"] = Action.STAY
        self.to_mdp_action[1][f"stay at {self.state['players'][1]['position']}"] = Action.STAY
        
        # Generate movement and interaction actions for each player
        for player_id in range(self.mdp.num_players):
            for direction in self.all_directions:
                action = self._direction_to_action(player_id, direction)
                if action is not None:
                    self.to_mdp_action[player_id][action] = direction
                    available_actions[player_id].append(action)
            action = self._get_interact_object(player_id)
            if action is not None:
                self.to_mdp_action[player_id][action] = Action.INTERACT
                available_actions[player_id].append(action)
        return available_actions

    def _update_state(self):
        """
        Update the internal state representation with enhanced pot and counter information.
        """
        # Standardize object names (dish -> plate)
        for player_id in range(self.mdp.num_players):
            if self.state["players"][player_id]["held_object"] is not None:
                if self.state["players"][player_id]["held_object"]["name"] == "dish":
                    self.state["players"][player_id]["held_object"]["name"] = "plate"
        for obj in self.state["objects"]:
            if obj["name"] == "dish":
                obj["name"] = "plate"
                
        # Update pot states
        soup_obj = [obj for obj in self.state["objects"] if obj["name"] == "soup"]
        pot_state_list = [
            {
                "name": pot,
                "position": pot_pos,
                "state": "empty",
            }
            for pot, pot_pos in self.pot_name_to_pos.items()
        ]
        if self.pot_num > 1:
            pot_state_list.sort(key=lambda x: int(x["name"].split()[1]))
        for i, (pot, pot_pos) in enumerate(self.pot_name_to_pos.items()):
            if self.pot_num > 1:
                assert pot == f"Pot {i+1}"
            for soup in soup_obj:
                if soup["position"] == pot_pos:
                    pot_state_list[i]["state"] = soup["state"]

        self.state["pot"] = pot_state_list

        # Update shared kitchen counter states
        onion_obj = [obj for obj in self.state["objects"] if obj["name"] == "onion"]
        plate_obj = [obj for obj in self.state["objects"] if obj["name"] == "plate"]

        shared_kitchen_counter_state_list = [
            {
                "name": shared_kitchen_counter,
                "position": shared_kitchen_counter_pos,
                "item": "empty",
            }
            for shared_kitchen_counter, shared_kitchen_counter_pos in self.shared_kitchen_counter_name_to_pos.items()
        ]
        if self.shared_kitchen_counter_num > 1:
            shared_kitchen_counter_state_list.sort(key=lambda x: int(x["name"].split()[3]))

        for i, (shared_kitchen_counter, shared_kitchen_counter_pos) in enumerate(
            self.shared_kitchen_counter_name_to_pos.items()
        ):
            if self.shared_kitchen_counter_num > 1:
                if self.add_obj_pos:
                    assert shared_kitchen_counter == f"Shared Kitchen Counter {i+1} at {shared_kitchen_counter_pos}"
                else:
                    assert shared_kitchen_counter == f"Shared Kitchen Counter {i+1}"
            for onion in onion_obj:
                if onion["position"] == shared_kitchen_counter_pos:
                    shared_kitchen_counter_state_list[i]["item"] = "onion"
            for plate in plate_obj:
                if plate["position"] == shared_kitchen_counter_pos:
                    shared_kitchen_counter_state_list[i]["item"] = "plate"

        self.state["shared_kitchen_counter"] = shared_kitchen_counter_state_list

        # Update regular kitchen counter states if enabled
        if self.use_counter:
            kitchen_counter_state_list = [
                {
                    "name": kitchen_counter,
                    "position": kitchen_counter_pos,
                    "item": "empty",
                }
                for kitchen_counter, kitchen_counter_pos in self.kitchen_counter_name_to_pos.items()
            ]
            if self.kitchen_counter_num > 1:
                kitchen_counter_state_list.sort(key=lambda x: int(x["name"].split()[2]))
            for i, (kitchen_counter, kitchen_counter_pos) in enumerate(self.kitchen_counter_name_to_pos.items()):
                if self.kitchen_counter_num > 1:
                    if self.add_obj_pos:
                        assert kitchen_counter == f"Kitchen Counter {i+1} at {kitchen_counter_pos}"
                    else:
                        assert kitchen_counter == f"Kitchen Counter {i+1}"
                for onion in onion_obj:
                    if onion["position"] == kitchen_counter_pos:
                        kitchen_counter_state_list[i]["item"] = "onion"
                for plate in plate_obj:
                    if plate["position"] == kitchen_counter_pos:
                        kitchen_counter_state_list[i]["item"] = "plate"

            self.state["kitchen_counter"] = kitchen_counter_state_list

    def _direction_to_action(self, player_id, direction):
        """
        Convert direction to movement action string.
        
        Args:
            player_id: ID of the player
            direction: Direction to move
            
        Returns:
            str or None: Action string if valid, None otherwise
        """
        new_pos = Action.move_in_direction(self.state["players"][player_id]["position"], direction)
        if new_pos in self.mdp.get_valid_player_positions():
            return f"move to {new_pos}"
        elif direction != self.state["players"][player_id]["orientation"]:
            facing_pos = Action.move_in_direction(self.state["players"][player_id]["position"], direction)
            if not self.use_counter:
                if facing_pos in accessable_counter_locations[self.layout_name]:
                    return None
                else:
                    return f"turn to face {self.pos_to_facility_name[facing_pos]}"
            else:
                return f"turn to face {self.pos_to_facility_name[facing_pos]}"
        else:
            return None

    def _get_interact_object(self, player_id):
        """
        Generate interaction action for a player based on what they're facing.
        
        Args:
            player_id: ID of the player
            
        Returns:
            str or None: Interaction action string if valid, None otherwise
        """
        player_pos = self.state["players"][player_id]["position"]
        player_orientation = self.state["players"][player_id]["orientation"]
        interact_pos = Action.move_in_direction(player_pos, player_orientation)
        terrain_type = self.mdp.get_terrain_type_at_pos(interact_pos)
        self.state["players"][player_id]["facing_pos"] = interact_pos

        # Update facing facility information
        if interact_pos in self.pos_to_facility_name.keys():
            self.state["players"][player_id]["facing_facility"] = self.pos_to_facility_name[interact_pos]
        else:
            self.state["players"][player_id]["facing_facility"] = None

        player_has_object = self.state["players"][player_id]["held_object"] is not None
        interact_pos_has_object = interact_pos in self.obj_pos_dict.keys()

        # Handle counter interactions
        if terrain_type == "X":  # Counter
            if not self.use_counter and not (interact_pos in shared_counter_locations[self.layout_name]):
                return None
            player_object = self.state["players"][player_id]["held_object"]

            # Put object on counter
            if player_has_object and not interact_pos_has_object and player_object["name"] != "soup":
                return f"put down {player_object['name']} on {self.pos_to_facility_name[interact_pos]}"

            # Pick up object from counter
            elif not player_has_object and interact_pos_has_object:
                return f"pick up {self.obj_pos_dict[interact_pos]['name']} from {self.pos_to_facility_name[interact_pos]}"
            else:
                return None

        # Handle onion dispenser
        elif terrain_type == "O" and not player_has_object:  # Onion Dispenser
            return f"pick up onion from {self.pos_to_facility_name[interact_pos]}"

        # Handle tomato dispenser
        elif terrain_type == "T" and not player_has_object:  # Tomato Dispenser
            return f"pick up tomato from {self.pos_to_facility_name[interact_pos]}"
            
        # Handle plate dispenser
        elif terrain_type == "D" and not player_has_object:  # Plate Dispenser
            return f"pick up plate from {self.pos_to_facility_name[interact_pos]}"
            
        # Handle pot interactions
        elif terrain_type == "P" and player_has_object:  # Pot
            player_object = self.state["players"][player_id]["held_object"]
            if player_object["name"] == "plate" and interact_pos_has_object:
                pot_obj = self.obj_pos_dict[interact_pos]
                if pot_obj["name"] == "soup":
                    _, num_items, cook_time = pot_obj["state"]
                    if num_items == self.mdp.num_items_for_soup and cook_time >= self.mdp.soup_cooking_time:
                        return f"load soup into plate from {self.pos_to_facility_name[interact_pos]}"

            elif player_object["name"] in ["onion", "tomato"]:
                if not interact_pos_has_object:
                    return f"put {player_object['name']} into {self.pos_to_facility_name[interact_pos]}"
                else:
                    pot_obj = self.obj_pos_dict[interact_pos]
                    if pot_obj["name"] == "soup":
                        soup_type, num_items, _ = pot_obj["state"]
                        if soup_type == player_object["name"] and num_items < self.mdp.num_items_for_soup:
                            return f"put {player_object['name']} into {self.pos_to_facility_name[interact_pos]}"

            return None

        # Handle serving area
        elif terrain_type == "S" and player_has_object:  # Serving Area
            player_object = self.state["players"][player_id]["held_object"]
            if player_object["name"] == "soup":
                return f"put soup to {self.pos_to_facility_name[interact_pos]}"
        return None

    def add_onion_on_counter(self, onion_pos):
        """
        Add an onion object to the specified counter position.
        
        Args:
            onion_pos: Position to add the onion
        """
        if not self.mdp_state.has_object(onion_pos):
            onion_obj = ObjectState("onion", onion_pos)
            self.mdp_state.add_object(onion_obj)

    def add_onion_on_random_counter(self, on_shared_counter):
        """
        Add an onion to a random counter position.
        
        Args:
            on_shared_counter: Whether to use shared counters or regular counters
        """
        if on_shared_counter:
            counter_pos = shared_counter_locations[self.layout_name]
            if not counter_pos:
                return None
        else:
            counter_pos = accessable_counter_locations[self.layout_name]
        onion_pos = counter_pos[np.random.randint(len(counter_pos))]
        self.add_onion_on_counter(onion_pos)

    def add_plate_on_counter(self, plate_pos):
        """
        Add a plate object to the specified counter position.
        
        Args:
            plate_pos: Position to add the plate
        """
        if not self.mdp_state.has_object(plate_pos):
            plate_obj = ObjectState("dish", plate_pos)
            self.mdp_state.add_object(plate_obj)

    def add_plate_on_random_counter(self, on_shared_counter):
        """
        Add a plate to a random counter position.
        
        Args:
            on_shared_counter: Whether to use shared counters or regular counters
        """
        if on_shared_counter:
            counter_pos = shared_counter_locations[self.layout_name]
            if not counter_pos:
                return None
        else:
            counter_pos = accessable_counter_locations[self.layout_name]
        plate_pos = counter_pos[np.random.randint(len(counter_pos))]
        self.add_plate_on_counter(plate_pos)

    def add_soup_on_pot(self, soup_pos, onion_num, time):
        """
        Add a soup object to the specified pot position.
        
        Args:
            soup_pos: Position of the pot
            onion_num: Number of onions in the soup
            time: Cooking time
        """
        if not self.mdp_state.has_object(soup_pos):
            soup_obj = ObjectState("soup", soup_pos, ("onion", onion_num, time))
            self.mdp_state.add_object(soup_obj)

    def add_soup_on_random_pot(self, onion_num, time):
        """
        Add a soup to a random pot position.
        
        Args:
            onion_num: Number of onions in the soup
            time: Cooking time
        """
        pot_pos = pot_locations[self.layout_name]
        soup_pos = pot_pos[np.random.randint(len(pot_pos))]
        self.add_soup_on_pot(soup_pos, onion_num, time)
