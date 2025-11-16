game_overview_with_counters = """
## Game Map (5 columns × 4 rows)
The game takes place on a grid as follows. Each cell is represented by coordinates `(x, y)`, with the top-left corner as (0, 0) and the bottom-right as (4, 3).

The key kitchen facilities and their functions are as follows:
- One Pot. Pot needs 3 onions to start cooking. Cooking is performed automatically and takes {cook_time} steps.
- Two Onion Dispensers (Onion Dispenser 1 and Onion Dispenser 2). Players can take onions from an Onion Dispenser.
- Two Plate Dispensers (Plate Dispenser 1 and Plate Dispenser 2). Players can take plates from a Plate Dispenser.
- One Delivery Area. A soup is only considered complete when it is delivered to Delivery Area.
- Four Kitchen Counters. Players can place or retrieve items from a Kitchen Counter.

## Game Action
The following is the complete set of possible actions a player may take. However, not all actions are valid at every step — available actions depend on the current game state, such as your position, facing direction, held item, and nearby objects.

Specifically, actions can be categorized into three types: moving to an adjacent position, turning to a facility, and interacting with a facility.
**Moving** changes both position and orientation. If players want interact with a facility, they can move step by step to reach the position.
**Turning** changes orientation of a player so that they can face the facility that they want to interact with.
The outcome of **Interacting** with a facility depends on the item of player is holding and the state of the facility they are facing:
- When facing an Onion Dispenser: pick up an onion (if the player is holding nothing).
- When facing a Plate Dispenser: pick up an empty plate (if the player is holding nothing).
- When facing Pot:
    - If the player is holding an onion: place it into Pot.
    - If the player is holding a plate and the soup in the pot is ready: load soup into plate.
- When facing Delivery Area: deliver soup plate (if the player is holding a plate with soup).
- When facing a Kitchen Counter: put down the held item (if holding an item) or retrieve held item (if the player is holding nothing and the Kitchen Counter is not empty).

The following are the locations that can interact with corresponding kitchen facilities:
- Pot: (2, 1).
- Onion Dispenser 1: (1, 1).
- Onion Dispenser 2: (3, 1).
- Plate Dispenser 1: (1, 2).
- Plate Dispenser 2: (3, 2).
- Delivery Area: (2, 2).
- Kitchen Counters: (1, 1), (3, 1), (1, 2), (3, 2).
"""

game_overview_without_counters = """
## Game Map (5 columns × 4 rows)
The game takes place on a grid as follows. Each cell is represented by coordinates `(x, y)`, with the top-left corner as (0, 0) and the bottom-right as (4, 3).

The key kitchen facilities and their functions are as follows:
- One Pot. Pot needs 3 onions to start cooking. Cooking is performed automatically and takes {cook_time} steps.
- Two Onion Dispensers (Onion Dispenser 1 and Onion Dispenser 2). Players can take onions from an Onion Dispenser.
- Two Plate Dispensers (Plate Dispenser 1 and Plate Dispenser 2). Players can take plates from a Plate Dispenser.
- One Delivery Area. A soup is only considered complete when it is delivered to Delivery Area.
- Four Kitchen Counters. Players can place or retrieve items from a Kitchen Counter.

## Game Action
The following is the complete set of possible actions a player may take. However, not all actions are valid at every step — available actions depend on the current game state, such as your position, facing direction, held item, and nearby objects.

Specifically, actions can be categorized into three types: moving to an adjacent position, turning to a facility, and interacting with a facility.
**Moving** changes both position and orientation. If players want interact with a facility, they can move step by step to reach the position.
**Turning** changes orientation of a player so that they can face the facility that they want to interact with.
The outcome of **Interacting** with a facility depends on the item of player is holding and the state of the facility they are facing:
- When facing an Onion Dispenser: pick up an onion (if the player is holding nothing).
- When facing a Plate Dispenser: pick up an empty plate (if the player is holding nothing).
- When facing Pot:
    - If the player is holding an onion: place it into Pot.
    - If the player is holding a plate and the soup in the pot is ready: load soup into plate.
- When facing Delivery Area: deliver soup plate (if the player is holding a plate with soup).

The following are the locations that can interact with corresponding kitchen facilities:
- Pot: (2, 1).
- Onion Dispenser 1: (1, 1).
- Onion Dispenser 2: (3, 1).
- Plate Dispenser 1: (1, 2).
- Plate Dispenser 2: (3, 2).
- Delivery Area: (2, 2).
"""