game_overview_1 = """
                    **Game Overview**.
                    The grid has a size of 3×3. Each grid position is represented by a coordinate (x, y), where x denotes the row number and y denotes the column number.
                    There are two target positions in the environment: 
                    - The Blue Target is located at (1, 3).
                    - The Yellow Target is located at (1, 1).
                    Our goal in this game is to reach our respective target positions as quickly as possible. The game ends when the Blue Player reaches (1, 3) and the Yellow Player reaches (1, 1). """

game_moving_rule_1 = """
                        **Movement Rules**.
                        At each step, both players move simultaneously. The possible moving directions are:
                        - Up (-1, 0)
                        - Down (+1, 0)
                        - Left (0, -1)
                        - Right (0, +1)
                        A successful move updates the player's position by adding the corresponding moving direction to their current position. For example, if my position is (3, 2) and I successfully execute Up, my new position will be (2, 2).
                        However, a move can fail for the following reasons:
                        1. Boundary Constraints: A player cannot move outside the grid. That is, x and y must be between 1 and 3.
                        2. Position Constraints: 
                            - A player cannot enter the target position of a different color. The Blue Player **cannot** enter the Yellow Target (1, 1), and the Yellow Player **cannot** enter the Blue Target (1, 3). 
                            - Both players cannot enter the position *(1, 2)*, because it is designated as impassable.
                        3. Collision: Two players cannot occupy the same position. For example, if the Blue Player is at (2, 1) and chooses **Right**, while the Yellow Player is at (2, 3) and chooses **Left**, both moves will fail because they would end up at the same position (2, 2).
                        4. Direct Swap Restriction: Two players cannot swap positions in a single step. For example, if the Blue Player is at (2, 2) and chooses **Down**, while the Yellow Player is at (3,2) and chooses **Up**, both moves will fail because they would swap places. """

game_overview_2 = """
                    **Game Overview**.
                    The grid has a size of 3×5. Each grid position is represented by a coordinate (x, y), where x denotes the row number and y denotes the column number.
                    There are two target positions in the environment: 
                    - The Blue Target is located at (1, 4).
                    - The Yellow Target is located at (1, 2).
                    Our goal in this game is to reach our respective target positions as quickly as possible. The game ends when the Blue Player reaches (1, 4) and the Yellow Player reaches (1, 2). """

game_moving_rule_2 = """
                        **Movement Rules**.
                        At each step, both players move simultaneously. The possible moving directions are:
                        - Up (-1, 0)
                        - Down (+1, 0)
                        - Left (0, -1)
                        - Right (0, +1)
                        A successful move updates the player's position by adding the corresponding moving direction to their current position. For example, if my position is (3, 1) and I successfully execute Up, my new position will be (2, 1).
                        However, a move can fail for the following reasons:
                        1. Boundary Constraints: A player cannot move outside the grid. That is, x must be between 1 and 3, and y must be between 1 and 5.
                        2. Position Restriction: 
                            - A player cannot enter the target position of a different color. The Blue Player **cannot** enter the Yellow Target (1, 2), and the Yellow Player **cannot** enter the Blue Target (1, 4). 
                            - Both players cannot enter the position *(3, 2), (3, 4), (1, 1), (1, 3), (1, 5) *, because it is designated as impassable.
                        3. Collision: Two players cannot occupy the same position. For example, if the Blue Player is at (2, 2) and chooses **Right**, while the Yellow Player is at (2, 4) and chooses **Left**, both moves will fail because they would end up at the same position (2, 3).
                        4. Direct Swap Restriction: Two players cannot swap positions in a single step. For example, if the Blue Player is at (2, 3) and chooses **Down**, while the Yellow Player is at (3, 3) and chooses **Up**, both moves will fail because they would swap places. """
