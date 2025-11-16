class BaseEnv:
    """
    Minimal two-player grid-world environment capturing shared rules across layouts.
    """

    ACTION_SPACE = {"Up": (-1, 0), "Down": (+1, 0), "Left": (0, -1), "Right": (0, 1), "Stay": (0, 0)}
    PLAYER_NAME = ["Blue Player", "Yellow Player"]
    GOAL_NAME = ["Blue Goal", "Yellow Goal"]

    def __init__(self):
        self.init_player_pos = None
        self.goal_pos = None
        self.illegal_pos = None
        self.grid_size = None

    def reset(self):
        """
        Reset the environment to its initial state.

        Returns:
            Tuple containing player positions, completion flags, info messages, and available actions.
        """
        self.player_pos = self.init_player_pos
        self.done = [False, False]
        info = [None, None]
        available_action = self.get_avaliabe_actions()
        return self.player_pos, self.done, info, available_action

    def step(self, actions):
        """
        Apply a joint action and return the updated state tuple.

        Args:
            actions: List of actions, one per player.

        Returns:
            Tuple containing positions, completion flags, info messages, and next available actions.
        """
        for i, a in enumerate(actions):
            if self.done[i]:
                assert a in "Stay", a
            else:
                assert a in self.ACTION_SPACE.keys(), a
        new_pos = [None, None]
        info = [None, None]
        for i, a in enumerate(actions):
            move = self.ACTION_SPACE[a]
            new_pos[i] = (self._clip(self.player_pos[i][0] + move[0], 0), self._clip(self.player_pos[i][1] + move[1], 1))
            if new_pos[i] == self.goal_pos[1 - i] or new_pos[i] in self.illegal_pos:
                new_pos[i] = self.player_pos[i]
        if new_pos[0] == new_pos[1]:
            info = ["moves are canceled due to both players move to the same position."] * 2
            available_action = self.get_avaliabe_actions()
            return self.player_pos, self.done, info, available_action
        if new_pos[0] == self.player_pos[1] and new_pos[1] == self.player_pos[0]:
            info = ["moves are canceled due to both players try to swap positions directly."] * 2
            available_action = self.get_avaliabe_actions()
            return self.player_pos, self.done, info, available_action
        for i in range(2):
            self.player_pos[i] = new_pos[i]
            if self.player_pos[i] == self.goal_pos[i]:
                self.done[i] = True
                info[i] = f"{self.PLAYER_NAME[i]} reach {self.GOAL_NAME[i]} successfully. "
        available_action = self.get_avaliabe_actions()
        return self.player_pos, self.done, info, available_action

    def render(self):
        """
        Build a text grid representing the current environment state.

        Returns:
            String depiction of the grid.
        """
        grid = [["*" for _ in range(self.grid_size[1])] for _ in range(self.grid_size[0])]
        grid[self.goal_pos[0][0] - 1][self.goal_pos[0][1] - 1] = "B"
        grid[self.goal_pos[1][0] - 1][self.goal_pos[1][1] - 1] = "Y"
        grid[self.player_pos[0][0] - 1][self.player_pos[0][1] - 1] = "b"
        grid[self.player_pos[1][0] - 1][self.player_pos[1][1] - 1] = "y"
        for i, j in self.illegal_pos:
            grid[i - 1][j - 1] = " "
        return "\n".join([" ".join(row) for row in grid])

    def _clip(self, value, i):
        """
        Constrain coordinates to remain inside the configured bounds.

        Args:
            value: Candidate coordinate.
            i: Axis index being clipped.

        Returns:
            Integer coordinate respecting the grid boundary.
        """
        if value < 1:
            return 1
        if value > self.grid_size[i]:
            return self.grid_size[i]
        return value

    def get_avaliabe_actions(self):
        """
        Compute valid actions for each player based on current positions.

        Returns:
            List of action lists for both players.
        """
        avaliabe_actions = [[], []]
        for i in range(2):
            if self.done[i]:
                avaliabe_actions[i].append("Stay")
                continue
            for action in self.ACTION_SPACE.keys():
                if action == "Stay":
                    continue
                new_pos = (
                    self.player_pos[i][0] + self.ACTION_SPACE[action][0],
                    self.player_pos[i][1] + self.ACTION_SPACE[action][1],
                )
                if (
                    0 < new_pos[0] <= self.grid_size[0]
                    and 0 < new_pos[1] <= self.grid_size[1]
                    and new_pos != self.goal_pos[1 - i]
                    and new_pos not in self.illegal_pos
                ):
                    avaliabe_actions[i].append(action)
        for i in range(2):
            if not avaliabe_actions[i]:
                avaliabe_actions[i].append("Stay")
        return avaliabe_actions


class Game1(BaseEnv):
    """
    Symmetric 3x3 grid where players must avoid a shared blocked cell.
    """

    def __init__(self):
        super().__init__()
        self.init_player_pos = [(3, 1), (3, 3)]
        self.goal_pos = [(1, 3), (1, 1)]
        self.illegal_pos = [(1, 2)]
        self.grid_size = (3, 3)


class Game2(BaseEnv):
    """
    Asymmetric 3x5 grid featuring multiple blocked cells per player goal.
    """

    def __init__(self):
        super().__init__()
        self.init_player_pos = [(2, 2), (2, 4)]
        self.goal_pos = [(1, 4), (1, 2)]
        self.illegal_pos = [(3, 2), (3, 4), (1, 1), (1, 3), (1, 5)]
        self.grid_size = (3, 5)
