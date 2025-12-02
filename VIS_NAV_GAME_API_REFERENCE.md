# vis_nav_game API Reference

Source code location: `/opt/miniconda3/envs/game/lib/python3.10/site-packages/vis_nav_game/`

## Main Entry Point

### `vis_nav_game.play(the_player: Player) -> bool`

Located in: `__init__.py`

The main entry point for playing the game. 

**Parameters:**
- `the_player`: A subclass of `Player` (from `vis_nav_game.interface`)

**Returns:**
- `True` if the game ran successfully
- `False` if the player did not pass the test

**Implementation:**
```python
def play(the_player: Player) -> bool:
    """
    This is the main entry point for players to play the vis_nav_game. 
    Players should define their own Player class by inheriting from 
    Player in the vis_nav_game.interface
    """
    return vis_nav_game.core.play(the_player)
```

The actual game logic is implemented in `core.cpython-310-darwin.so` (a compiled Cython extension).

---

## Player Base Class

Located in: `interface.py`

### Core Methods to Implement

#### `reset(self) -> None`
**Required.** Called before starting the game to reset player state.

#### `act(self) -> Action`
**Required.** Called each step after `see()`. Must return an `Action`.

#### `see(self, fpv: np.ndarray) -> None`
**Required.** Called each step with the current first-person view (BGR format).

### Optional Hook Methods

#### `pre_exploration(self) -> None`
Called before exploration phase begins.

#### `pre_navigation(self) -> None`
Called before navigation phase begins.

### Utility Methods

#### `get_target_images(self) -> list[np.ndarray]`
Returns the list of target images (4 views: front, right, back, left).

#### `get_state(self) -> tuple`
Returns current game state as a tuple:
- `bot_fpv`: np.ndarray - current first-person view
- `phase`: Phase - current phase (EXPLORATION or NAVIGATION)
- `step`: int - current step number
- `time`: float - elapsed time
- `fps`: float - frames per second
- `time_left`: float - remaining time

#### `get_camera_intrinsic_matrix(self) -> np.ndarray`
Returns 3x3 camera intrinsic matrix K for the robot's FPV camera.

### Internal Attributes (Set by Game Server)

- `self._targets`: List of target images
- `self._state`: Current game state tuple
- `self._K`: Camera intrinsic matrix

---

## Action Enum

```python
class Action(Flag):
    IDLE = 0
    # Movement actions
    FORWARD = 1
    BACKWARD = 2
    LEFT = 4
    RIGHT = 8
    # Check-in when player believes target is reached
    CHECKIN = 16
    # End the current phase
    QUIT = 32
```

**Note:** Actions are flags, so you can combine them using bitwise OR (e.g., `Action.FORWARD | Action.LEFT`), though typically you return single actions.

---

## Phase Enum

```python
class Phase(Enum):
    EXPLORATION = 1
    NAVIGATION = 2
```

Check current phase using: `phase = self._state[1]`

---

## Typical Player Implementation Pattern

```python
from vis_nav_game import Player, Action, Phase
import numpy as np

class MyPlayer(Player):
    def __init__(self):
        # Initialize YOUR attributes first
        self.fpv = None
        self.goal_id = None
        # ... other attributes
        
        # Then call parent init (which calls reset())
        super().__init__()
    
    def reset(self):
        """Reset your player state"""
        self.fpv = None
        self.goal_id = None
        # ... reset other state
    
    def pre_navigation(self):
        """Build database, load models, etc."""
        super().pre_navigation()
        # Your preparation code here
        targets = self.get_target_images()  # Get 4 target views
        # Build index, find goal, etc.
    
    def see(self, fpv):
        """Receive new observation"""
        if fpv is not None and len(fpv.shape) == 3:
            self.fpv = fpv.copy()
    
    def act(self):
        """Select action based on current state"""
        if self._state is None:
            return Action.IDLE
        
        phase = self._state[1]
        
        if phase == Phase.EXPLORATION:
            # Do nothing (data already provided)
            return Action.IDLE
        
        if phase == Phase.NAVIGATION:
            # Your navigation logic
            if self.goal_id is None:
                self.goal_id = self.find_goal()
            
            # Localize, select action, etc.
            return Action.FORWARD  # or other action
        
        return Action.IDLE

if __name__ == "__main__":
    import vis_nav_game
    player = MyPlayer()
    vis_nav_game.play(the_player=player)
```

---

## Game Flow

1. **Initialization**
   - Game server creates your player instance
   - Sets `_targets`, `_K`, `_state`
   
2. **Exploration Phase** (if applicable)
   - Calls `pre_exploration()`
   - Repeatedly calls `see(fpv)` and `act()` until phase ends
   
3. **Navigation Phase**
   - Calls `set_target_images()` with 4 target views
   - Calls `pre_navigation()`
   - Repeatedly calls:
     - `see(fpv)` - receive current view
     - `act()` - return action
   - Continues until:
     - You return `Action.CHECKIN` near goal → Success!
     - Time runs out → Failure
     - You return `Action.QUIT` → End early

---

## Target Images Format

`get_target_images()` returns a list of 4 images representing the goal from different angles:
- Index 0: **Front view** (primary goal direction)
- Index 1: **Right view** (90° clockwise)
- Index 2: **Back view** (180°)
- Index 3: **Left view** (90° counter-clockwise)

All images are in BGR format (OpenCV standard).

---

## Tips

1. **Initialization Order**: Always initialize your attributes BEFORE calling `super().__init__()` because the parent's `__init__` calls `reset()`.

2. **Image Format**: All images are BGR format (OpenCV), not RGB.

3. **Goal Check**: Use `Action.CHECKIN` when you believe you're at the goal. The game server verifies if you're close enough.

4. **Caching**: Use `pre_navigation()` to build databases, load models, etc. This is called once before navigation starts.

5. **State Access**: Use `self._state[1]` to check current phase, or store it locally when needed.
