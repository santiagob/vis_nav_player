# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

This is a Visual Navigation Game player implementation for NYU ROB-GY 6203 Robot Perception course. The game simulates robot navigation in maze environments using visual cues, with exploration and navigation phases.

## Development Environment Setup

### Environment Creation
```bash
conda env create -f environment.yaml
conda activate game
```

### Required Data Setup
1. Download exploration data from the course link
2. Unzip `exploration_data.zip` and place `images` and `images_subsample` under `data/` folder
3. Ensure `startup.json` is in the root directory (contains maze configuration IDs)

## Common Development Commands

### Running Players
```bash
# Run keyboard-controlled player (default)
python player.py

# Run baseline SIFT+VLAD autonomous navigator
python baseline.py

# Run robust autonomous navigator with pathfinding
python autonomous_navigator_robust.py

# Run perceptron-based navigator with advanced features
python autonomous_navigator_perceptrons.py
```

### Data Processing
```bash
# Generate subsampled images for faster processing
./generate_subsamples.bash
```

### Testing
The game provides immediate feedback through the vis_nav_game framework. Success is determined by reaching target locations within time limits.

## Architecture Overview

### Core Game Integration
- **vis_nav_game**: External package providing the game engine and Player base class
- **Player Interface**: All implementations inherit from `vis_nav_game.Player`
- **Game Phases**: 
  - Exploration: Data collection phase (sometimes skipped if using pre-collected data)
  - Navigation: Goal-seeking phase using target images

### Navigation Approaches

#### 1. Keyboard Player (`player.py`)
- Manual control using pygame
- Arrow keys for movement, space for check-in
- Shows target images on key press
- Used for data collection and testing

#### 2. SIFT+VLAD Baseline (`baseline.py`)
- Feature extraction using SIFT (Scale-Invariant Feature Transform)
- VLAD (Vector of Locally Aggregated Descriptors) for image representation
- K-means clustering with BallTree for nearest neighbor search
- Proven approach for visual place recognition

#### 3. Robust Navigator (`autonomous_navigator_robust.py`)
- Enhanced SIFT+VLAD with intelligent pathfinding
- SIFT feature matching for turn detection
- Stuck detection and recovery mechanisms
- Lazy indexing for performance optimization

#### 4. Perceptron Navigator (`autonomous_navigator_perceptrons.py`)
- Multiple feature extractors: ORB, AKAZE, DINOv2, CLIP
- Deep learning features for improved matching
- Advanced image retrieval system
- ROI masking to focus on relevant image regions

### Key Components

#### Feature Extraction Pipeline
- SIFT descriptors computed for all exploration images
- Codebook generation using K-means clustering
- VLAD encoding for compact image representation
- Nearest neighbor search for localization

#### Navigation State Management
- Position tracking for stuck detection
- Action history for behavior analysis
- Recovery mechanisms for navigation failures
- Visual feedback through OpenCV displays

#### Data Management
- Exploration images stored in `data/images/`
- Cached features in `.npy` and `.pkl` files
- VLAD cache directory for lazy computation
- Database files for persistent storage

## File Structure

### Core Implementation Files
- `player.py` - Manual keyboard controller
- `baseline.py` - SIFT+VLAD baseline implementation
- `autonomous_navigator_robust.py` - Enhanced autonomous navigator
- `autonomous_navigator_perceptrons.py` - Advanced feature-based navigator

### Configuration
- `environment.yaml` - Conda environment specification
- `requirements.txt` - Alternative pip requirements
- `startup.json` - Game configuration with maze IDs

### Data Organization
- `data/images/` - Exploration image database
- `data/exploration/` - Alternative data location
- Cache files: `*.pkl`, `*.npy` for preprocessed features

### Supporting Components
- `monocular-visual-odometry/` - Visual odometry submodule
- `generate_subsamples.bash` - Data processing script

## Development Guidelines

### Player Implementation Pattern
```python
class CustomPlayer(Player):
    def __init__(self):
        # Initialize YOUR attributes first
        self.custom_state = None
        # Then call parent init (which calls reset())
        super().__init__()
    
    def reset(self):
        # Reset player state
        pass
    
    def see(self, fpv):
        # Process current view (BGR format)
        self.current_image = fpv
    
    def act(self):
        # Return Action based on current state
        return Action.FORWARD
    
    def pre_navigation(self):
        # Build databases, load models
        targets = self.get_target_images()  # 4 views: front, right, back, left
```

### Rotation Calibration
- The game uses continuous rotation (not discrete 90° turns)
- A 90° turn requires approximately **36 frames** of LEFT/RIGHT action
- Use `calibrate_rotation.py` to re-calibrate if needed (uses perceptual hashing to detect full rotations)

### Image Processing Considerations
- All images are in BGR format (OpenCV standard)
- Target images provide 4 views: front (0°), right (90°), back (180°), left (270°)
- Camera intrinsic matrix available via `get_camera_intrinsic_matrix()`
- Use `Action.CHECKIN` when believing goal is reached

### Performance Optimization
- Cache feature computations to avoid recomputation
- Use ROI masking to focus on relevant image regions
- Implement lazy loading for large datasets
- Consider memory usage with large feature databases

### Debugging and Visualization
- OpenCV windows for visual feedback
- Logging configured for navigation state tracking
- Target image display for manual verification
- Feature matching visualization for debugging

## Common Issues

### Data Setup
- Ensure exploration data is properly downloaded and placed in `data/` directory
- Verify `startup.json` contains correct maze configuration
- Check conda environment activation before running

### Performance
- Large datasets may require significant memory and processing time
- Consider using subsampled data for faster iteration
- Cache mechanisms help avoid repeated feature computation

### Navigation Failures
- Insufficient feature matches may cause navigation issues
- Lighting and viewpoint changes can affect matching quality
- Stuck detection mechanisms help recover from navigation failures