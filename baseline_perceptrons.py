# Baseline Level 1 - DINOv2 Version
# Replaces SIFT+VLAD with DINOv2 global features for visual place recognition
# Maintains the same graph-based navigation as baseline_lv1.py

from vis_nav_game import Player, Action, Phase
import pygame
import cv2

import numpy as np
import os
import pickle
from sklearn.neighbors import BallTree
from tqdm import tqdm
from natsort import natsorted
import argparse

import torch
import torchvision.transforms as transforms
from PIL import Image

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')


# ==============================================================================
# DINOV2 FEATURE EXTRACTOR
# ==============================================================================

# DINOv2 model options (from smallest to largest):
# - dinov2_vits14: 384-dim (small, fastest)
# - dinov2_vitb14: 768-dim (base)
# - dinov2_vitl14: 1024-dim (large)
# - dinov2_vitg14: 1536-dim (giant, most accurate)

DINOV2_MODELS = {
    'dinov2_vits14': 384,
    'dinov2_vitb14': 768,
    'dinov2_vitl14': 1024,
    'dinov2_vitg14': 1536,
}

class DINOv2Extractor:
    """DINOv2 - State-of-the-art self-supervised vision transformer for global image embeddings"""
    
    def __init__(self, model_name='dinov2_vits14', device=None):
        # Using small model - performed better in testing
        self.model_name = model_name
        self.feature_dim = DINOV2_MODELS.get(model_name, 384)
        
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
        else:
            self.device = device
            
        logging.info(f"Using device: {self.device}")
        
        try:
            self.model = torch.hub.load('facebookresearch/dinov2', model_name)
            self.model = self.model.to(self.device)
            self.model.eval()
            logging.info(f"Loaded DINOv2 model: {model_name}")
        except Exception as e:
            logging.error(f"Failed to load DINOv2: {e}")
            raise RuntimeError(f"Could not load DINOv2 model: {e}")
        
        # Pre-define transform for efficiency
        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def extract(self, img):
        """Extract DINOv2 global embedding from an image (BGR format from OpenCV)"""
        if self.model is None or img is None:
            return None
        
        try:
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            # Transform and add batch dimension
            img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.model(img_tensor)
            
            # Return as numpy array
            return features.squeeze(0).cpu().numpy().astype(np.float32)
        
        except Exception as e:
            logging.warning(f"DINOv2 extraction failed: {e}")
            return None


# ==============================================================================
# KEYBOARD PLAYER WITH DINOV2
# ==============================================================================

# ==============================================================================
# MOVEMENT CONFIGURATION
# ==============================================================================
FRAMES_PER_90_TURN = 36  # Calibrated: frames needed for a 90° turn
FORWARD_BACKWARD_STEPS = 5  # Number of frames for forward/backward movement


class KeyboardPlayerPyGame(Player):
    def __init__(self, force_regenerate=False):
        # Initialize class variables
        self.fpv = None  # First-person view image
        self.last_act = Action.IDLE  # Last action taken by the player
        self.screen = None  # Pygame screen
        self.keymap = None  # Mapping of keyboard keys to actions
        self.force_regenerate = force_regenerate
        
        # Discrete movement state machine
        self.action_queue = []  # Queue of (action, frames_remaining)
        self.current_action = None
        self.frames_remaining = 0
        
        super(KeyboardPlayerPyGame, self).__init__()
        
        # Variables for reading exploration data
        self.save_dir = "data/exploration/"
        if not os.path.exists(self.save_dir):
            print(f"Directory {self.save_dir} does not exist, please download exploration data.")

        # Create cache directory
        self.cache_dir = "cache/"
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # If force regenerate is True, clear existing cache
        if self.force_regenerate:
            self.clear_cache()
            
        # Cache file paths (updated for DINOv2)
        self.dino_descriptors_path = os.path.join(self.cache_dir, "dino_descriptors.npy")
        self.database_path = os.path.join(self.cache_dir, "dino_database.pkl")
        # Note: No graph cache needed - using sequential path retracing

        # Initialize DINOv2 extractor
        self.dino_extractor = DINOv2Extractor()
        
        # Load pre-computed features if available
        self.database = None
        if os.path.exists(self.database_path):
            with open(self.database_path, "rb") as f:
                self.database = pickle.load(f)
            logging.info(f"Loaded DINOv2 database from {self.database_path}")
                
        # Initialize goal location and confidence
        self.goal = None
        self.goal_confidence = 0.0
        self.goal_matched_view = 0  # Which target view matched best (0=front, 1=right, 2=back, 3=left)
        self.goal_view_names = ['Front', 'Right', 'Back', 'Left']
        
        # Rotation needed at goal based on matched view:
        # Front (0): 0°, Right (1): 270° (or -90°), Back (2): 180°, Left (3): 90°
        self.goal_rotations_needed = {0: 0, 1: 3, 2: 2, 3: 1}  # Number of 90° LEFT rotations
        
        # Store image file list for displaying matches
        self.image_files = None
        
        # BallTree for nearest neighbor search (built in pre_nav_compute)
        self.tree = None
        
        # Confidence threshold for navigation suggestions
        self.min_confidence_threshold = 30.0  # Don't suggest if below this confidence
        
    def clear_cache(self):
        """Clear all cache files"""
        cache_files = [
            "dino_descriptors.npy",
            "dino_database.pkl"
        ]
        
        for cache_file in cache_files:
            cache_path = os.path.join(self.cache_dir, cache_file)
            if os.path.exists(cache_path):
                os.remove(cache_path)
                print(f"Removed {cache_path}")
        

    def reset(self):
        # Reset the player state
        self.fpv = None
        self.last_act = Action.IDLE
        self.screen = None
        
        # Reset discrete movement state
        self.action_queue = []
        self.current_action = None
        self.frames_remaining = 0

        # Initialize pygame
        pygame.init()

    def act(self):
        """
        Handle player actions with discrete movements.
        - Arrow keys trigger fixed-duration movements
        - Left/Right: 90° turn (FRAMES_PER_90_TURN frames)
        - Up/Down: Fixed steps (FORWARD_BACKWARD_STEPS frames)
        """
        # Process pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return Action.QUIT
            
            if event.type == pygame.KEYDOWN:
                # Only queue new action if not currently executing one
                if self.frames_remaining == 0:
                    if event.key == pygame.K_LEFT:
                        self.current_action = Action.LEFT
                        self.frames_remaining = FRAMES_PER_90_TURN
                    elif event.key == pygame.K_RIGHT:
                        self.current_action = Action.RIGHT
                        self.frames_remaining = FRAMES_PER_90_TURN
                    elif event.key == pygame.K_UP:
                        self.current_action = Action.FORWARD
                        self.frames_remaining = FORWARD_BACKWARD_STEPS
                    elif event.key == pygame.K_DOWN:
                        self.current_action = Action.BACKWARD
                        self.frames_remaining = FORWARD_BACKWARD_STEPS
                    elif event.key == pygame.K_SPACE:
                        return Action.CHECKIN
                    elif event.key == pygame.K_ESCAPE:
                        return Action.QUIT
                    else:
                        # Any other key shows target images
                        self.show_target_images()
        
        # Execute current action if frames remaining
        if self.frames_remaining > 0:
            self.frames_remaining -= 1
            return self.current_action
        
        return Action.IDLE

    def show_target_images(self):
        """
        Display target images alongside their best matches from the database.
        Shows side-by-side comparison for each view (Front, Right, Back, Left).
        """
        targets = self.get_target_images()

        # Return if the target is not set yet
        if targets is None or len(targets) <= 0:
            return

        # If database is ready, show the detailed matching view
        if self.database is not None and self.tree is not None:
            self.show_target_matches(targets)
        else:
            # Fallback: show simple 2x2 grid if database not ready
            hor1 = cv2.hconcat(targets[:2])
            hor2 = cv2.hconcat(targets[2:])
            concat_img = cv2.vconcat([hor1, hor2])

            w, h = concat_img.shape[:2]
            color = (0, 0, 0)

            concat_img = cv2.line(concat_img, (int(h/2), 0), (int(h/2), w), color, 2)
            concat_img = cv2.line(concat_img, (0, int(w/2)), (h, int(w/2)), color, 2)

            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(concat_img, 'Front View', (10, 25), font, 0.75, color, 1, cv2.LINE_AA)
            cv2.putText(concat_img, 'Right View', (int(h/2) + 10, 25), font, 0.75, color, 1, cv2.LINE_AA)
            cv2.putText(concat_img, 'Back View', (10, int(w/2) + 25), font, 0.75, color, 1, cv2.LINE_AA)
            cv2.putText(concat_img, 'Left View', (int(h/2) + 10, int(w/2) + 25), font, 0.75, color, 1, cv2.LINE_AA)

            cv2.imshow('Target Images (Database not ready)', concat_img)
            cv2.waitKey(1)

    def distance_to_confidence(self, distance):
        """
        Convert distance to confidence score (0-100%).
        Lower distance = higher confidence.
        """
        # Using exponential decay: conf = exp(-distance * scale)
        # Tuned so that distance=0 -> 100%, distance=1 -> ~37%, distance=2 -> ~14%
        confidence = np.exp(-distance * 2.0) * 100
        return min(100.0, max(0.0, confidence))

    def show_target_matches(self, targets):
        """
        Display side-by-side comparison of each target view with its best match.
        Shows: [Target Image | Best Match from Database] for each view.
        Includes confidence scores for all matches.
        """
        view_names = ['Front', 'Right', 'Back', 'Left']
        
        # Process each target view
        all_rows = []
        
        print("\n" + "="*70)
        print("TARGET IMAGE MATCHING RESULTS")
        print("="*70)
        
        for view_idx, target in enumerate(targets):
            # Get top 3 matches
            indices, distances = self.get_top_k_neighbors(target, k=3)
            
            if len(indices) == 0:
                print(f"{view_names[view_idx]:6s}: No matches found!")
                continue
            
            # Calculate confidence for best match
            best_conf = self.distance_to_confidence(distances[0])
            
            # Print match info to console
            print(f"{view_names[view_idx]:6s}: Best Match ID={indices[0]:4d}, "
                  f"Distance={distances[0]:.4f}, Confidence={best_conf:.1f}%")
            for i in range(1, len(indices)):
                conf = self.distance_to_confidence(distances[i])
                print(f"        Match #{i+1}:  ID={indices[i]:4d}, "
                      f"Distance={distances[i]:.4f}, Confidence={conf:.1f}%")
            
            # Create row: [Target | Best Match]
            target_labeled = target.copy()
            h, w = target_labeled.shape[:2]
            
            # Add label bar to target
            cv2.rectangle(target_labeled, (0, 0), (w, 40), (0, 0, 0), -1)
            cv2.putText(target_labeled, f'{view_names[view_idx]} TARGET', (5, 28), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            
            # Load best match image
            best_idx = int(indices[0])
            best_dist = distances[0]
            best_conf = self.distance_to_confidence(best_dist)
            
            match_img = self.load_image_by_index(best_idx)
            
            if match_img is None:
                match_img = np.zeros((h, w, 3), dtype=np.uint8)
                cv2.putText(match_img, 'NOT FOUND', (10, h//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            else:
                match_img = cv2.resize(match_img, (w, h))
            
            # Add label bar to match
            cv2.rectangle(match_img, (0, 0), (w, 40), (0, 0, 0), -1)
            
            # Color code based on confidence
            if best_conf >= 70:
                label_color = (0, 255, 0)    # Green - high confidence
            elif best_conf >= 40:
                label_color = (0, 255, 255)  # Yellow - medium confidence
            else:
                label_color = (0, 0, 255)    # Red - low confidence
            
            cv2.putText(match_img, f'MATCH ID:{best_idx}', (5, 18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, label_color, 1, cv2.LINE_AA)
            cv2.putText(match_img, f'Conf:{best_conf:.0f}% d={best_dist:.3f}', (5, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_color, 1, cv2.LINE_AA)
            
            # Add colored border
            cv2.rectangle(match_img, (0, 0), (w-1, h-1), label_color, 3)
            
            # Concatenate target and match side by side
            row = cv2.hconcat([target_labeled, match_img])
            all_rows.append(row)
        
        print("="*70 + "\n")
        
        # Stack all rows vertically
        if len(all_rows) > 0:
            final_display = cv2.vconcat(all_rows)
            
            # Add title bar
            title_h = 50
            title_bar = np.zeros((title_h, final_display.shape[1], 3), dtype=np.uint8)
            cv2.putText(title_bar, 'TARGET vs BEST MATCH (Green>=70%, Yellow>=40%, Red<40%)',
                       (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Add goal info if available
            if self.goal is not None:
                cv2.putText(title_bar, f'GOAL ID: {self.goal} | Confidence: {self.goal_confidence:.1f}%',
                           (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            
            final_display = cv2.vconcat([title_bar, final_display])
            
            cv2.imshow('Target Matching (Press any key to view)', final_display)
            cv2.waitKey(1)

    def load_image_by_index(self, index):
        """Load an exploration image by its index"""
        if self.image_files is None:
            self.image_files = natsorted([x for x in os.listdir(self.save_dir) 
                                          if x.endswith(('.png', '.jpg', '.jpeg'))])
        
        if 0 <= index < len(self.image_files):
            img_path = os.path.join(self.save_dir, self.image_files[index])
            return cv2.imread(img_path)
        return None

    def set_target_images(self, images):
        """
        Set target images
        """
        super(KeyboardPlayerPyGame, self).set_target_images(images)
        self.show_target_images()

    def display_img_from_id(self, id, window_name):
        """
        Display image from database based on its ID using OpenCV
        """
        img = self.load_image_by_index(int(id))
        if img is not None:
            cv2.imshow(window_name, img)
            cv2.waitKey(1)
        else:
            print(f"Image with ID {id} does not exist")

    def compute_dino_features(self):
        """
        Compute DINOv2 features for all images in the data directory.
        Returns a list of feature vectors (one per image).
        """
        files = natsorted([x for x in os.listdir(self.save_dir) if x.endswith(('.png', '.jpg', '.jpeg'))])
        self.image_files = files  # Store for later use
        
        dino_features = []
        for img_file in tqdm(files, desc="Extracting DINOv2 features"):
            img = cv2.imread(os.path.join(self.save_dir, img_file))
            
            if img is None:
                logging.warning(f"Failed to load {img_file}, using zero vector")
                dino_features.append(np.zeros(self.dino_extractor.feature_dim, dtype=np.float32))
                continue
            
            # Extract DINOv2 embedding
            embedding = self.dino_extractor.extract(img)
            
            if embedding is None:
                logging.warning(f"Failed to extract features from {img_file}, using zero vector")
                dino_features.append(np.zeros(self.dino_extractor.feature_dim, dtype=np.float32))
            else:
                dino_features.append(embedding)
        
        return dino_features
    
    def get_dino_embedding(self, img):
        """
        Compute DINOv2 embedding for a single image.
        This replaces get_VLAD() from the original baseline.
        """
        embedding = self.dino_extractor.extract(img)
        
        if embedding is None:
            return np.zeros(self.dino_extractor.feature_dim, dtype=np.float32)
        
        # L2 normalize for consistent comparison
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
            
        return embedding

    def get_neighbor(self, img):
        """
        Find the nearest neighbor in the database based on DINOv2 embedding.
        Returns (index, distance, confidence)
        """
        # Get the DINOv2 embedding of the image
        q_embedding = self.get_dino_embedding(img).reshape(1, -1)
        # Query the BallTree for nearest neighbor
        distances, indices = self.tree.query(q_embedding, 1)
        
        index = indices[0][0]
        distance = distances[0][0]
        confidence = self.distance_to_confidence(distance)
        
        return index, distance, confidence
    
    def get_top_k_neighbors(self, img, k=3):
        """
        Find the top k nearest neighbors in the database based on DINOv2 embedding.
        Returns (indices, distances)
        """
        if self.tree is None:
            return np.array([]), np.array([])
        
        q_embedding = self.get_dino_embedding(img).reshape(1, -1)
        distances, indices = self.tree.query(q_embedding, k=k)
        return indices[0], distances[0]

    def pre_nav_compute(self):
        """
        Build the database of DINOv2 embeddings.
        Uses sequential path retracing instead of graph-based navigation.
        """
        # Compute DINOv2 features for all images
        if self.database is None:
            logging.info("Computing DINOv2 features for all exploration images...")
            self.database = self.compute_dino_features()
            
            # L2 normalize all embeddings
            normalized_db = []
            for emb in self.database:
                norm = np.linalg.norm(emb)
                if norm > 0:
                    normalized_db.append(emb / norm)
                else:
                    normalized_db.append(emb)
            self.database = normalized_db
            
            # Save to cache
            with open(self.database_path, "wb") as f:
                pickle.dump(self.database, f)
            logging.info(f"DINOv2 database saved to {self.database_path}")
        else:
            logging.info(f"Using cached DINOv2 database ({len(self.database)} embeddings)")
        
        # Build BallTree for fast nearest neighbor search
        logging.info("Building BallTree...")
        self.tree = BallTree(self.database, leaf_size=64)
        
        logging.info(f"Pre-navigation setup complete!")
        logging.info(f"Database contains {len(self.database)} images")
        logging.info(f"Navigation: Sequential path retracing (no graph needed)")

    def pre_navigation(self):
        """
        Computations to perform before entering navigation and after exiting exploration
        """
        super(KeyboardPlayerPyGame, self).pre_navigation()
        self.pre_nav_compute()
        
    def display_next_best_view(self):
        """
        Display the next best view using sequential path retracing.
        Simply moves toward goal along the exploration sequence.
        Includes confidence threshold check.
        """
        # Get current position
        current_index, current_dist, current_conf = self.get_neighbor(self.fpv)
        
        if self.goal is None:
            print("Goal not set yet!")
            return
        
        # Check confidence threshold
        if current_conf < self.min_confidence_threshold:
            print(f"\n{'='*60}")
            print(f"⚠️  LOW CONFIDENCE - CANNOT PROVIDE NAVIGATION")
            print(f"{'='*60}")
            print(f"Current Confidence: {current_conf:.1f}%")
            print(f"Minimum Required:   {self.min_confidence_threshold:.1f}%")
            print(f"")
            print(f"Suggestion: Move around to get a clearer view")
            print(f"            or look for distinctive features.")
            print(f"{'='*60}\n")
            return
        
        # Calculate direction and distance to goal
        distance_to_goal = abs(self.goal - current_index)
        
        if distance_to_goal <= 2:  # Close to goal
            rotations = self.goal_rotations_needed[self.goal_matched_view]
            rotation_str = f"{rotations * 90}° LEFT" if rotations > 0 else "None (facing front)"
            
            print(f"\n{'='*60}")
            print(f"🎯 GOAL REACHED!")
            print(f"{'='*60}")
            print(f"Current ID: {current_index} (Confidence: {current_conf:.1f}%)")
            print(f"Goal ID: {self.goal} (Confidence: {self.goal_confidence:.1f}%)")
            print(f"Matched View: {self.goal_view_names[self.goal_matched_view]}")
            print(f"")
            print(f"🔄 ROTATION NEEDED: {rotation_str}")
            if rotations > 0:
                print(f"   Press LEFT {rotations} time(s) to face the front view")
            print(f"{'='*60}\n")
            self.display_img_from_id(self.goal, "GOAL - You are here!")
            return
        
        # Determine direction: +1 if goal is ahead, -1 if goal is behind
        direction = 1 if self.goal > current_index else -1
        direction_str = "FORWARD →" if direction > 0 else "← BACKWARD"
        
        # Next view is simply one step toward the goal
        next_view = current_index + direction
        
        # Clamp to valid range
        next_view = max(0, min(next_view, len(self.database) - 1))
        
        # Print navigation info
        print(f"\n{'='*60}")
        print(f"NAVIGATION STATUS (Sequential Path Retracing)")
        print(f"{'='*60}")
        print(f"Current Position: ID {current_index:4d} (Confidence: {current_conf:.1f}%)")
        print(f"Goal Position:    ID {self.goal:4d} (Confidence: {self.goal_confidence:.1f}%)")
        print(f"Goal Matched View: {self.goal_view_names[self.goal_matched_view]}")
        print(f"Distance to Goal: {distance_to_goal} images")
        print(f"Direction:        {direction_str}")
        print(f"Next Best View:   ID {next_view}")
        print(f"{'='*60}\n")
        
        # Display the next best view
        self.display_img_from_id(next_view, f"Next Best View (ID: {next_view})")


    def see(self, fpv):
        """
        Set the first-person view input
        """

        # Return if fpv is not available
        if fpv is None or len(fpv.shape) < 3:
            return

        self.fpv = fpv

        # If the pygame screen has not been initialized, initialize it with the size of the fpv image
        # This allows subsequent rendering of the first-person view image onto the pygame screen
        if self.screen is None:
            h, w, _ = fpv.shape
            self.screen = pygame.display.set_mode((w, h))

        def convert_opencv_img_to_pygame(opencv_image):
            """
            Convert OpenCV images for Pygame.

            see https://blanktar.jp/blog/2016/01/pygame-draw-opencv-image.html
            """
            opencv_image = opencv_image[:, :, ::-1]  # BGR->RGB
            shape = opencv_image.shape[1::-1]  # (height,width,Number of colors) -> (width, height)
            pygame_image = pygame.image.frombuffer(opencv_image.tobytes(), shape, 'RGB')

            return pygame_image

        pygame.display.set_caption("KeyboardPlayer:fpv")

        # If game has started
        if self._state:
            # If in exploration stage
            if self._state[1] == Phase.EXPLORATION:
                # Nothing to do here since exploration data has been provided
                pass
            
            # If in navigation stage
            elif self._state[1] == Phase.NAVIGATION:
                if self.goal is None:
                    # Match ALL 4 target views and pick the one with highest confidence
                    targets = self.get_target_images()
                    
                    best_view_idx = 0
                    best_goal_id = None
                    best_distance = float('inf')
                    best_confidence = 0.0
                    
                    print(f"\n{'='*70}")
                    print(f"MULTI-VIEW GOAL MATCHING")
                    print(f"{'='*70}")
                    
                    for view_idx, target in enumerate(targets):
                        goal_index, goal_dist, goal_conf = self.get_neighbor(target)
                        view_name = self.goal_view_names[view_idx]
                        
                        print(f"{view_name:6s} View: ID={goal_index:4d}, "
                              f"Distance={goal_dist:.4f}, Confidence={goal_conf:.1f}%")
                        
                        if goal_conf > best_confidence:
                            best_confidence = goal_conf
                            best_distance = goal_dist
                            best_goal_id = goal_index
                            best_view_idx = view_idx
                    
                    # Set goal based on best matching view
                    self.goal = best_goal_id
                    self.goal_confidence = best_confidence
                    self.goal_matched_view = best_view_idx
                    
                    # Calculate rotation needed at goal
                    rotations = self.goal_rotations_needed[best_view_idx]
                    rotation_str = f"{rotations * 90}°" if rotations > 0 else "0°"
                    
                    print(f"")
                    print(f"{'='*70}")
                    print(f"✅ GOAL SELECTED: {self.goal_view_names[best_view_idx]} View")
                    print(f"   Goal ID: {self.goal}")
                    print(f"   Confidence: {best_confidence:.1f}%")
                    print(f"   Distance: {best_distance:.4f}")
                    print(f"")
                    print(f"🔄 At goal, rotate {rotation_str} LEFT to face front view")
                    if rotations == 0:
                        print(f"   (No rotation needed - front view matched best)")
                    elif rotations == 1:
                        print(f"   (Left view matched - turn LEFT once)")
                    elif rotations == 2:
                        print(f"   (Back view matched - turn LEFT twice)")
                    elif rotations == 3:
                        print(f"   (Right view matched - turn LEFT 3 times or RIGHT once)")
                    print(f"{'='*70}\n")
                    
                    # Show target matching visualization
                    self.show_target_images()
                                
                # Key the state of the keys
                keys = pygame.key.get_pressed()
                # If 'q' key is pressed, then display the next best view based on the current FPV
                if keys[pygame.K_q]:
                    self.display_next_best_view()

        # Display the first-person view image on the pygame screen
        rgb = convert_opencv_img_to_pygame(fpv)
        self.screen.blit(rgb, (0, 0))
        pygame.display.update()


if __name__ == "__main__":
    import vis_nav_game
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Baseline Level 1 with DINOv2 Features')
    parser.add_argument('--force-regenerate', '-f', action='store_true', 
                        help='Force regenerate all cache files (DINOv2 database, graph)')
    parser.add_argument('--clear-cache', '-c', action='store_true',
                        help='Clear cache and exit without running the game')
    
    args = parser.parse_args()
    
    # Create player instance
    player = KeyboardPlayerPyGame(force_regenerate=args.force_regenerate)
    
    # If only clearing cache, exit after clearing
    if args.clear_cache:
        player.clear_cache()
        print("Cache cleared successfully!")
        exit(0)
    
    # Start the game with the KeyboardPlayerPyGame player
    vis_nav_game.play(the_player=player)
