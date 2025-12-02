# Robust Autonomous Navigator - SIFT+VLAD with Intelligent Navigation
# Based on baseline.py proven approach with smart pathfinding

from vis_nav_game import Player, Action, Phase
import pygame
import cv2
import numpy as np
import os
import pickle
from sklearn.cluster import KMeans
from sklearn.neighbors import BallTree
from tqdm import tqdm
from natsort import natsorted
import logging
from collections import deque

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')


class RobustAutonomousNavigator(Player):
    """
    Autonomous navigator that reliably navigates mazes using:
    - SIFT+VLAD for robust image matching (proven baseline approach)
    - Smart lookahead strategy for pathfinding
    - SIFT feature matching for turn detection
    - Stuck detection and recovery
    """
    
    def __init__(self):
        # Initialize attributes BEFORE calling super().__init__()
        # because parent's __init__ calls reset() which needs these
        
        # Exploration data directory
        self.save_dir = "data/exploration/"
        if not os.path.exists(self.save_dir):
            raise FileNotFoundError(f"Directory {self.save_dir} does not exist")
        
        # SIFT detector
        self.sift = cv2.SIFT_create()
        
        # VLAD database components
        self.sift_descriptors = None
        self.codebook = None
        self.database = None
        self.tree = None
        self.exploration_images = []
        
        # Navigation state
        self.fpv = None
        self.goal_id = None
        self.current_id = None
        self.num_images = 0
        
        # Position tracking for stuck detection
        self.position_history = deque(maxlen=20)
        self.action_history = deque(maxlen=5)
        self.consecutive_forward = 0
        self.recovery_queue = deque()
        
        # Visualization windows
        self.show_visualization = True
        self.visualization_window = None
        self.target_comparison_window = None
        
        # Lazy indexing option to skip full precompute
        self.lazy_indexing = True
        self.vlad_cache_dir = os.path.join(os.getcwd(), "vlad_cache")
        os.makedirs(self.vlad_cache_dir, exist_ok=True)
        
        # Now call parent init (which calls reset())
        super(RobustAutonomousNavigator, self).__init__()
        
        # Load cached data if available
        if os.path.exists("sift_descriptors.npy"):
            self.sift_descriptors = np.load("sift_descriptors.npy")
        if os.path.exists("codebook.pkl"):
            with open("codebook.pkl", "rb") as f:
                self.codebook = pickle.load(f)
        
        logging.info("Robust Autonomous Navigator initialized")
    
    def reset(self):
        """Reset navigation state"""
        self.fpv = None
        self.goal_id = None
        self.current_id = None
        self.position_history.clear()
        self.action_history.clear()
        self.consecutive_forward = 0
    
    def compute_sift_features(self):
        """Extract SIFT features from all exploration images"""
        files = natsorted([x for x in os.listdir(self.save_dir) if x.endswith('.jpg')])
        self.num_images = len(files)
        sift_descriptors = []
        
        logging.info(f"Computing SIFT features for {self.num_images} images...")
        for img_file in tqdm(files, desc="Extracting SIFT"):
            img = cv2.imread(os.path.join(self.save_dir, img_file))
            self.exploration_images.append(img)
            _, des = self.sift.detectAndCompute(img, None)
            if des is not None:
                sift_descriptors.extend(des)
        
        return np.asarray(sift_descriptors)
    
    def get_VLAD(self, img):
        """Compute VLAD descriptor (same as baseline.py)"""
        _, des = self.sift.detectAndCompute(img, None)
        
        if des is None or len(des) == 0:
            return np.zeros(self.codebook.n_clusters * 128)
        
        pred_labels = self.codebook.predict(des)
        centroids = self.codebook.cluster_centers_
        k = self.codebook.n_clusters
        
        VLAD_feature = np.zeros([k, des.shape[1]])
        
        for i in range(k):
            if np.sum(pred_labels == i) > 0:
                VLAD_feature[i] = np.sum(des[pred_labels == i, :] - centroids[i], axis=0)
        
        VLAD_feature = VLAD_feature.flatten()
        VLAD_feature = np.sign(VLAD_feature) * np.sqrt(np.abs(VLAD_feature))
        norm = np.linalg.norm(VLAD_feature)
        if norm > 0:
            VLAD_feature = VLAD_feature / norm
        
        return VLAD_feature
    
    def get_neighbor(self, img, k=1):
        """Find k nearest neighbors using VLAD.
        If lazy indexing enabled, compute per-image VLADs on demand and do linear search.
        """
        q_VLAD = self.get_VLAD(img)
        
        if not self.lazy_indexing:
            distances, indices = self.tree.query(q_VLAD.reshape(1, -1), k)
            return indices[0], distances[0]
        
        # Lazy mode: linear scan over cached per-image VLADs
        best = []  # list of (distance, index)
        for idx, db_img in enumerate(self.exploration_images):
            cache_file = os.path.join(self.vlad_cache_dir, f"{idx}.npy")
            if os.path.exists(cache_file):
                v = np.load(cache_file)
            else:
                v = self.get_VLAD(db_img)
                np.save(cache_file, v)
            # Euclidean distance
            d = np.linalg.norm(q_VLAD - v)
            best.append((d, idx))
        best.sort(key=lambda x: x[0])
        topk = best[:k]
        indices = [i for _, i in topk]
        distances = [d for d, _ in topk]
        return indices, distances
    
    def compute_turn_direction(self, current_img, target_img):
        """
        Use SIFT feature matching to determine if we need to turn.
        Returns: -1 (turn left), 0 (go forward), 1 (turn right)
        """
        # Extract SIFT features
        kp1, des1 = self.sift.detectAndCompute(current_img, None)
        kp2, des2 = self.sift.detectAndCompute(target_img, None)
        
        if des1 is None or des2 is None or len(des1) < 10 or len(des2) < 10:
            return 0  # Not enough features, go forward
        
        # Match features using BFMatcher
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)
        
        # Apply ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < 10:
            return 0  # Not enough good matches
        
        # Calculate horizontal displacement of matched keypoints
        x_displacements = []
        for match in good_matches:
            pt1_x = kp1[match.queryIdx].pt[0]
            pt2_x = kp2[match.trainIdx].pt[0]
            displacement = pt2_x - pt1_x
            x_displacements.append(displacement)
        
        median_displacement = np.median(x_displacements)
        
        # Determine turn direction
        # Threshold of 25 pixels for 320-wide images
        if median_displacement > 25:
            return 1  # Turn right
        elif median_displacement < -25:
            return -1  # Turn left
        else:
            return 0  # Go forward
    
    def is_stuck(self):
        """Detect if robot is stuck in same location"""
        if len(self.position_history) < 15:
            return False
        
        recent = list(self.position_history)[-15:]
        unique = len(set(recent))
        
        # Stuck if visiting very few unique positions
        return unique <= 3
    
    def pre_navigation(self):
        """Build VLAD database before navigation"""
        super(RobustAutonomousNavigator, self).pre_navigation()
        
        # Load exploration images list
        files = natsorted([x for x in os.listdir(self.save_dir) if x.endswith('.jpg')])
        self.num_images = len(files)
        logging.info("Loading exploration images...")
        self.exploration_images = []
        for img_file in tqdm(files, desc="Loading images"):
            img = cv2.imread(os.path.join(self.save_dir, img_file))
            self.exploration_images.append(img)
        
        # Build or load codebook (requires SIFT descriptors only if codebook missing)
        if self.codebook is None:
            if self.sift_descriptors is None:
                logging.info("Computing SIFT features for codebook...")
                self.sift_descriptors = self.compute_sift_features()
                np.save("sift_descriptors.npy", self.sift_descriptors)
            logging.info("Building codebook (K-means clustering)...")
            self.codebook = KMeans(
                n_clusters=128,
                init='k-means++',
                n_init=5,
                verbose=0
            ).fit(self.sift_descriptors)
            with open("codebook.pkl", "wb") as f:
                pickle.dump(self.codebook, f)
        else:
            logging.info("Loaded codebook from cache")
        
        # Load or compute VLAD database
        if self.lazy_indexing:
            # Skip full precompute; we'll compute per-image VLADs on demand
            self.database = None
            self.tree = None
            logging.info("Lazy indexing enabled: skipping full VLAD/BallTree build")
        else:
            vlad_cache_path = "vlad_database.npy"
            if os.path.exists(vlad_cache_path):
                cached = np.load(vlad_cache_path)
                if cached.shape[0] == self.num_images:
                    logging.info("Loaded VLAD database from cache")
                    self.database = cached
                else:
                    logging.info("VLAD cache size mismatch. Recomputing VLAD database...")
                    self.database = []
                    for img in tqdm(self.exploration_images, desc="Computing VLAD"):
                        vlad = self.get_VLAD(img)
                        self.database.append(vlad)
                    self.database = np.asarray(self.database)
                    np.save(vlad_cache_path, self.database)
            else:
                logging.info("Computing VLAD database...")
                self.database = []
                for img in tqdm(self.exploration_images, desc="Computing VLAD"):
                    vlad = self.get_VLAD(img)
                    self.database.append(vlad)
                self.database = np.asarray(self.database)
                np.save(vlad_cache_path, self.database)
            
            # Load or build BallTree
            balltree_cache_path = "balltree.pkl"
            if os.path.exists(balltree_cache_path):
                try:
                    with open(balltree_cache_path, "rb") as f:
                        self.tree = pickle.load(f)
                    # Ensure the tree matches database size by a quick query check
                    _ = self.tree.query(self.database[0].reshape(1, -1), k=1)
                    logging.info("Loaded BallTree from cache")
                except Exception:
                    logging.info("BallTree cache invalid. Rebuilding...")
                    self.tree = BallTree(self.database, leaf_size=64)
                    with open(balltree_cache_path, "wb") as f:
                        pickle.dump(self.tree, f)
            else:
                logging.info("Building BallTree for fast search...")
                self.tree = BallTree(self.database, leaf_size=64)
                with open(balltree_cache_path, "wb") as f:
                    pickle.dump(self.tree, f)
            logging.info(f"Ready! Database: {len(self.database)} images")
    
    def find_goal(self):
        """Find goal image ID from target front view"""
        targets = self.get_target_images()
        if targets is None or len(targets) == 0:
            logging.error("No target images available")
            return None
        
        # Match all 4 views
        goal_candidates = []
        matched_images = []
        for i, target in enumerate(targets):
            indices, distances = self.get_neighbor(target, k=1)
            goal_candidates.append((indices[0], distances[0]))
            matched_images.append(self.exploration_images[indices[0]])
            logging.info(f"Target view {i}: ID {indices[0]} (dist: {distances[0]:.4f})")
        
        # Use front view (index 0) as primary goal
        goal_id = goal_candidates[0][0]
        logging.info(f"Primary goal: Image {goal_id}")
        
        # Show target comparison window
        if self.show_visualization:
            self.show_target_comparison(targets, matched_images, goal_candidates)
        
        return goal_id
    
    def show_target_comparison(self, targets, matched_images, goal_info):
        """Display target images vs matched database images"""
        view_names = ['Front', 'Right', 'Back', 'Left']
        
        # Create comparison grid: 4 rows x 2 columns
        rows = []
        for i in range(4):
            # Resize images to consistent size
            target_resized = cv2.resize(targets[i], (320, 240))
            matched_resized = cv2.resize(matched_images[i], (320, 240))
            
            # Add labels
            target_labeled = target_resized.copy()
            matched_labeled = matched_resized.copy()
            
            cv2.putText(target_labeled, f"{view_names[i]} Target", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(matched_labeled, f"Matched: ID {goal_info[i][0]}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(matched_labeled, f"Dist: {goal_info[i][1]:.4f}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Concatenate horizontally
            row = np.hstack([target_labeled, matched_labeled])
            rows.append(row)
        
        # Stack all rows vertically
        comparison = np.vstack(rows)
        
        # Display
        cv2.imshow('Target Comparison', comparison)
        cv2.waitKey(1)
    
    def show_navigation_visualization(self, current_img, target_img, action, current_id, target_id):
        """Display current navigation state"""
        # Resize images
        current_resized = cv2.resize(current_img, (320, 240))
        target_resized = cv2.resize(target_img, (320, 240))
        
        # Create visualization
        current_labeled = current_resized.copy()
        target_labeled = target_resized.copy()
        
        # Add labels to current view
        cv2.putText(current_labeled, f"Current View (ID: {current_id})", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(current_labeled, f"Goal: {self.goal_id}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Action text with color
        action_text = str(action).split('.')[-1]
        action_color = (0, 255, 0) if action_text == 'FORWARD' else (0, 165, 255)
        cv2.putText(current_labeled, f"Action: {action_text}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, action_color, 2)
        
        # Add labels to target view
        cv2.putText(target_labeled, f"Target (ID: {target_id})", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        dist_to_goal = abs(self.goal_id - current_id)
        cv2.putText(target_labeled, f"Distance: {dist_to_goal} images", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Progress bar
        if self.goal_id != current_id:
            progress = 1.0 - (dist_to_goal / abs(self.goal_id - self.position_history[0] if len(self.position_history) > 0 else current_id))
            progress = max(0, min(1, progress))
        else:
            progress = 1.0
        
        bar_width = 300
        bar_height = 20
        cv2.rectangle(target_labeled, (10, 200), (10 + bar_width, 200 + bar_height),
                     (100, 100, 100), -1)
        cv2.rectangle(target_labeled, (10, 200), (10 + int(bar_width * progress), 200 + bar_height),
                     (0, 255, 0), -1)
        cv2.putText(target_labeled, f"{int(progress * 100)}%", (130, 215),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Concatenate horizontally
        visualization = np.hstack([current_labeled, target_labeled])
        
        # Display
        cv2.imshow('Navigation Visualization', visualization)
        cv2.waitKey(1)
    
    def select_action(self):
        """
        Select navigation action using:
        1. VLAD matching for localization
        2. Lookahead strategy for pathfinding
        3. SIFT matching for turn detection
        """
        
        if self.fpv is None:
            return Action.IDLE
        
        # Localize current position
        indices, distances = self.get_neighbor(self.fpv, k=1)
        self.current_id = indices[0]
        confidence = distances[0]
        
        # Track position
        self.position_history.append(self.current_id)
        
        # Log progress
        if len(self.position_history) % 25 == 0:
            dist_to_goal = abs(self.goal_id - self.current_id)
            logging.info(
                f"Position: {self.current_id}, Goal: {self.goal_id}, "
                f"Distance: {dist_to_goal}, Confidence: {confidence:.4f}"
            )
        
        # Check if goal reached
        if abs(self.current_id - self.goal_id) <= 2:
            logging.info("✓ Goal reached! Checking in...")
            return Action.CHECKIN
        
        # Determine next target for lookahead
        direction = 1 if self.goal_id > self.current_id else -1
        distance_to_goal = abs(self.goal_id - self.current_id)
        
        # Adaptive lookahead
        if distance_to_goal > 30:
            lookahead = 7
        elif distance_to_goal > 10:
            lookahead = 5
        else:
            lookahead = 3
        
        target_id = self.current_id + direction * lookahead
        target_id = max(0, min(target_id, self.num_images - 1))
        
        # Get target image
        if target_id < len(self.exploration_images):
            target_img = self.exploration_images[target_id]
        else:
            return Action.FORWARD
        
        # Visualize before computing turn (we'll update with action later)
        action = None  # Will be set below
        
        # Recovery sequence if stuck or in recovery mode
        if self.recovery_queue:
            action = self.recovery_queue.popleft()
            self.action_history.append(action)
            if self.show_visualization:
                self.show_navigation_visualization(self.fpv, target_img, action,
                                                  self.current_id, target_id)
            return action
        
        if self.is_stuck():
            logging.warning("Stuck detected! Initiating back-off and centering...")
            self.consecutive_forward = 0
            # Back off to get away from walls
            self.recovery_queue.extend([Action.BACKWARD, Action.BACKWARD, Action.BACKWARD])
            # Small forward to stabilize
            self.recovery_queue.append(Action.FORWARD)
            # Centering sweep: try right then left
            self.recovery_queue.extend([Action.RIGHT, Action.FORWARD, Action.LEFT, Action.FORWARD])
            # Execute first recovery step immediately
            action = self.recovery_queue.popleft()
            self.action_history.append(action)
            if self.show_visualization:
                self.show_navigation_visualization(self.fpv, target_img, action,
                                                  self.current_id, target_id)
            return action
        
        # Compute turn direction using SIFT matching
        turn = self.compute_turn_direction(self.fpv, target_img)
        
        # Select action based on turn direction
        if turn == 0:
            # Aligned - move forward
            action = Action.FORWARD
            self.consecutive_forward += 1
        elif turn == 1:
            # Need to turn right
            action = Action.RIGHT
            self.consecutive_forward = 0
        else:  # turn == -1
            # Need to turn left
            action = Action.LEFT
            self.consecutive_forward = 0
        
        # Force forward movement after too many turns
        if self.consecutive_forward == 0 and len(self.action_history) >= 3:
            recent_actions = list(self.action_history)[-3:]
            if all(a in [Action.LEFT, Action.RIGHT] for a in recent_actions):
                logging.info("Too many turns, forcing forward")
                action = Action.FORWARD
                self.consecutive_forward = 1
        
        # Track action
        self.action_history.append(action)
        
        # Show visualization
        if self.show_visualization:
            self.show_navigation_visualization(self.fpv, target_img, action, 
                                              self.current_id, target_id)
        
        return action
    
    def act(self):
        """Main action loop"""
        if self._state is None:
            return Action.IDLE
        
        phase = self._state[1]
        
        if phase == Phase.EXPLORATION:
            return Action.IDLE
        
        if phase == Phase.NAVIGATION:
            if self.goal_id is None:
                self.goal_id = self.find_goal()
                if self.goal_id is None:
                    logging.error("Failed to find goal")
                    return Action.IDLE
            
            return self.select_action()
        
        return Action.IDLE
    
    def see(self, fpv):
        """Receive first-person view"""
        if fpv is not None and len(fpv.shape) == 3:
            self.fpv = fpv.copy()


if __name__ == "__main__":
    import vis_nav_game
    
    print("=" * 70)
    print("Robust Autonomous Navigator")
    print("SIFT+VLAD image matching + Smart pathfinding")
    print("=" * 70)
    
    player = RobustAutonomousNavigator()
    vis_nav_game.play(the_player=player)
