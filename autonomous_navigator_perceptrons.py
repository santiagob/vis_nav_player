# Autonomous Navigator using Perceptrons-based Features and Weighted Graph Navigation
# Implements full autonomous navigation with visual servoing and intelligent pathfinding

import numpy as np
import cv2
import os
import pickle
import logging
from natsort import natsorted
from tqdm import tqdm
from collections import deque
from vis_nav_game import Player, Action, Phase
import torch
import torchvision.transforms as transforms
from PIL import Image
import pygame

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

# ==============================================================================
# FEATURE EXTRACTORS (Copied from baseline_perceptrons.py)
# ==============================================================================

class FeatureExtractor:
    """Base class for feature extractors"""
    
    def __init__(self, feature_dim=512):
        self.feature_dim = feature_dim
    
    def extract(self, img):
        """Extract features from image"""
        raise NotImplementedError


class ORBExtractor(FeatureExtractor):
    """ORB - Fast, Rotation-Invariant, Binary Features with ROI masking"""

    def __init__(self, n_features=10000, use_roi=True):
        super().__init__(feature_dim=32)  # ORB descriptors are 32 bytes (256 bits)
        self.orb = cv2.ORB_create(
            nfeatures=n_features,
            scaleFactor=1.6,        # Multi-scale detection
            nlevels=8,              # Number of pyramid levels
            edgeThreshold=15,       # Border where features are not detected
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,  # Better feature quality
            patchSize=128,
            fastThreshold=20
        )
        self.use_roi = use_roi

    def extract(self, img):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply ROI mask to focus on middle band (ignore ceiling and floor)
        if self.use_roi:
            h, w = gray.shape
            mask = np.zeros_like(gray)

            # Focus on middle 80% vertical (expanded for better matching)
            y_start = int(h * 0.1)  # Was 0.4
            y_end = int(h * 0.9)    # Was 0.8
            mask[y_start:y_end, :] = 255

            _, des = self.orb.detectAndCompute(gray, mask)
        else:
            _, des = self.orb.detectAndCompute(gray, None)

        return des


class AKAZEExtractor(FeatureExtractor):
    """AKAZE - Fast Local Feature Detector with ROI masking"""

    def __init__(self, use_roi=True):
        super().__init__(feature_dim=61)  # AKAZE descriptors are 61 bytes
        self.akaze = cv2.AKAZE_create(
            descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
            descriptor_size=0,
            descriptor_channels=3,
            threshold=0.001,  # Lower threshold for more features
            nOctaves=4,
            nOctaveLayers=4
        )
        self.use_roi = use_roi

    def extract(self, img):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply ROI mask to focus on middle band (ignore ceiling and floor)
        if self.use_roi:
            h, w = gray.shape
            mask = np.zeros_like(gray)

            # Focus on middle 80% vertical (expanded for better matching)
            y_start = int(h * 0.1)  # Was 0.2
            y_end = int(h * 0.9)    # Was 0.8
            mask[y_start:y_end, :] = 255

            _, des = self.akaze.detectAndCompute(gray, mask)
        else:
            _, des = self.akaze.detectAndCompute(gray, None)

        return des


class DINOv2Extractor(FeatureExtractor):
    """DINOv2 - State-of-the-art self-supervised vision transformer"""
    
    def __init__(self, model_name='dinov2_vits14', device='cpu'):
        super().__init__(feature_dim=384)
        self.device = device
        self.model_name = model_name
        
        try:
            self.model = torch.hub.load('facebookresearch/dinov2', model_name)
            self.model = self.model.to(device)
            self.model.eval()
            logging.info(f"Loaded DINOv2 model: {model_name}")
        except Exception as e:
            logging.warning(f"Failed to load DINOv2: {e}. Falling back to ORB.")
            self.model = None
    
    def extract(self, img):
        if self.model is None or img is None:
            return None
        
        try:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            transform = transforms.Compose([
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
            
            img_tensor = transform(pil_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                features = self.model(img_tensor)
            
            return features.squeeze(0).cpu().numpy().astype(np.float32)
        
        except Exception as e:
            logging.warning(f"DINOv2 extraction failed: {e}")
            return None


class CLIPExtractor(FeatureExtractor):
    """CLIP - Contrastive Language-Image Pre-training"""
    
    def __init__(self, model_name='ViT-B/32', device='cpu'):
        super().__init__(feature_dim=512)
        self.device = device
        
        try:
            import clip
            self.model, self.preprocess = clip.load(model_name, device=device)
            self.model.eval()
            logging.info(f"Loaded CLIP model: {model_name}")
        except Exception as e:
            logging.warning(f"Failed to load CLIP: {e}. Falling back to ORB.")
            self.model = None
            self.preprocess = None
    
    def extract(self, img):
        if self.model is None or img is None:
            return None
        
        try:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            img_tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                image_features = self.model.encode_image(img_tensor)
            
            return image_features.squeeze(0).cpu().numpy().astype(np.float32)
        
        except Exception as e:
            logging.warning(f"CLIP extraction failed: {e}")
            return None


class ImageRetrievalSystem:
    """Advanced image retrieval with multiple feature types"""
    
    def __init__(self, descriptor_type='orb'):
        self.descriptor_type = descriptor_type
        self.database = None
        self.tree = None
        self.descriptors = None
        self.feature_extractor = self._init_extractor(descriptor_type)
        self.images = []
    
    def _init_extractor(self, descriptor_type):
        """Initialize feature extractor"""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        if descriptor_type == 'dinov2':
            try:
                return DINOv2Extractor(device=device)
            except:
                logging.warning("DINOv2 not available, using ORB")
                return ORBExtractor()
        elif descriptor_type == 'clip':
            try:
                return CLIPExtractor(device=device)
            except:
                logging.warning("CLIP not available, using ORB")
                return ORBExtractor()
        elif descriptor_type == 'akaze':
            return AKAZEExtractor()
        else:
            return ORBExtractor()
    
    def load_images_only(self, images_dir):
        """Load images without rebuilding features (for use with cached descriptors)"""
        files = natsorted([x for x in os.listdir(images_dir)
                          if x.endswith(('.jpg', '.png', '.jpeg'))])

        self.images = []
        for img_file in tqdm(files, desc="Loading images"):
            img_path = os.path.join(images_dir, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                self.images.append(img)
            else:
                logging.warning(f"Failed to load {img_path}")
                # Add placeholder to maintain index alignment
                self.images.append(np.zeros((160, 120, 3), dtype=np.uint8))

        logging.info(f"Loaded {len(self.images)} images")

    def build_index(self, images_dir):
        """Build retrieval index from images"""
        from sklearn.neighbors import BallTree

        files = natsorted([x for x in os.listdir(images_dir)
                          if x.endswith(('.jpg', '.png', '.jpeg'))])

        logging.info(f"Building retrieval index for {len(files)} images...")
        descriptors = []
        self.images = []
        
        for img_file in tqdm(files, desc="Extracting features"):
            img_path = os.path.join(images_dir, img_file)
            img = cv2.imread(img_path)

            if img is None:
                logging.warning(f"Failed to load {img_path}")
                descriptors.append(np.zeros(self.feature_extractor.feature_dim, dtype=np.float32))
                continue

            self.images.append(img)
            desc = self.feature_extractor.extract(img)

            if desc is None or (isinstance(desc, np.ndarray) and len(desc) == 0):
                # No features detected, use zero vector
                descriptors.append(np.zeros(self.feature_extractor.feature_dim, dtype=np.float32))
            elif isinstance(desc, np.ndarray) and desc.ndim > 1:
                # Multiple descriptors (e.g., ORB/AKAZE), average them
                desc_avg = np.mean(desc, axis=0).astype(np.float32)

                # AKAZE descriptors can have variable length - pad or truncate to expected size
                if len(desc_avg) < self.feature_extractor.feature_dim:
                    # Pad with zeros
                    desc_avg = np.pad(desc_avg, (0, self.feature_extractor.feature_dim - len(desc_avg)),
                                     mode='constant', constant_values=0)
                elif len(desc_avg) > self.feature_extractor.feature_dim:
                    # Truncate to expected size
                    desc_avg = desc_avg[:self.feature_extractor.feature_dim]

                descriptors.append(desc_avg)
            else:
                # Single descriptor (e.g., DINOv2/CLIP)
                desc_single = desc.astype(np.float32)

                # Ensure consistent size
                if len(desc_single) < self.feature_extractor.feature_dim:
                    desc_single = np.pad(desc_single, (0, self.feature_extractor.feature_dim - len(desc_single)),
                                        mode='constant', constant_values=0)
                elif len(desc_single) > self.feature_extractor.feature_dim:
                    desc_single = desc_single[:self.feature_extractor.feature_dim]

                descriptors.append(desc_single)

        # Convert to numpy array - now all elements have same shape
        self.descriptors = np.vstack(descriptors).astype(np.float32)
        
        # Normalize
        norms = np.linalg.norm(self.descriptors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.descriptors = self.descriptors / norms
        
        # Build tree
        self.tree = BallTree(self.descriptors, leaf_size=40, metric='euclidean')
        logging.info(f"Index built with {len(self.descriptors)} descriptors")
    
    def query(self, img, k=3):
        """Query for similar images"""
        if img is None or self.tree is None:
            return np.array([], dtype=int), np.array([])

        desc = self.feature_extractor.extract(img)

        if desc is None or (isinstance(desc, np.ndarray) and len(desc) == 0):
            return np.array([], dtype=int), np.array([])

        # Average multiple descriptors if needed (ORB/AKAZE)
        if isinstance(desc, np.ndarray) and desc.ndim > 1:
            desc = np.mean(desc, axis=0).astype(np.float32)
        else:
            desc = desc.astype(np.float32)

        # Ensure consistent size with feature_dim (AKAZE can have variable length)
        if len(desc) < self.feature_extractor.feature_dim:
            desc = np.pad(desc, (0, self.feature_extractor.feature_dim - len(desc)),
                         mode='constant', constant_values=0)
        elif len(desc) > self.feature_extractor.feature_dim:
            desc = desc[:self.feature_extractor.feature_dim]

        # Normalize
        norm = np.linalg.norm(desc)
        if norm > 0:
            desc = desc / norm

        distances, indices = self.tree.query(desc.reshape(1, -1), k=k)
        return indices[0], distances[0]


# ==============================================================================
# AUTONOMOUS NAVIGATOR
# ==============================================================================

class AutonomousNavigatorPerceptrons(Player):
    """
    Full autonomous navigation using:
    - Modern feature extractors (ORB/AKAZE/DINOv2/CLIP)
    - Advanced image retrieval
    - Visual servoing for rotation correction
    - Intelligent pathfinding toward goal
    """
    
    def __init__(self, feature_type='dinov2'):  # Changed from 'orb' to 'akaze'
        # Setup before parent init (parent calls reset())
        self.feature_type = feature_type
        self.save_dir = "data/exploration/"
        
        # Initialize retrieval system
        self.retrieval_system = ImageRetrievalSystem(descriptor_type=feature_type)
        
        # State variables
        self.fpv = None
        self.goal_id = None
        self.current_id = None
        self.previous_id = None
        self.num_images = 0
        
        # Navigation state
        self.stuck_counter = 0
        self.position_history = deque(maxlen=30)
        self.action_history = deque(maxlen=10)
        self.forward_bias_counter = 0
        self.last_lookahead_id = None

        # Confidence tracking
        self.localization_confidence = 0.0

        # Goal rotation state (for finding front view at goal)
        self.matched_view_index = 0  # Which view matched (0=front, 1=left, 2=back, 3=right)
        self.at_goal_rotating = False
        self.rotation_count = 0

        # Stuck detection
        self.stuck_position_count = 0
        self.last_stuck_check_id = None
        self.last_distance_to_goal = None
        self.no_progress_count = 0
        self.stuck_recovery_mode = False
        self.stuck_recovery_steps = 0
        self.stuck_recovery_action_sequence = []

        # Initial orientation (scan at start)
        self.initial_scan_done = False
        self.initial_scan_count = 0

        # Visualization
        self.screen = None

        # Call parent init
        super().__init__()

        if not os.path.exists(self.save_dir):
            raise FileNotFoundError(f"Directory {self.save_dir} does not exist")

        logging.info(f"Initialized AutonomousNavigatorPerceptrons with {feature_type} features")

    def reset(self):
        """Reset navigation state"""
        self.fpv = None
        self.goal_id = None
        self.current_id = None
        self.screen = None
        pygame.init()
        self.previous_id = None
        self.stuck_counter = 0
        self.position_history.clear()
        self.action_history.clear()
        self.forward_bias_counter = 0
        self.last_lookahead_id = None
    
    def pre_navigation(self):
        """Build retrieval index before navigation"""
        super().pre_navigation()

        cache_file = f"retrieval_index_{self.feature_type}_autonomous.pkl"

        if os.path.exists(cache_file):
            logging.info(f"Loading cached descriptors...")
            with open(cache_file, 'rb') as f:
                self.retrieval_system.descriptors = pickle.load(f)

            # IMPORTANT: Must load images even when using cache
            # Images are needed for visual servoing and goal verification
            logging.info(f"Loading images for visual servoing...")
            self.retrieval_system.load_images_only(self.save_dir)
        else:
            logging.info(f"Building retrieval index with {self.feature_type}...")
            self.retrieval_system.build_index(self.save_dir)
            with open(cache_file, 'wb') as f:
                pickle.dump(self.retrieval_system.descriptors, f)

        # Rebuild tree in case it wasn't built from cache
        if self.retrieval_system.tree is None:
            from sklearn.neighbors import BallTree
            self.retrieval_system.tree = BallTree(
                self.retrieval_system.descriptors,
                leaf_size=40,
                metric='euclidean'
            )

        self.num_images = len(self.retrieval_system.descriptors)
        logging.info(f"Pre-navigation setup complete! Database has {self.num_images} images, {len(self.retrieval_system.images)} images loaded")
    
    def show_target_images(self, targets):
        """Display target images in a window"""
        if targets is None or len(targets) < 4:
            return

        # Create 2x2 grid of target images
        hor1 = cv2.hconcat(targets[:2])
        hor2 = cv2.hconcat(targets[2:])
        concat_img = cv2.vconcat([hor1, hor2])

        h, w = concat_img.shape[:2]
        color = (0, 255, 0)  # Green

        # Draw grid lines
        concat_img = cv2.line(concat_img, (int(w/2), 0), (int(w/2), h), color, 2)
        concat_img = cv2.line(concat_img, (0, int(h/2)), (w, int(h/2)), color, 2)

        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(concat_img, 'Front (PRIMARY)', (10, 25), font, 0.6, color, 2, cv2.LINE_AA)
        cv2.putText(concat_img, 'Left', (int(w/2) + 10, 25), font, 0.6, color, 2, cv2.LINE_AA)
        cv2.putText(concat_img, 'Back', (10, int(h/2) + 25), font, 0.6, color, 2, cv2.LINE_AA)
        cv2.putText(concat_img, 'Right', (int(w/2) + 10, int(h/2) + 25), font, 0.6, color, 2, cv2.LINE_AA)

        cv2.imshow('Target Goal Images', concat_img)
        cv2.waitKey(1)

    def show_calculated_goal(self, goal_id, matches=None, target_images=None):
        """
        Display side-by-side comparison of target images vs what they matched to.
        Shows if feature extraction/matching is working correctly.
        """
        if goal_id is None or goal_id >= len(self.retrieval_system.images):
            logging.warning(f"Cannot display goal: invalid ID {goal_id}")
            return

        # Create side-by-side comparison for each view
        if matches is not None and len(matches) > 0 and target_images is not None:
            comparison_rows = []

            for m in matches:
                view_idx = m['view']
                match_id = m['id']
                distance = m['distance']

                if view_idx < len(target_images) and match_id < len(self.retrieval_system.images):
                    # Get target image (what user provided)
                    target = target_images[view_idx].copy()

                    # Get matched image (what robot found in database)
                    matched = self.retrieval_system.images[match_id].copy()

                    # Ensure same size
                    h, w = target.shape[:2]
                    matched = cv2.resize(matched, (w, h))

                    # Add labels
                    view_names = ['Front (PRIMARY)', 'Left', 'Back', 'Right']
                    font = cv2.FONT_HERSHEY_SIMPLEX

                    # Label target (green)
                    cv2.rectangle(target, (0, 0), (w, 30), (0, 0, 0), -1)
                    cv2.putText(target, f'{view_names[view_idx]} TARGET', (5, 20),
                               font, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

                    # Label matched (yellow for good match, red for bad)
                    color = (0, 255, 255) if distance < 0.05 else (0, 0, 255)
                    cv2.rectangle(matched, (0, 0), (w, 30), (0, 0, 0), -1)
                    cv2.putText(matched, f'MATCHED: ID {match_id}', (5, 12),
                               font, 0.4, color, 1, cv2.LINE_AA)
                    cv2.putText(matched, f'dist={distance:.4f}', (5, 25),
                               font, 0.4, color, 1, cv2.LINE_AA)

                    # Add border to matched image (color indicates quality)
                    cv2.rectangle(matched, (0, 0), (w-1, h-1), color, 2)

                    # Create side-by-side for this view
                    comparison = cv2.hconcat([target, matched])

                    # Add separator line
                    cv2.line(comparison, (w, 0), (w, h), (255, 255, 255), 2)

                    comparison_rows.append(comparison)

            # Stack all comparisons vertically
            if len(comparison_rows) == 4:
                display = cv2.vconcat(comparison_rows)

                # Add overall title
                title_h = 40
                title_bar = np.zeros((title_h, display.shape[1], 3), dtype=np.uint8)
                cv2.putText(title_bar, 'LEFT: Your Target Images  |  RIGHT: What Robot Found in Database',
                           (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                display = cv2.vconcat([title_bar, display])

                # Add footer with calculated goal
                footer_h = 50
                footer = np.zeros((footer_h, display.shape[1], 3), dtype=np.uint8)
                cv2.putText(footer, f'CALCULATED GOAL: Image ID {goal_id}', (10, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(footer, 'Yellow border = good match (<0.05) | Red border = poor match (>0.05)',
                           (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                display = cv2.vconcat([display, footer])
            else:
                # Fallback to simple display
                goal_img = self.retrieval_system.images[goal_id]
                display = goal_img.copy() if goal_img is not None else np.zeros((100, 100, 3), dtype=np.uint8)
        else:
            goal_img = self.retrieval_system.images[goal_id]
            display = goal_img.copy() if goal_img is not None else np.zeros((100, 100, 3), dtype=np.uint8)

        cv2.imshow('Feature Matching Diagnostic', display)
        cv2.waitKey(1)

        logging.info(f"📸 Displaying feature matching diagnostic window")

    def find_goal_from_targets(self):
        """
        Find goal ID from target images using BEST MATCH strategy.
        Strategy: Use the single best matching view to navigate to the location,
        then rotate at the goal to find the front view orientation.
        """
        targets = self.get_target_images()
        if targets is None or len(targets) == 0:
            logging.error("No target images available")
            return None

        # Display target images
        self.show_target_images(targets)

        # Match all target views
        matches = []
        view_names = ['Front (PRIMARY)', 'Left', 'Back', 'Right']

        logging.info("🎯 Analyzing target views to find BEST MATCH...")
        for i, target in enumerate(targets):
            indices, distances = self.retrieval_system.query(target, k=1)
            if len(indices) > 0:
                match_id = indices[0]
                distance = distances[0]

                # Store match with its quality
                matches.append({
                    'view': i,
                    'view_name': view_names[i],
                    'id': match_id,
                    'distance': distance,
                    'confidence': np.exp(-distance * 10)  # Convert distance to confidence
                })

                logging.info(f"   View {i} ({view_names[i]}): ID {match_id}, dist={distance:.4f}, conf={matches[-1]['confidence']:.3f}")

        if len(matches) == 0:
            logging.error("❌ No matches found for any target view")
            return None

        # Strategy: Use the BEST match (lowest distance = highest confidence)
        best_match = min(matches, key=lambda m: m['distance'])
        goal_id = best_match['id']

        logging.info("=" * 70)
        logging.info(f"✅ BEST MATCH: View {best_match['view']} ({best_match['view_name']})")
        logging.info(f"   Location: Image ID {goal_id}")
        logging.info(f"   Distance: {best_match['distance']:.4f}")
        logging.info(f"   Confidence: {best_match['confidence']:.3f}")

        # Store which view matched for later rotation
        self.matched_view_index = best_match['view']

        if best_match['view'] == 0:
            logging.info("   ✅ Front view matched - robot will face correct direction at goal")
        else:
            logging.info(f"   ⚠️  {best_match['view_name']} view matched - robot will ROTATE to find front view at goal")
            # Calculate rotation needed: 0°(front), 90°(left), 180°(back), 270°(right)
            rotations_needed = best_match['view']
            logging.info(f"   🔄 Will rotate {rotations_needed} × 90° = {rotations_needed * 90}° counterclockwise at goal")

        logging.info("=" * 70)
        logging.info(f"🎯 FINAL GOAL: Image ID {goal_id}")

        # Display side-by-side comparison with diagnostic info
        self.show_calculated_goal(goal_id, matches, targets)

        return goal_id
    
    def localize(self, fpv, k=5):
        """
        Localize current position.
        Returns (image_id, confidence)
        """
        if fpv is None or self.retrieval_system.tree is None:
            return None, 0.0
        
        indices, distances = self.retrieval_system.query(fpv, k=k)
        
        if len(indices) == 0:
            return None, 0.0
        
        # Best match and confidence
        best_idx = indices[0]
        
        # Confidence based on distance (lower distance = higher confidence)
        confidence = np.exp(-distances[0])
        
        return best_idx, confidence
    
    def compute_visual_alignment(self, current_img, target_img):
        """
        Compute alignment between current and target image.
        Returns (alignment_score, turn_direction)
        """
        # Extract keypoints and descriptors
        orb = cv2.ORB_create(nfeatures=500)
        kp1, des1 = orb.detectAndCompute(current_img, None)
        kp2, des2 = orb.detectAndCompute(target_img, None)

        if des1 is None or des2 is None or len(des1) < 10 or len(des2) < 10:
            # No features detected - random turn to explore
            return 0.0, np.random.choice([-1, 1])

        # Match features
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)

        # Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

        if len(good_matches) < 8:
            # Very few matches - probably misaligned, turn to search
            return 0.0, np.random.choice([-1, 1])
        
        # Compute horizontal displacement
        x_displacements = []
        for match in good_matches:
            pt1 = kp1[match.queryIdx].pt
            pt2 = kp2[match.trainIdx].pt
            x_displacements.append(pt2[0] - pt1[0])
        
        avg_displacement = np.median(x_displacements)
        alignment_score = len(good_matches) / min(len(kp1), len(kp2))
        
        # Determine turn direction based on displacement
        if avg_displacement > 20:
            turn = 1  # Turn right
        elif avg_displacement < -20:
            turn = -1  # Turn left
        else:
            turn = 0  # Go forward
        
        return alignment_score, turn
    
    def is_making_progress(self):
        """Check if robot is making progress toward goal"""
        if len(self.position_history) < 15:
            return True
        
        recent = list(self.position_history)[-15:]
        unique_positions = len(set(recent))
        
        # Not making progress if visiting same positions too often
        return unique_positions > 4
    
    def find_path_to_goal(self, start_id, goal_id):
        """
        Find shortest path from start to goal using BFS.
        Returns list of waypoint IDs to follow.

        Assumes images form a topological graph where robot can move:
        - Sequentially (i, i±1, i±2...)
        - With small jumps for shortcuts
        """
        if start_id is None or goal_id is None or start_id == goal_id:
            return [goal_id] if goal_id is not None else []

        from collections import deque

        # Simple case: direct path (most common)
        if abs(goal_id - start_id) < 50:
            direction = 1 if goal_id > start_id else -1
            path = list(range(start_id, goal_id + direction, direction))
            return path

        # BFS for longer paths (handles loops/obstacles)
        queue = deque([(start_id, [start_id])])
        visited = {start_id}
        max_iterations = 500

        for _ in range(max_iterations):
            if not queue:
                break

            current, path = queue.popleft()

            # Reached goal?
            if abs(current - goal_id) <= 1:
                if goal_id not in path:
                    path.append(goal_id)
                return path

            # Generate neighbors
            neighbors = []

            # Sequential neighbors
            for step in [-1, 1]:
                neighbor = current + step
                if 0 <= neighbor < self.num_images and neighbor not in visited:
                    neighbors.append(neighbor)

            # Jump neighbors (shortcuts toward goal)
            direction = 1 if goal_id > current else -1
            for jump in [3, 5, 7]:
                neighbor = current + direction * jump
                if 0 <= neighbor < self.num_images and neighbor not in visited:
                    neighbors.append(neighbor)

            # Add to queue
            for neighbor in neighbors:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

        # Fallback: simple sequential
        logging.warning(f"BFS incomplete, using direct path")
        direction = 1 if goal_id > start_id else -1
        return list(range(start_id, goal_id + direction, direction))

    def get_next_lookahead_target(self, current_id, goal_id):
        """
        Get next waypoint from planned path.
        Computes path once, then follows waypoints.
        """
        if current_id is None or goal_id is None:
            return None

        # Compute path if needed
        if not hasattr(self, 'planned_path') or not self.planned_path:
            logging.info(f"🗺️  Planning path: {current_id} → {goal_id}...")
            self.planned_path = self.find_path_to_goal(current_id, goal_id)

            # Show path summary
            if len(self.planned_path) <= 15:
                logging.info(f"📍 Path ({len(self.planned_path)} steps): {self.planned_path}")
            else:
                logging.info(f"📍 Path ({len(self.planned_path)} steps): {self.planned_path[:5]} ... {self.planned_path[-5:]}")

        # Find current position in path
        try:
            current_idx = self.planned_path.index(current_id)
        except ValueError:
            # Off path - recompute
            logging.info(f"🔄 Off path, replanning from {current_id}...")
            self.planned_path = self.find_path_to_goal(current_id, goal_id)
            current_idx = 0

        # Adaptive lookahead
        remaining = len(self.planned_path) - current_idx - 1
        distance_to_goal = abs(goal_id - current_id)

        if distance_to_goal > 50:
            lookahead = min(7, remaining)
        elif distance_to_goal > 20:
            lookahead = min(5, remaining)
        else:
            lookahead = min(3, remaining)

        next_idx = min(current_idx + lookahead, len(self.planned_path) - 1)
        return self.planned_path[next_idx]
    
    def show_goal_verification(self, current_fpv, goal_img, current_id, goal_id):
        """Display side-by-side comparison for manual verification"""
        # Ensure images are the same size
        h1, w1 = current_fpv.shape[:2]
        h2, w2 = goal_img.shape[:2]

        if h1 != h2 or w1 != w2:
            goal_img = cv2.resize(goal_img, (w1, h1))

        # Create side-by-side comparison
        comparison = cv2.hconcat([current_fpv, goal_img])

        # Add labels and info
        font = cv2.FONT_HERSHEY_SIMPLEX
        color_green = (0, 255, 0)
        color_white = (255, 255, 255)

        # Labels
        cv2.putText(comparison, 'CURRENT VIEW', (10, 30), font, 0.7, color_green, 2, cv2.LINE_AA)
        cv2.putText(comparison, 'GOAL IMAGE', (w1 + 10, 30), font, 0.7, color_green, 2, cv2.LINE_AA)

        # IDs
        cv2.putText(comparison, f'ID: {current_id}', (10, h1 - 10), font, 0.6, color_white, 2, cv2.LINE_AA)
        cv2.putText(comparison, f'ID: {goal_id}', (w1 + 10, h1 - 10), font, 0.6, color_white, 2, cv2.LINE_AA)

        # Dividing line
        cv2.line(comparison, (w1, 0), (w1, h1), color_green, 3)

        # Big success message
        msg_y = int(h1 / 2)
        cv2.putText(comparison, 'GOAL REACHED!', (int(w1 * 0.6), msg_y),
                   font, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(comparison, 'Verify visually', (int(w1 * 0.65), msg_y + 40),
                   font, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(comparison, 'Press any key to continue', (int(w1 * 0.5), msg_y + 80),
                   font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('GOAL VERIFICATION - Compare Images', comparison)
        logging.info("=" * 70)
        logging.info("🎯 GOAL REACHED - MANUAL VERIFICATION REQUIRED")
        logging.info("=" * 70)
        logging.info(f"Current Position: {current_id}")
        logging.info(f"Goal Position:    {goal_id}")
        logging.info(f"Distance:         {abs(current_id - goal_id)} images")
        logging.info("=" * 70)
        logging.info("👀 Check the 'GOAL VERIFICATION' window")
        logging.info("   LEFT:  Your current view")
        logging.info("   RIGHT: The goal image from database")
        logging.info("=" * 70)
        logging.info("✅ If they match: Goal is correct!")
        logging.info("❌ If different: There may be a localization error")
        logging.info("=" * 70)
        logging.info("Press any key in the verification window to continue...")

        # Wait for user to verify
        cv2.waitKey(0)  # Wait indefinitely for key press
        cv2.destroyWindow('GOAL VERIFICATION - Compare Images')
        logging.info("✅ Verification complete, proceeding with check-in")

    def select_action(self, current_id, goal_id, fpv):
        """
        Select best action for navigation.
        Uses visual servoing and path planning.
        """
        # INITIAL SCAN: Determine which direction to face at start
        if not self.initial_scan_done:
            # Determine which direction goal is from start
            if current_id is not None and goal_id is not None:
                direction_to_goal = goal_id - current_id

                if abs(direction_to_goal) > 10:
                    # Goal is far - need to orient correctly
                    # Scan by rotating to find which direction has better match
                    if self.initial_scan_count < 4:
                        self.initial_scan_count += 1
                        logging.info(f"🔍 Initial scan {self.initial_scan_count}/4: Rotating to find best direction to goal...")
                        return Action.LEFT  # Rotate to scan
                    else:
                        self.initial_scan_done = True
                        logging.info("✅ Initial scan complete, beginning navigation")
                else:
                    # Goal is close, skip scan
                    self.initial_scan_done = True

        # STUCK RECOVERY: Execute recovery sequence if in recovery mode
        if self.stuck_recovery_mode:
            if self.stuck_recovery_steps < len(self.stuck_recovery_action_sequence):
                action = self.stuck_recovery_action_sequence[self.stuck_recovery_steps]
                self.stuck_recovery_steps += 1
                logging.info(f"   🔄 Recovery step {self.stuck_recovery_steps}/{len(self.stuck_recovery_action_sequence)}: {action.name}")
                return action
            else:
                # Recovery sequence complete
                logging.info(f"   ✅ Recovery sequence complete, resuming normal navigation")
                self.stuck_recovery_mode = False
                self.stuck_recovery_steps = 0
                self.stuck_recovery_action_sequence = []
                self.stuck_position_count = 0  # Reset stuck counter

        # STUCK DETECTION: Check if robot hasn't moved or isn't making progress
        current_distance = abs(goal_id - current_id) if goal_id and current_id else None

        # Check 1: Same position
        position_stuck = (current_id == self.last_stuck_check_id)

        # Check 2: No progress toward goal (distance not decreasing)
        progress_stuck = False
        if current_distance is not None and self.last_distance_to_goal is not None:
            # Robot is stuck if distance hasn't decreased in several steps
            if current_distance >= self.last_distance_to_goal:
                self.no_progress_count += 1
                if self.no_progress_count >= 8:  # No progress for 8 steps
                    progress_stuck = True
            else:
                # Making progress - reset counter
                self.no_progress_count = 0

        # Update tracking variables
        self.last_distance_to_goal = current_distance

        if position_stuck:
            self.stuck_position_count += 1
        else:
            self.stuck_position_count = 0
            self.last_stuck_check_id = current_id

        # Trigger recovery if stuck
        if self.stuck_position_count >= 5 or progress_stuck:
            # Stuck - initiate recovery sequence
            stuck_reason = "same position" if self.stuck_position_count >= 5 else "no progress toward goal"
            logging.warning(f"⚠️  STUCK DETECTED! ({stuck_reason})")
            if self.stuck_position_count >= 5:
                logging.warning(f"   Position {current_id} unchanged for {self.stuck_position_count} steps")
            if progress_stuck:
                logging.warning(f"   Distance to goal {current_distance} for {self.no_progress_count} steps")
            logging.warning(f"   🔄 Initiating escape sequence: Rotate + Forward × 3")

            # Create escape sequence
            self.stuck_recovery_action_sequence = [
                Action.BACKWARD,
                Action.BACKWARD,
                Action.BACKWARD,
                Action.LEFT,      # Turn 90° left
                Action.LEFT,      # Turn back toward goal
            ]

            self.stuck_recovery_mode = True
            self.stuck_recovery_steps = 0
            self.stuck_position_count = 0
            self.no_progress_count = 0

            # Start recovery sequence
            action = self.stuck_recovery_action_sequence[0]
            self.stuck_recovery_steps = 1
            logging.info(f"   🔄 Recovery step 1/{len(self.stuck_recovery_action_sequence)}: {action.name}")
            return action

        # Check if goal reached
        if abs(current_id - goal_id) <= 2:
            logging.info(f"🎯 GOAL LOCATION REACHED! Current: {current_id}, Goal: {goal_id}")

            # Check if we need to rotate to find front view
            if not hasattr(self, 'at_goal_rotating'):
                self.at_goal_rotating = True
                self.rotation_count = 0

            # Get target front view for comparison
            targets = self.get_target_images()
            front_view = targets[0] if targets and len(targets) > 0 else None

            # Check if current view matches front view
            if front_view is not None:
                indices, distances = self.retrieval_system.query(fpv, k=1)
                indices_front, distances_front = self.retrieval_system.query(front_view, k=1)

                current_match_dist = distances[0] if len(distances) > 0 else 1.0
                front_target_dist = distances_front[0] if len(distances_front) > 0 else 1.0

                # Compare current view to front view target
                # If we're facing the front view direction, check in
                if current_match_dist < 0.03:  # Very good match to database
                    # Check visual similarity to front view
                    orb = cv2.ORB_create(nfeatures=500)
                    kp1, des1 = orb.detectAndCompute(cv2.cvtColor(fpv, cv2.COLOR_BGR2GRAY), None)
                    kp2, des2 = orb.detectAndCompute(cv2.cvtColor(front_view, cv2.COLOR_BGR2GRAY), None)

                    if des1 is not None and des2 is not None:
                        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                        matches = bf.match(des1, des2)
                        matches = sorted(matches, key=lambda x: x.distance)

                        # If we have good matches with front view, we're facing the right direction
                        if len(matches) > 30 and np.mean([m.distance for m in matches[:30]]) < 50:
                            logging.info("   ✅ Facing FRONT VIEW - ready for check-in!")
                            self.at_goal_rotating = False

                            # Show verification window
                            if goal_id < len(self.retrieval_system.images):
                                goal_img = self.retrieval_system.images[goal_id]
                                self.show_goal_verification(fpv, goal_img, current_id, goal_id)

                            return Action.CHECKIN

            # Not facing front view yet - rotate to search
            if self.rotation_count < 12:  # Max 3 full rotations (4 turns × 3)
                self.rotation_count += 1
                logging.info(f"   🔄 Rotating LEFT to find front view (rotation {self.rotation_count}/12)...")
                return Action.LEFT
            else:
                # Tried rotating, give up and check in anyway
                logging.warning("   ⚠️  Could not find front view after rotating - checking in anyway")
                self.at_goal_rotating = False

                # Show verification window
                if goal_id < len(self.retrieval_system.images):
                    goal_img = self.retrieval_system.images[goal_id]
                    self.show_goal_verification(fpv, goal_img, current_id, goal_id)

                return Action.CHECKIN
        else:
            # Reset rotation state when not at goal
            self.at_goal_rotating = False
            self.rotation_count = 0

        # GRID-BASED CONTROLLER
        # In a maze, robot should move forward along corridors and rotate 90° at turns

        # Get current and next position in path
        if not hasattr(self, 'planned_path') or not self.planned_path:
            logging.info(f"🗺️  Planning path: {current_id} → {goal_id}...")
            self.planned_path = self.find_path_to_goal(current_id, goal_id)

        try:
            current_idx = self.planned_path.index(current_id)
        except ValueError:
            # Off path - replan
            logging.info(f"🔄 Off path, replanning from {current_id}...")
            self.planned_path = self.find_path_to_goal(current_id, goal_id)
            current_idx = 0

        # Determine next waypoint (adaptive lookahead)
        remaining = len(self.planned_path) - current_idx - 1
        distance_to_goal = abs(goal_id - current_id)

        if distance_to_goal > 30:
            lookahead = min(5, remaining)  # Look farther ahead
        elif distance_to_goal > 10:
            lookahead = min(3, remaining)
        else:
            lookahead = min(1, remaining)  # Look close when near goal

        next_idx = min(current_idx + lookahead, len(self.planned_path) - 1)
        next_target_id = self.planned_path[next_idx]

        # Get target image
        if next_target_id >= len(self.retrieval_system.images):
            logging.warning(f"⚠️  Invalid target ID {next_target_id}, moving forward")
            return Action.FORWARD

        target_img = self.retrieval_system.images[next_target_id]

        # Compute visual alignment with target
        alignment, turn_direction = self.compute_visual_alignment(fpv, target_img)

        # Log alignment details
        logging.info(f"📊 Next: {next_target_id} (lookahead={lookahead}), Alignment: {alignment:.3f}, Turn dir: {turn_direction}, Dist: {distance_to_goal}")

        # GRID-BASED CONTROLLER: Simpler decision logic for grid maze
        # Grid maze assumption: Always move forward along corridors, rotate 90° at intersections

        action = Action.IDLE

        # Alignment thresholds for grid navigation
        GOOD_ALIGNMENT = 0.20   # Well aligned with corridor
        OKAY_ALIGNMENT = 0.12   # Acceptable alignment
        FALLBACK_THRESHOLD = 0.05  # Below this, localization is unreliable

        # Get last action
        last_action = self.action_history[-1] if len(self.action_history) > 0 else Action.FORWARD

        # FALLBACK: If alignment is very low, localization is unreliable - just move forward
        if alignment < FALLBACK_THRESHOLD:
            action = Action.FORWARD
            logging.info(f"   ⚠️  FORWARD (localization unreliable, align={alignment:.3f})")
            return action

        # Simple decision tree for grid movement
        if alignment >= GOOD_ALIGNMENT:
            # Well aligned - move forward
            action = Action.FORWARD
            logging.info(f"   ⬆️  FORWARD (good alignment: {alignment:.3f})")

        elif alignment >= OKAY_ALIGNMENT:
            # Moderately aligned - prefer forward to maintain grid alignment
            action = Action.FORWARD
            logging.info(f"   ⬆️  FORWARD (okay alignment: {alignment:.3f})")

        elif abs(turn_direction) > 0:
            # Need to rotate - we're at an intersection or facing wrong direction
            # In a grid, we rotate 90° and then move forward
            if turn_direction > 0:
                action = Action.RIGHT
                logging.info(f"   ↪️  RIGHT (need to turn, align: {alignment:.3f})")
            else:
                action = Action.LEFT
                logging.info(f"   ↩️  LEFT (need to turn, align: {alignment:.3f})")

        else:
            # Low alignment but no clear turn signal
            # In a grid maze, we should try moving forward anyway
            # (might be at intersection or temporary occlusion)
            action = Action.FORWARD
            logging.info(f"   ⚠️  FORWARD (low align: {alignment:.3f}, trying forward)")

        return action
    
    def act(self):
        """Main action selection loop"""
        if self._state is None:
            return Action.IDLE
        
        phase = self._state[1]
        
        # Exploration phase: do nothing (data provided)
        if phase == Phase.EXPLORATION:
            return Action.IDLE
        
        # Navigation phase: autonomous control
        if phase == Phase.NAVIGATION:
            if self.fpv is None:
                return Action.IDLE
            
            # Set goal on first iteration
            if self.goal_id is None:
                self.goal_id = self.find_goal_from_targets()
                if self.goal_id is None:
                    logging.error("Failed to find goal")
                    return Action.IDLE
            
            # Localize current position
            current_id, confidence = self.localize(self.fpv)

            if current_id is None:
                logging.warning("Localization failed")
                return Action.FORWARD  # Fallback

            # Filter out impossible position jumps (localization errors)
            if self.current_id is not None:
                jump_distance = abs(current_id - self.current_id)
                if jump_distance > 50:  # Impossible to jump >50 images in 1 step
                    logging.warning(f"⚠️  Rejecting position jump: {self.current_id} → {current_id} (distance={jump_distance})")
                    logging.warning(f"   Keeping previous position: {self.current_id}")
                    current_id = self.current_id  # Keep last known good position

            self.previous_id = self.current_id
            self.current_id = current_id
            self.localization_confidence = confidence
            self.position_history.append(current_id)
            
            # Log progress on EVERY step for better visibility
            progress = abs(self.goal_id - current_id)
            step_num = len(self.position_history)

            # Determine action name
            action = self.select_action(current_id, self.goal_id, self.fpv)
            action_name = {
                Action.FORWARD: "⬆️  FORWARD",
                Action.LEFT: "⬅️  LEFT",
                Action.RIGHT: "➡️  RIGHT",
                Action.CHECKIN: "✅ CHECKIN",
                Action.IDLE: "⏸️  IDLE"
            }.get(action, str(action))

            # Log every step with detailed info
            logging.info(
                f"Step {step_num:3d} | Pos: {current_id:4d} → Goal: {self.goal_id:4d} | "
                f"Dist: {progress:3d} | Conf: {confidence:.3f} | Action: {action_name}"
            )

            self.action_history.append(action)
            
            return action
        
        return Action.IDLE
    
    def see(self, fpv):
        """Receive first-person view and display it"""
        if fpv is None or len(fpv.shape) < 3:
            return

        self.fpv = fpv.copy()

        # Initialize pygame screen if needed
        if self.screen is None:
            h, w, _ = fpv.shape
            self.screen = pygame.display.set_mode((w, h))

        def convert_opencv_img_to_pygame(opencv_image):
            """Convert OpenCV images for Pygame"""
            opencv_image = opencv_image[:, :, ::-1]  # BGR->RGB
            shape = opencv_image.shape[1::-1]  # (height,width,channels) -> (width, height)
            pygame_image = pygame.image.frombuffer(opencv_image.tobytes(), shape, 'RGB')
            return pygame_image

        # Display FPV with navigation info overlay
        display_img = fpv.copy()

        # Add info overlay
        if self.current_id is not None and self.goal_id is not None:
            font = cv2.FONT_HERSHEY_SIMPLEX
            color = (0, 255, 0)  # Green
            thickness = 2
            line_type = cv2.LINE_AA

            # Position info
            text1 = f"Pos: {self.current_id}"
            text2 = f"Goal: {self.goal_id}"
            text3 = f"Dist: {abs(self.goal_id - self.current_id)}"
            text4 = f"Conf: {self.localization_confidence:.2f}"

            cv2.putText(display_img, text1, (10, 20), font, 0.5, color, thickness, line_type)
            cv2.putText(display_img, text2, (10, 40), font, 0.5, color, thickness, line_type)
            cv2.putText(display_img, text3, (10, 60), font, 0.5, color, thickness, line_type)
            cv2.putText(display_img, text4, (10, 80), font, 0.5, color, thickness, line_type)

        # Update pygame display
        pygame.display.set_caption("Autonomous Navigator - First Person View")
        rgb = convert_opencv_img_to_pygame(display_img)
        self.screen.blit(rgb, (0, 0))
        pygame.display.update()

        # Handle pygame events to prevent window freezing
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()

if __name__ == "__main__":
    import vis_nav_game
    
    logging.info("Starting Autonomous Navigation with Perceptrons")
    logging.info("=" * 60)
    
    # Use ORB for speed (can change to 'akaze', 'dinov2', or 'clip' if available)
    player = AutonomousNavigatorPerceptrons(feature_type='dinov2')
    vis_nav_game.play(the_player=player)
