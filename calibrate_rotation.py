"""
Rotation Calibration Script for vis_nav_game

Measures how many frames = 90° rotation by completing 5 full 360° rotations
and averaging the results.
"""

from vis_nav_game import Player, Action, Phase
import cv2
import numpy as np
from collections import deque


class RotationCalibrator(Player):
    
    def __init__(self):
        self.fpv = None
        
        # Calibration state
        self.calibration_active = False
        self.reference_image = None
        self.frame_index = 0  # Frames since current rotation started
        
        # Perceptual hash similarity tracking
        self.similarity_history = deque(maxlen=500)
        self.similarity_buffer = deque(maxlen=500)
        
        # Peak detection (gradient-based)
        self.above_threshold = False
        self.peak_similarity = 0.0
        self.peak_frame = 0
        self.prev_similarity = 0.0
        
        # Parameters
        self.min_frames_before_check = 50
        self.similarity_threshold = 0.80
        self.target_rotations = 5
        
        # Results - list of 90° frame estimates
        self.estimates = []
        
        # Visualization
        self.viz_height = 600
        self.viz_width = 900
        self.graph_height = 200
        
        super(RotationCalibrator, self).__init__()
    
    def reset(self):
        self.fpv = None
        self.calibration_active = False
        self.reference_image = None
        self.frame_index = 0
        self.similarity_history.clear()
        self.similarity_buffer.clear()
        self.above_threshold = False
        self.peak_similarity = 0.0
        self.peak_frame = 0
        self.prev_similarity = 0.0
        self.estimates = []
    
    def compute_phash(self, img, hash_size=16):
        """Compute perceptual hash using DCT."""
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (hash_size * 4, hash_size * 4), interpolation=cv2.INTER_AREA)
        dct = cv2.dct(np.float32(resized))
        dct_low = dct[:hash_size, :hash_size]
        med = np.median(dct_low)
        return (dct_low > med).flatten()
    
    def compute_dhash(self, img, hash_size=16):
        """Compute difference hash."""
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
        diff = resized[:, 1:] > resized[:, :-1]
        return diff.flatten()
    
    def hamming_distance(self, hash1, hash2):
        if hash1 is None or hash2 is None:
            return 1.0
        return np.sum(hash1 != hash2) / len(hash1)
    
    def compute_similarity(self, img1, img2):
        """Compute similarity using perceptual hashes."""
        if img1 is None or img2 is None:
            return 0.0
        
        phash1, phash2 = self.compute_phash(img1), self.compute_phash(img2)
        dhash1, dhash2 = self.compute_dhash(img1), self.compute_dhash(img2)
        
        phash_sim = 1.0 - self.hamming_distance(phash1, phash2)
        dhash_sim = 1.0 - self.hamming_distance(dhash1, dhash2)
        
        return 0.6 * phash_sim + 0.4 * dhash_sim
    
    def create_visualization(self):
        """Create visualization window."""
        viz = np.zeros((self.viz_height, self.viz_width, 3), dtype=np.uint8)
        viz.fill(30)
        
        img_width, img_height, margin = 320, 240, 20
        
        # Current FPV
        if self.fpv is not None:
            fpv_resized = cv2.resize(self.fpv, (img_width, img_height))
            viz[margin:margin+img_height, margin:margin+img_width] = fpv_resized
            cv2.putText(viz, "Current View", (margin, margin - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Reference image
        ref_x = margin + img_width + margin
        if self.reference_image is not None:
            ref_resized = cv2.resize(self.reference_image, (img_width, img_height))
            viz[margin:margin+img_height, ref_x:ref_x+img_width] = ref_resized
            cv2.putText(viz, "Reference", (ref_x, margin - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        text_y = margin + img_height + 40
        
        # Status
        if not self.calibration_active:
            status = "WAITING - Press SPACE to start"
            color = (100, 100, 100)
        elif len(self.estimates) >= self.target_rotations:
            status = "COMPLETE"
            color = (0, 255, 0)
        else:
            status = f"ROTATING - Rotation {len(self.estimates) + 1}/{self.target_rotations}"
            color = (0, 165, 255)
        
        cv2.putText(viz, status, (margin, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Frame index for current rotation
        cv2.putText(viz, f"Frame: {self.frame_index}", (margin + 500, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Current similarity
        if len(self.similarity_history) > 0:
            current_sim = self.similarity_history[-1]
            sim_color = (0, 255, 0) if current_sim > self.similarity_threshold else (255, 255, 255)
            cv2.putText(viz, f"Similarity: {current_sim:.3f}", (margin, text_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, sim_color, 1)
        
        # Peak detection status
        if self.above_threshold:
            cv2.putText(viz, f"ABOVE THRESH - Peak: {self.peak_similarity:.3f} @ {self.peak_frame}", 
                       (margin + 250, text_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # === ESTIMATES LIST ===
        box_x, box_y = margin + 700, margin
        box_h = 50 + self.target_rotations * 25 + 40
        cv2.rectangle(viz, (box_x - 10, box_y), (box_x + 180, box_y + box_h), (50, 50, 50), -1)
        cv2.rectangle(viz, (box_x - 10, box_y), (box_x + 180, box_y + box_h), (0, 200, 255), 2)
        
        cv2.putText(viz, "90deg Estimates:", (box_x, box_y + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Show all 5 slots
        for i in range(self.target_rotations):
            if i < len(self.estimates):
                text = f"{i+1}. {self.estimates[i]:.1f} frames"
                color = (0, 255, 255)
            else:
                text = f"{i+1}. ---"
                color = (100, 100, 100)
            cv2.putText(viz, text, (box_x, box_y + 45 + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Average
        if len(self.estimates) > 0:
            avg = sum(self.estimates) / len(self.estimates)
            avg_y = box_y + 45 + self.target_rotations * 25 + 15
            cv2.putText(viz, f"AVG: {avg:.1f}", (box_x, avg_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Similarity graph
        graph_y = self.viz_height - self.graph_height - margin
        graph_width = self.viz_width - 2 * margin
        
        cv2.rectangle(viz, (margin, graph_y), (margin + graph_width, graph_y + self.graph_height),
                     (50, 50, 50), -1)
        cv2.rectangle(viz, (margin, graph_y), (margin + graph_width, graph_y + self.graph_height),
                     (100, 100, 100), 1)
        cv2.putText(viz, "Similarity Over Time", (margin, graph_y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Threshold line
        threshold_y = int(graph_y + self.graph_height * (1 - self.similarity_threshold))
        cv2.line(viz, (margin, threshold_y), (margin + graph_width, threshold_y), (0, 100, 255), 1)
        
        # Plot similarity
        if len(self.similarity_history) > 1:
            history_list = list(self.similarity_history)
            for i in range(1, len(history_list)):
                x1 = margin + int((i-1) * graph_width / len(history_list))
                x2 = margin + int(i * graph_width / len(history_list))
                y1 = int(graph_y + self.graph_height * (1 - history_list[i-1]))
                y2 = int(graph_y + self.graph_height * (1 - history_list[i]))
                color = (0, 255, 0) if history_list[i] > self.similarity_threshold else (255, 165, 0)
                cv2.line(viz, (x1, y1), (x2, y2), color, 2)
        
        # Final results banner
        if len(self.estimates) >= self.target_rotations:
            avg = sum(self.estimates) / len(self.estimates)
            result_y = text_y + 60
            cv2.rectangle(viz, (margin, result_y), (margin + 550, result_y + 60), (0, 100, 0), -1)
            cv2.putText(viz, f"CALIBRATION COMPLETE!", (margin + 10, result_y + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(viz, f"90 degrees = {avg:.1f} frames (avg of {self.target_rotations} rotations)", 
                       (margin + 10, result_y + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Instructions
        cv2.putText(viz, "SPACE: Start | Q: Quit", (margin, self.viz_height - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        
        return viz
    
    def see(self, fpv):
        if fpv is None or len(fpv.shape) < 3:
            return
        
        self.fpv = fpv.copy()
        
        # Only process if calibration is active and not complete
        if self.calibration_active and len(self.estimates) < self.target_rotations:
            similarity = self.compute_similarity(self.fpv, self.reference_image)
            self.similarity_history.append(similarity)
            self.similarity_buffer.append(similarity)
            
            # Print frame info periodically
            if self.frame_index % 50 == 0:
                print(f"Frame {self.frame_index}: similarity={similarity:.3f}")
            
            # Peak detection logic (gradient-based)
            if self.frame_index > self.min_frames_before_check:
                
                if similarity > self.similarity_threshold:
                    # We're above threshold
                    if not self.above_threshold:
                        # Just crossed threshold - start tracking
                        self.above_threshold = True
                        self.peak_similarity = similarity
                        self.peak_frame = self.frame_index
                        print(f"  -> Crossed threshold at frame {self.frame_index}, sim={similarity:.3f}")
                    else:
                        # Still above threshold - check if similarity is increasing or decreasing
                        if similarity > self.peak_similarity:
                            # Still increasing - update peak
                            self.peak_similarity = similarity
                            self.peak_frame = self.frame_index
                        elif similarity < self.prev_similarity:
                            # Similarity is DECREASING while above threshold = we passed the peak!
                            # Use the peak_frame (frame before decrease started)
                            frames_360 = self.peak_frame
                            estimate_90 = frames_360 / 4.0
                            self.estimates.append(estimate_90)
                            
                            print(f"\n>>> ROTATION {len(self.estimates)} COMPLETE <<<")
                            print(f"    Peak detected at frame: {frames_360}")
                            print(f"    360° = {frames_360} frames")
                            print(f"    90° = {frames_360} / 4 = {estimate_90:.1f} frames")
                            print(f"    Estimates: {[f'{e:.1f}' for e in self.estimates]}")
                            if len(self.estimates) > 0:
                                avg = sum(self.estimates) / len(self.estimates)
                                print(f"    Average: {avg:.1f} frames")
                            
                            # Reset for next rotation
                            self.frame_index = 0
                            self.above_threshold = False
                            self.peak_similarity = 0.0
                            self.peak_frame = 0
                            
                            # Check if done
                            if len(self.estimates) >= self.target_rotations:
                                avg = sum(self.estimates) / len(self.estimates)
                                print(f"\n{'='*50}")
                                print(f"CALIBRATION COMPLETE!")
                                print(f"Estimates: {[f'{e:.1f}' for e in self.estimates]}")
                                print(f"Average 90° = {avg:.1f} frames")
                                print(f"{'='*50}\n")
                
                else:
                    # Below threshold
                    if self.above_threshold and self.peak_frame > 0:
                        # We were above threshold and had a peak - ROTATION COMPLETE!
                        frames_360 = self.peak_frame
                        estimate_90 = frames_360 / 4.0
                        self.estimates.append(estimate_90)
                        
                        print(f"\n>>> ROTATION {len(self.estimates)} COMPLETE <<<")
                        print(f"    Peak detected at frame: {frames_360}")
                        print(f"    360° = {frames_360} frames")
                        print(f"    90° = {frames_360} / 4 = {estimate_90:.1f} frames")
                        print(f"    Estimates: {[f'{e:.1f}' for e in self.estimates]}")
                        if len(self.estimates) > 0:
                            avg = sum(self.estimates) / len(self.estimates)
                            print(f"    Average: {avg:.1f} frames")
                        
                        # Reset for next rotation
                        self.frame_index = 0
                        
                        # Check if done
                        if len(self.estimates) >= self.target_rotations:
                            avg = sum(self.estimates) / len(self.estimates)
                            print(f"\n{'='*50}")
                            print(f"CALIBRATION COMPLETE!")
                            print(f"Estimates: {[f'{e:.1f}' for e in self.estimates]}")
                            print(f"Average 90° = {avg:.1f} frames")
                            print(f"{'='*50}\n")
                    
                    # Reset state
                    self.above_threshold = False
                    self.peak_similarity = 0.0
                    self.peak_frame = 0
            
            # Store for next iteration
            self.prev_similarity = similarity
        
        # Update visualization
        viz = self.create_visualization()
        cv2.imshow("Rotation Calibration", viz)
        cv2.waitKey(1)
    
    def act(self):
        # Increment frame index if calibrating
        if self.calibration_active and len(self.estimates) < self.target_rotations:
            self.frame_index += 1
        
        # Handle keyboard
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == 27:
            return Action.QUIT
        
        if key == ord(' '):
            if not self.calibration_active:
                # Start calibration
                self.reference_image = self.fpv.copy() if self.fpv is not None else None
                self.calibration_active = True
                self.frame_index = 0
                self.estimates = []
                self.similarity_history.clear()
                print("Calibration started! Rotating LEFT...")
        
        # Action: rotate left if calibrating, otherwise idle
        if self.calibration_active and len(self.estimates) < self.target_rotations:
            return Action.LEFT
        else:
            return Action.IDLE
    
    def pre_exploration(self):
        pass
    
    def pre_navigation(self):
        print("\n" + "="*50)
        print("ROTATION CALIBRATION")
        print("="*50)
        print(f"Will complete {self.target_rotations} rotations to calibrate.")
        print("Press SPACE to start, Q to quit.")
        print("="*50 + "\n")


if __name__ == "__main__":
    import vis_nav_game
    print("Starting Rotation Calibration...")
    calibrator = RotationCalibrator()
    vis_nav_game.play(the_player=calibrator)
