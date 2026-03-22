import os
import cv2
import numpy as np
from mtcnn import MTCNN
from tqdm import tqdm

class VideoFaceExtractor:
    def __init__(self, output_dir='extracted_faces'):
        print("Initializing MTCNN face detector...")
        self.detector = MTCNN()  # Use default parameters
        self.output_dir = output_dir
        self.face_size = (256, 256)
        self.margin = 0.3  # 30% margin around the face
        self.frame_interval = 3  # Process every 3rd frame
        self.min_face_detections = 1  # Minimum number of faces required
        
        print("MTCNN detector initialized successfully")
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")
            
    def _get_face_bbox(self, frame):
        """Detect face and return bounding box with margin"""
        try:
            # Check frame validity
            if frame is None or frame.size == 0:
                print("Invalid frame received")
                return None
                
            # Convert to RGB for MTCNN
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Try different frame sizes if face detection fails
            scales = [1.0, 0.5, 2.0]  # Try original size, half size, and double size
            for scale in scales:
                if scale != 1.0:
                    width = int(rgb_frame.shape[1] * scale)
                    height = int(rgb_frame.shape[0] * scale)
                    scaled_frame = cv2.resize(rgb_frame, (width, height))
                else:
                    scaled_frame = rgb_frame
                
                faces = self.detector.detect_faces(scaled_frame)
                if faces:
                    print(f"Face detected at scale {scale}")
                    face = max(faces, key=lambda x: x['box'][2] * x['box'][3])
                    x, y, w, h = face['box']
                    
                    # Rescale coordinates if frame was scaled
                    if scale != 1.0:
                        x = int(x / scale)
                        y = int(y / scale)
                        w = int(w / scale)
                        h = int(h / scale)
                    
                    # Add margin
                    margin_x = int(w * self.margin)
                    margin_y = int(h * self.margin)
                    
                    # Calculate new coordinates with margin
                    x1 = max(0, x - margin_x)
                    y1 = max(0, y - margin_y)
                    x2 = min(frame.shape[1], x + w + margin_x)
                    y2 = min(frame.shape[0], y + h + margin_y)
                    
                    return (x1, y1, x2, y2)
            
            print("No faces detected at any scale")
            return None
            
        except Exception as e:
            print(f"Error in face detection: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
        
    def _crop_and_resize_face(self, frame, bbox):
        """Crop face region and resize to standard size"""
        try:
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                print("Invalid bounding box dimensions")
                return None
                
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                print("Empty face region extracted")
                return None
                
            face = cv2.resize(face, self.face_size)
            return face
            
        except Exception as e:
            print(f"Error in face cropping: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
        
    def process_video(self, video_path):
        """Process video and extract faces"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
            
        # Get video information
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
            
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        duration = total_frames / fps
        
        print(f"\nProcessing video: {os.path.basename(video_path)}")
        print(f"Duration: {duration:.2f} seconds")
        print(f"Total frames: {total_frames}")
        print(f"FPS: {fps}")
        
        # Create subdirectory for this video
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        video_output_dir = os.path.join(self.output_dir, video_name)
        if not os.path.exists(video_output_dir):
            os.makedirs(video_output_dir)
            
        frame_count = 0
        saved_count = 0
        face_detection_count = 0
        consecutive_failures = 0
        max_consecutive_failures = 30  # Stop after 30 consecutive failures
        
        try:
            # Process video with progress bar
            with tqdm(total=total_frames, desc="Processing frames") as pbar:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                        
                    if frame_count % self.frame_interval == 0:
                        # Detect face
                        bbox = self._get_face_bbox(frame)
                        if bbox is not None:
                            face_detection_count += 1
                            consecutive_failures = 0  # Reset counter on successful detection
                            
                            # Crop and resize face
                            face = self._crop_and_resize_face(frame, bbox)
                            if face is not None:
                                # Save face image
                                output_path = os.path.join(video_output_dir, 
                                                         f"frame_{frame_count:06d}.jpg")
                                cv2.imwrite(output_path, face)
                                saved_count += 1
                                print(f"Saved face from frame {frame_count}")
                        else:
                            consecutive_failures += 1
                            if consecutive_failures >= max_consecutive_failures:
                                print("\nStopping early due to too many consecutive failures")
                                break
                            
                    frame_count += 1
                    pbar.update(1)
                    
        except Exception as e:
            print(f"Error during video processing: {str(e)}")
            import traceback
            traceback.print_exc()
            
        finally:
            cap.release()
            
        print(f"\nProcessed {frame_count} frames")
        print(f"Detected {face_detection_count} faces")
        print(f"Successfully saved {saved_count} face images")
        print(f"Saved to: {video_output_dir}")
        
        if face_detection_count < self.min_face_detections:
            raise ValueError(
                f"Not enough faces detected (found {face_detection_count}, "
                f"minimum {self.min_face_detections} required). "
                "Please ensure the video contains clear, well-lit faces looking towards the camera."
            )
            
        return video_output_dir

def main():
    # Example usage
    extractor = VideoFaceExtractor()
    
    # Process all video files in a directory
    video_dir = "videos"  # Directory containing video files
    if not os.path.exists(video_dir):
        os.makedirs(video_dir)
        print(f"Created directory: {video_dir}")
        print("Please place video files in this directory and run the script again.")
        return
        
    video_files = [f for f in os.listdir(video_dir) 
                  if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
                  
    if not video_files:
        print(f"No video files found in {video_dir}")
        return
        
    for video_file in video_files:
        try:
            video_path = os.path.join(video_dir, video_file)
            extractor.process_video(video_path)
        except Exception as e:
            print(f"Error processing {video_file}: {str(e)}")

if __name__ == "__main__":
    main()