import cv2
import os
import numpy as np
from mtcnn import MTCNN
import tensorflow as tf
import keras

face_detector = MTCNN()

input_dir_real = 'X:\DATASETS\FF++\real'
input_dir_fake = 'X:\DATASETS\FF++\fake'
output_dir_real = 'output/real'
output_dir_fake = 'output/fake'

os.makedirs(output_dir_real, exist_ok=True)
os.makedirs(output_dir_fake, exist_ok=True)

def process_video(video_path, output_dir, label):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % 10 == 0:
            faces = face_detector.detect_faces(frame)
            
            for i, face in enumerate(faces):
                x, y, w, h = face['box']
                face_crop = frame[y:y+h, x:x+w]
                cv2.imwrite(os.path.join(output_dir, f'{label}_{saved_count}.jpg'), face_crop)
                saved_count += 1
        
        frame_count += 1
    
    cap.release()
    
    print(f'Saved {saved_count} faces from {video_path} to {output_dir}.')

for root, dirs, files in os.walk(input_dir_real):
    for file in files:
        if file.endswith(('.mp4', '.avi', '.mov', '.mkv')):
            video_path = os.path.join(root, file)
            process_video(video_path, output_dir_real, 'real')

for root, dirs, files in os.walk(input_dir_fake):
    for file in files:
        if file.endswith(('.mp4', '.avi', '.mov', '.mkv')):
            video_path = os.path.join(root, file)
            process_video(video_path, output_dir_fake, 'fake')

def is_real(face):
    return True

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)
