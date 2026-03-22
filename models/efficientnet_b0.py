import tensorflow as tf
import keras
from keras.applications import EfficientNetB0
from keras import layers, Model, regularizers
import cv2
import numpy as np
from mtcnn import MTCNN

class EyeFeatureExtractor:
    def __init__(self, dataset_name):
        self.detector = MTCNN()
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        
        attention = layers.GlobalAveragePooling2D()(base_model.output)
        attention = layers.Dense(1024, activation='relu')(attention)
        attention = layers.Dense(base_model.output.shape[-1], activation='sigmoid')(attention)
        attention_output = layers.Multiply()([base_model.output, attention])
        
        x = layers.GlobalAveragePooling2D()(attention_output)
        x = layers.Dense(1024, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(128, activation='relu', name=f'eye_extractor_{dataset_name}_output')(x)
        
        self.model = Model(inputs=base_model.input, outputs=outputs, name=f'eye_extractor_{dataset_name}')
        
        optimizer = keras.optimizers.Adam(learning_rate=0.0001)
        self.model.compile(optimizer=optimizer,
                         loss='mse',
                         metrics=['accuracy'])
        
    def preprocess_eye(self, eye_img):
        if eye_img.size == 0:
            return None
        try:
            eye_img = cv2.resize(eye_img, (224, 224))
            eye_img = eye_img.astype(np.float32) / 255.0
            eye_img = (eye_img - np.mean(eye_img)) / np.std(eye_img)
            return eye_img
        except Exception as e:
            print(f"Error preprocessing eye image: {e}")
            return None
        
    def extract_eye_features(self, frame):
        try:
            faces = self.detector.detect_faces(frame)
            
            if not faces:
                return None
                
            face = faces[0]
            x, y, w, h = face['box']
            
            left_eye = face['keypoints']['left_eye']
            right_eye = face['keypoints']['right_eye']
            
            margin = 20
            left_eye_region = frame[
                max(0, left_eye[1] - margin):min(frame.shape[0], left_eye[1] + margin),
                max(0, left_eye[0] - margin):min(frame.shape[1], left_eye[0] + margin)
            ]
            right_eye_region = frame[
                max(0, right_eye[1] - margin):min(frame.shape[0], right_eye[1] + margin),
                max(0, right_eye[0] - margin):min(frame.shape[1], right_eye[0] + margin)
            ]
            
            left_eye = self.preprocess_eye(left_eye_region)
            right_eye = self.preprocess_eye(right_eye_region)
            
            if left_eye is None or right_eye is None:
                return None
            
            left_features = self.model.predict(np.expand_dims(left_eye, axis=0), verbose=0)
            right_features = self.model.predict(np.expand_dims(right_eye, axis=0), verbose=0)
            
            combined_features = np.concatenate([left_features * 0.6, right_features * 0.4], axis=1)
            return combined_features
            
        except Exception as e:
            print(f"Error in eye feature extraction: {e}")
            return None
