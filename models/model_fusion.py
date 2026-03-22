import tensorflow as tf
import keras
from keras import layers, Model, regularizers
import numpy as np

class FusionModel:
    def __init__(self, mesonet4_model, eye_extractor):
        self.mesonet4 = mesonet4_model
        self.eye_extractor = eye_extractor
        self.fusion_model = self._create_fusion_model()
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
        self.fusion_model.compile(optimizer=optimizer,
                                loss='binary_crossentropy',
                                metrics=['accuracy'])
        
    def _create_fusion_model(self):
        mesonet_input = layers.Input(shape=(1,))
        eye_input = layers.Input(shape=(256,))
        mesonet_features = layers.Dense(128, activation='relu')(mesonet_input)
        mesonet_features = layers.BatchNormalization()(mesonet_features)
        mesonet_features = layers.Dropout(0.3)(mesonet_features)
        eye_features = layers.Dense(256, activation='relu')(eye_input)
        eye_features = layers.BatchNormalization()(eye_features)
        eye_features = layers.Dropout(0.3)(eye_features)
        attention_mesonet = layers.Dense(1, activation='sigmoid')(mesonet_features)
        attention_eye = layers.Dense(1, activation='sigmoid')(eye_features)
        weighted_mesonet = layers.Multiply()([mesonet_features, attention_mesonet])
        weighted_eye = layers.Multiply()([eye_features, attention_eye])
        x = layers.Concatenate()([weighted_mesonet, weighted_eye])
        x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        return Model(inputs=[mesonet_input, eye_input], outputs=outputs)
        
    def predict(self, frame):
        try:
            mesonet_pred = self.mesonet4.predict(np.expand_dims(frame, axis=0), verbose=0)
            eye_features = self.eye_extractor.extract_eye_features(frame)
            if eye_features is None:
                return mesonet_pred[0][0]
            fusion_pred = self.fusion_model.predict([mesonet_pred, eye_features], verbose=0)
            final_pred = 0.4 * mesonet_pred[0][0] + 0.6 * fusion_pred[0][0]
            return final_pred
        except Exception as e:
            print(f"Error in fusion prediction: {e}")
            return None
