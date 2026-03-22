import tensorflow as tf
import keras
from keras import layers, Model, regularizers
from keras.applications import EfficientNetB0
from .mesonet4 import create_mesonet4
import os
import numpy as np

class HybridModel:
    def __init__(self):
        self.weights_dir = os.path.join(os.path.dirname(__file__), '..', 'weights')
        os.makedirs(self.weights_dir, exist_ok=True)
        
        print("Initializing models...")
        self.efficient_net_celeb_v1 = self._create_efficient_net('celeb_v1')
        self.efficient_net_celeb_v2 = self._create_efficient_net('celeb_v2')
        self.efficient_net_ffpp = self._create_efficient_net('ffpp')
        
        self.meso_net_celeb_v1 = create_mesonet4('celeb_v1')
        self.meso_net_celeb_v2 = create_mesonet4('celeb_v2')
        self.meso_net_ffpp = create_mesonet4('ffpp')
        
        self.fusion_model_celeb_v1 = self._create_fusion_model('celeb_v1')
        self.fusion_model_celeb_v2 = self._create_fusion_model('celeb_v2')
        self.fusion_model_ffpp = self._create_fusion_model('ffpp')
        
        self._load_weights()
        print("All models initialized and weights loaded")
        
    def _create_efficient_net(self, dataset_name):
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(256, 256, 3))
        
        for layer in base_model.layers[:-20]:
            layer.trainable = False
            
        x = base_model.output
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(1, activation='sigmoid', name=f'efficient_net_{dataset_name}_output')(x)
        
        model = Model(inputs=base_model.input, outputs=outputs, name=f'efficient_net_{dataset_name}')
        optimizer = keras.optimizers.Adam(learning_rate=0.0001)
        model.compile(optimizer=optimizer,
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        return model
        
    def _create_fusion_model(self, dataset_name):
        efficient_input = layers.Input(shape=(1,))
        meso_input = layers.Input(shape=(1,))
        
        attention = layers.Concatenate()([efficient_input, meso_input])
        attention = layers.Dense(64, activation='relu')(attention)
        attention = layers.Dense(2, activation='softmax')(attention)
        
        weighted_efficient = layers.Multiply()([efficient_input, attention[:, 0:1]])
        weighted_meso = layers.Multiply()([meso_input, attention[:, 1:2]])
        
        combined = layers.Add()([weighted_efficient, weighted_meso])
        
        model = Model(inputs=[efficient_input, meso_input], outputs=combined, name=f'fusion_{dataset_name}')
        optimizer = keras.optimizers.Adam(learning_rate=0.0001)
        model.compile(optimizer=optimizer,
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        return model
        
    def _load_weights(self):
        print("\nLoading pretrained weights...")
        
        for dataset in ['celeb_v1', 'celeb_v2', 'ffpp']:
            dataset_dir = os.path.join(self.weights_dir, dataset)
            
            efficient_path = os.path.join(dataset_dir, 'efficientnet.h5')
            if os.path.exists(efficient_path):
                print(f"Loading EfficientNet weights for {dataset}")
                getattr(self, f'efficient_net_{dataset}').load_weights(efficient_path)
            else:
                print(f"Warning: No EfficientNet weights found for {dataset}")
                
            meso_path = os.path.join(dataset_dir, 'mesonet.h5')
            if os.path.exists(meso_path):
                print(f"Loading MesoNet weights for {dataset}")
                getattr(self, f'meso_net_{dataset}').load_weights(meso_path)
            else:
                print(f"Warning: No MesoNet weights found for {dataset}")
                
            fusion_path = os.path.join(dataset_dir, 'fusion.h5')
            if os.path.exists(fusion_path):
                print(f"Loading fusion model weights for {dataset}")
                getattr(self, f'fusion_model_{dataset}').load_weights(fusion_path)
            else:
                print(f"Warning: No fusion model weights found for {dataset}")
        
    def predict(self, frame):
        try:
            predictions = []
            confidences = []
            
            for dataset in ['celeb_v1', 'celeb_v2', 'ffpp']:
                efficient_net = getattr(self, f'efficient_net_{dataset}')
                meso_net = getattr(self, f'meso_net_{dataset}')
                fusion_model = getattr(self, f'fusion_model_{dataset}')
                
                efficient_pred = efficient_net.predict(tf.expand_dims(frame, axis=0), verbose=0)
                meso_pred = meso_net.predict(tf.expand_dims(frame, axis=0), verbose=0)
                
                fusion_pred = fusion_model.predict(
                    [efficient_pred, meso_pred], verbose=0
                )
                
                confidence = abs(fusion_pred[0][0] - 0.5) * 2
                predictions.append(float(fusion_pred[0][0]))
                confidences.append(float(confidence))
            
            weighted_pred = np.average(predictions, weights=confidences)
            
            dataset_weights = [0.3, 0.3, 0.4]
            final_prediction = float(np.average(predictions, weights=dataset_weights))
            
            return final_prediction
            
        except Exception as e:
            print(f"Error in hybrid prediction: {e}")
            import traceback
            traceback.print_exc()
            return None 