import os
import gdown
import shutil
from pathlib import Path
import requests
from tqdm import tqdm

FF_DATASET_PATH = r'X:\DATASETS\FF++'
WEIGHTS_DIR = os.path.join('weights')

os.makedirs(WEIGHTS_DIR, exist_ok=True)

WEIGHTS_URLS = {
    'ffpp': {
        'mesonet': 'https://drive.google.com/uc?id=1HqR8Wg3vN9n6k3bR3oK9LqZ3kY1n8bY5',
        'efficientnet': 'https://storage.googleapis.com/keras-applications/efficientnetb0_notop.h5',
        'fusion': None
    },
    'celeb_v1': {
        'mesonet': 'https://drive.google.com/uc?id=1HqR8Wg3vN9n6k3bR3oK9LqZ3kY1n8bY5',
        'efficientnet': 'https://storage.googleapis.com/keras-applications/efficientnetb0_notop.h5',
        'fusion': None
    },
    'celeb_v2': {
        'mesonet': 'https://drive.google.com/uc?id=1HqR8Wg3vN9n6k3bR3oK9LqZ3kY1n8bY5',
        'efficientnet': 'https://storage.googleapis.com/keras-applications/efficientnetb0_notop.h5',
        'fusion': None
    }
}

def download_file(url, output_path):
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(output_path, 'wb') as file, tqdm(
        desc=os.path.basename(output_path),
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            pbar.update(size)

def download_weights():
    print("\nDownloading pretrained weights...")
    
    for dataset, models in WEIGHTS_URLS.items():
        print(f"\nProcessing {dataset} weights:")
        dataset_dir = os.path.join(WEIGHTS_DIR, dataset)
        os.makedirs(dataset_dir, exist_ok=True)
        
        for model_name, url in models.items():
            weight_path = os.path.join(dataset_dir, f"{model_name}.h5")
            
            if url is None:
                print(f"  • {model_name}: No public weights available")
                continue
                
            if os.path.exists(weight_path):
                print(f"  • {model_name}: Already downloaded")
                continue
                
            print(f"  • Downloading {model_name} weights...")
            try:
                if 'drive.google.com' in url:
                    gdown.download(url, weight_path, quiet=False)
                else:
                    download_file(url, weight_path)
                print(f"    ✓ Successfully downloaded to {weight_path}")
            except Exception as e:
                print(f"    ✗ Error downloading {dataset} {model_name} weights: {str(e)}")

def organize_ffpp_dataset():
    print("\nOrganizing FaceForensics++ dataset...")
    
    if not os.path.exists(FF_DATASET_PATH):
        print(f"Warning: FF++ dataset path not found: {FF_DATASET_PATH}")
        return
        
    real_dir = os.path.join(FF_DATASET_PATH, 'real')
    fake_dir = os.path.join(FF_DATASET_PATH, 'fake')
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)
    
    total_files = 0
    moved_files = 0
    errors = 0
    
    for root, dirs, files in os.walk(FF_DATASET_PATH):
        for file in files:
            if file.endswith(('.mp4', '.avi', '.mov', '.mkv')):
                total_files += 1
                src_path = os.path.join(root, file)
                
                if any(d in root for d in [real_dir, fake_dir]):
                    continue
                
                is_fake = any(keyword in root.lower() 
                            for keyword in ['deepfakes', 'face2face', 'faceswap', 'neural_textures'])
                
                prefix = 'fake' if is_fake else 'real'
                new_filename = f"{prefix}_{file}"
                
                dst_dir = fake_dir if is_fake else real_dir
                dst_path = os.path.join(dst_dir, new_filename)
                
                try:
                    shutil.move(src_path, dst_path)
                    print(f"Moved {file} to {dst_path}")
                    moved_files += 1
                except Exception as e:
                    print(f"Error moving {file}: {str(e)}")
                    errors += 1
    
    print(f"\nDataset organization complete:")
    print(f"  • Total files found: {total_files}")
    print(f"  • Files moved: {moved_files}")
    print(f"  • Errors: {errors}")

def main():
    print("Starting dataset and weights setup...")
    
    download_weights()
    
    organize_ffpp_dataset()
    
    print("\nSetup complete!")

if __name__ == "__main__":
    main()
