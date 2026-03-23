import traceback
import torch
from PIL import Image
import numpy as np
from models.detector import load_model, predict

def main():
    try:
        # Create a dummy image
        img_np = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        dummy_img = Image.fromarray(img_np)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print("Loading model...")
        model = load_model(device=device)
        print(f"Model loaded: {type(model)}")
        
        print("Running prediction...")
        is_fake, confidence, processed_face, heatmap_img = predict(model, dummy_img, device)
        print("Prediction successful!")
        print(f"Result: is_fake={is_fake}, confidence={confidence}")
        
    except Exception as e:
        with open("error_trace.txt", "w") as f:
            f.write(f"ERROR: {e}\n")
            traceback.print_exc(file=f)
        print(f"Error saved to error_trace.txt")

if __name__ == '__main__':
    main()
