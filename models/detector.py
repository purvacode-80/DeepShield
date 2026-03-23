import torch
from transformers import pipeline
import cv2
import numpy as np
from PIL import Image

def load_model(model_path=None, device='cpu'):
    """
    Instantiates the Hugging Face pipeline for Deepfake classification.
    """
    # Hugging Face pipeline uses device=0 for CUDA, device=-1 for CPU
    device_id = 0 if getattr(device, 'type', 'cpu') == 'cuda' else -1
    
    print("Loading pre-trained AI Image Detection model from Hugging Face...")
    # Using an XceptionNet-based Deepfake Detector
    pipe = pipeline("image-classification", model="prithivMLmods/deepfake-detector-model-v1", device=device_id)
    return pipe

def extract_face(image: Image.Image, device='cpu'):
    """
    Detects and crops the largest face from a PIL Image using MTCNN (facenet-pytorch).
    Returns the cropped face as a PIL Image, or the original image if no face is found.
    """
    try:
        from facenet_pytorch import MTCNN
        # Initialize MTCNN for face detection
        mtcnn = MTCNN(keep_all=False, device=device)
        
        # Detect face boxes
        boxes, _ = mtcnn.detect(image)
        
        if boxes is None or len(boxes) == 0 or boxes[0] is None:
            return image
            
        # Get the first face box (MTCNN usually sorts by probability)
        box = boxes[0]
        x1, y1, x2, y2 = box
        
        # Add padding to include some background/context around the face
        w = x2 - x1
        h = y2 - y1
        padding_x = int(w * 0.2)
        padding_y = int(h * 0.2)
        
        start_x = max(0, x1 - padding_x)
        start_y = max(0, y1 - padding_y)
        end_x = min(image.width, x2 + padding_x)
        end_y = min(image.height, y2 + padding_y)
        
        # Crop the face
        cropped_face = image.crop((start_x, start_y, end_x, end_y))
        
        # Failsafe: if the crop failed and returned None somehow, return original
        if cropped_face is None:
            return image
            
        return cropped_face
    except Exception as e:
        print(f"Face extraction failed: {e}")
        return image

def get_grad_cam(pipe, image_pil: Image.Image, device='cpu'):
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        
        target_layers = []
        reshape_transform = None
        
        # Determine the target layer dynamically based on architecture
        if hasattr(pipe.model, 'vit'): # ViT architecture
            target_layers = [pipe.model.vit.encoder.layer[-1].layernorm_before]
            def reshape_transform(tensor, height=14, width=14):
                result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
                result = result.transpose(2, 3).transpose(1, 2)
                return result
        elif hasattr(pipe.model, 'vision_model'): # SigLIP architecture
            # SigLIP doesn't use CLS token usually, embeddings are different, so CAM is trickier.
            # We'll just safely fallback and return None rather than crashing.
            return None
        else:
            return None
            
        inputs = pipe.image_processor(images=image_pil, return_tensors="pt")
        device_str = 'cuda:0' if getattr(device, 'type', 'cpu') == 'cuda' else 'cpu'
        input_tensor = inputs["pixel_values"].to(device_str)
        
        cam = GradCAM(model=pipe.model, target_layers=target_layers, reshape_transform=reshape_transform)
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
        
        # Overlay heatmap on original image
        img_np = np.array(image_pil).astype(np.float32) / 255.0
        grayscale_cam_resized = cv2.resize(grayscale_cam, (img_np.shape[1], img_np.shape[0]))
        
        visualization = show_cam_on_image(img_np, grayscale_cam_resized, use_rgb=True)
        return Image.fromarray(visualization)
    except Exception as e:
        print(f"Grad-CAM generation failed: {e}")
        return None

def predict(pipe, image: Image.Image, device='cpu'):
    """
    Runs inference on a single image using the HF pipeline.
    Returns:
    - is_fake (bool): True if classified as Fake
    - confidence (float): Probability of the predicted class
    - processed_img (Image.Image): The final image used for prediction
    - heatmap_img (Image.Image): The Grad-CAM overlay image
    """
    # Ensure image is in RGB format (removes alpha channel if PNG, etc)
    if image.mode != 'RGB':
        image = image.convert('RGB')
        
    # Crop the face for more accurate deepfake detection on humans
    # If no face is found (like in non-human AI videos), it gracefully falls back to the full frame
    analyzed_img = extract_face(image, device)
        
    # Run pipeline inference
    results = pipe(analyzed_img)
    
    # Generate Heatmap
    heatmap_img = get_grad_cam(pipe, analyzed_img, device)
    if heatmap_img is None:
        heatmap_img = analyzed_img # fallback if CAM fails for this architecture
    
    # Results is typically a list of dicts, sorted by score descending:
    # [{'label': 'Fake', 'score': 0.99}, {'label': 'Real', 'score': 0.01}]
    top_result = results[0]
    label = top_result['label'].upper()
    confidence = top_result['score']
    
    # User discovered the HF model's internal labels are inverted:
    # It outputs "REAL" for AI-generated images and "FAKE" for authentic images.
    # Invert the mapping to fix the UI logic:
    is_fake = 'REAL' in label
    
    return is_fake, confidence, analyzed_img, heatmap_img

def predict_video(pipe, video_path: str, device='cpu', num_frames=5):
    """
    Samples frames from a video, runs inference on each, and aggregates the results.
    Returns:
    - is_fake (bool): Overall prediction for the video
    - avg_confidence (float): Average confidence score
    - frames_analyzed (list): List of dicts containing individual frame results
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception(f"Failed to open video file {video_path}")
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 100 # Fallback 
        
    # Calculate intervals to sample exactly `num_frames`
    step = max(1, total_frames // num_frames)
    
    frame_results = []
    fake_votes = 0
    total_confidence = 0.0
    
    for i in range(num_frames):
        frame_idx = min(i * step, total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = cap.read()
        
        if success:
            # Convert BGR (OpenCV) to RGB (PIL)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # Predict on this single frame
            is_fake, confidence, processed_face, heatmap = predict(pipe, pil_image, device)
            
            if is_fake:
                fake_votes += 1
                
            total_confidence += confidence
            
            frame_results.append({
                'frame_idx': frame_idx,
                'is_fake': is_fake,
                'confidence': confidence,
                'face_img': processed_face,
                'heatmap': heatmap
            })
            
    cap.release()
    
    if len(frame_results) == 0:
        raise Exception("Could not extract any valid frames from the video.")
        
    # Aggregate results: if at least 40% of frames are fake, classify video as fake
    overall_fake = (fake_votes / len(frame_results)) >= 0.4
    avg_confidence = total_confidence / len(frame_results)
    
    return overall_fake, avg_confidence, frame_results
