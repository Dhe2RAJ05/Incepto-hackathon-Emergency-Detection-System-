import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import argparse
import time

# Import specific model libraries
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from violence_wrapper import ViolenceModel

def setup_models():
    print("Loading models...")
    models = {}
    
    # 1. Fire Detection (YOLOv8)
    fire_weights = r"d:\Vigilo\fire-hazard-detection\runs\detect\train\weights\best.pt"
    if os.path.exists(fire_weights):
        print("Loading Fire Detection Model...")
        models['fire'] = YOLO(fire_weights)
    else:
        print(f"Warning: Fire model weights not found at {fire_weights}. Skipping fire detection.")
        models['fire'] = None
        
    # 2. Accident Detection (DETR)
    print("Loading Accident Detection Model...")
    try:
        acc_model_name = "hilmantm/detr-traffic-accident-detection"
        models['accident_processor'] = AutoImageProcessor.from_pretrained(acc_model_name)
        models['accident_model'] = AutoModelForObjectDetection.from_pretrained(acc_model_name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        models['accident_model'].to(device)
        print(f"Accident model loaded on {device}")
    except Exception as e:
        print(f"Error loading accident model: {e}")
        models['accident_model'] = None

    # 3. Violence Detection (CLIP)
    print("Loading Violence Detection Model...")
    violence_settings = r"d:\Vigilo\violence-detection-main\settings.yaml"
    if os.path.exists(violence_settings):
        try:
            models['violence'] = ViolenceModel(violence_settings)
            print("Violence model loaded.")
        except Exception as e:
            print(f"Error loading violence model: {e}")
            models['violence'] = None
    else:
        print(f"Warning: Violence settings not found at {violence_settings}. Skipping violence detection.")
        models['violence'] = None
        
    return models

def process_video(video_path, models, output_path=None, progress_callback=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Processing video: {width}x{height} @ {fps}fps, {total_frames} frames")

    out_path = output_path if output_path else "integrated_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    frame_count = 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Processing frequency to optimize speed
    # Fire: Every frame (or every 2-3) - YOLO is fast
    # Accident: Every 3 frames - DETR is slower
    # Violence: Every 5 frames - CLIP is heavy
    
    last_violence_res = {"label": "Unknown", "confidence": 0.0}
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert for different models
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        
        # --- Fire Detection ---
        if models.get('fire'):
            # YOLO expects BGR numpy or PIL
            results = models['fire'].predict(frame, conf=0.15, verbose=False)
            # Plot returns BGR numpy array with boxes drawn
            # We want to overlay boxes on our existing frame, or just take the plot
            # But we have multiple models drawing. Better to draw manually or composite.
            # For simplicity, let's look at detections and draw using cv2
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    label = models['fire'].names[cls]
                    
                    # Draw Fire Box (Orange/Red)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 3)
                    cv2.putText(frame, f"FIRE: {conf:.2f}", (int(x1), int(y1)-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

        # --- Accident Detection ---
        if models.get('accident_model') and frame_count % 3 == 0:
            inputs = models['accident_processor'](images=pil_image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = models['accident_model'](**inputs)
            
            target_sizes = torch.tensor([pil_image.size[::-1]]).to(device)
            acc_results = models['accident_processor'].post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.5)[0]
            
            # Store detections to draw on next frames too? For now, just draw on this frame
            # Real-time smoothing omitted for brevity
            for score, label, box in zip(acc_results["scores"], acc_results["labels"], acc_results["boxes"]):
                 box = [int(i) for i in box.tolist()]
                 label_name = models['accident_model'].config.id2label[label.item()]
                 
                 # Draw Accident Box (Yellow)
                 cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 255), 3)
                 cv2.putText(frame, f"{label_name}: {score:.2f}", (box[0], box[1]-10),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        # --- Violence Detection ---
        if models.get('violence') and frame_count % 5 == 0:
            # CLIP
            last_violence_res = models['violence'].predict(rgb_frame)
        
        # Draw Violence Status (Overlay Text)
        v_label = last_violence_res['label']
        v_conf = last_violence_res['confidence']
        v_color = (0, 255, 0) # Green
        if "violence" in v_label.lower() or "fight" in v_label.lower():
            v_color = (0, 0, 255) # Red
            
        cv2.putText(frame, f"State: {v_label} ({v_conf:.2f})", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, v_color, 2)

        out.write(frame)
        frame_count += 1
        if progress_callback:
            progress_callback(frame_count, total_frames)
        if frame_count % 10 == 0:
            print(f"Processed {frame_count}/{total_frames} frames", end='\r')

    cap.release()
    out.release()
    print(f"\nCompleted. Output saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="sample_input.mp4", help="Input video path")
    args = parser.parse_args()
    
    if os.path.exists(args.video):
        models = setup_models()
        process_video(args.video, models)
    else:
        print(f"Video {args.video} not found.")
