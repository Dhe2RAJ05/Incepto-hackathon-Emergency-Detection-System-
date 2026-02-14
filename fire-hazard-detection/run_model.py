import gradio as gr
from ultralytics import YOLO
# from huggingface_hub import hf_hub_download # Not needed for local file
import torch
import cv2
import numpy as np
import os
from PIL import Image

# Check for CUDA
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load the custom trained model
# Adjust path if necessary based on where your training output went
model_path = r"runs\detect\train\weights\best.pt"

if not os.path.exists(model_path):
    print(f"Error: Model file '{model_path}' not found. Please check the training output directory.")
    # Fallback to yolov8s.pt if custom model not found?
    # model_path = "yolov8s.pt"
else:
    print(f"Loading custom trained model from {model_path}...")

model = YOLO(model_path)
model.to(device)

def process_video(video_path):
    """Processes a video file, annotating frames with detection results."""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video info: {width}x{height} @ {fps}fps, {total_frames} frames")
    
    # Define the codec and create VideoWriter
    output_path = "output_processed.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # YOLO inference with specified thresholds
        # Lowering confidence to catch more frames as per user feedback
        results = model.predict(frame, conf=0.10, iou=0.45, verbose=False)
        
        # Plot results on the frame
        # plot() returns a BGR numpy array
        annotated_frame = results[0].plot()
        
        out.write(annotated_frame)
        
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processed {frame_count}/{total_frames} frames...", end='\r')
            
    print(f"\nFinished processing {frame_count} frames.")
    cap.release()
    out.release()
    return output_path

# Create Gradio interface
iface = gr.Interface(
    fn=process_video,
    inputs=gr.Video(label="Upload Video"),
    outputs=gr.Video(label="Processed Video"),
    title="Fire Detection Video Analysis (Custom YOLOv8)",
    description="Upload a video to detect fire using your custom trained YOLOv8 model.",
    examples=[]
)

# Launch the app
if __name__ == "__main__":
    # Process the sample video directly
    input_video = "sample_input.mp4"
    if input_video and os.path.exists(input_video):
        print(f"Processing {input_video}...")
        output = process_video(input_video)
        if output:
            print(f"Processed video saved to {output}")
        else:
            print("Failed to process video.")
    else:
        print(f"Sample video {input_video} not found or not set.")
    
    # iface.launch()