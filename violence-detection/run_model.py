import gradio as gr
from transformers import AutoImageProcessor, AutoModelForImageClassification
import torch
import cv2
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont

# Load model and processor
model_name = "jaranohaal/vit-base-violence-detection"
processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModelForImageClassification.from_pretrained(model_name)

# Check for CUDA and use half precision if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
if device == "cuda":
    model.half() # Use FP16 for speed on GPU
print(f"Using device: {device}")

def process_frame(image_pil):
    """Processes a single frame and returns annotated image (PIL)."""
    inputs = processor(images=image_pil, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Convert inputs to half precision if model is on CUDA
    if device == "cuda":
        inputs["pixel_values"] = inputs["pixel_values"].half()
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze()
        
    # Get top prediction
    score, label_idx = torch.max(probs, dim=0)
    label = model.config.id2label[label_idx.item()]
    score = score.item()

    # Draw label on image
    draw = ImageDraw.Draw(image_pil)
    
    # Text properties
    text = f"{label}: {score:.2f}"
    
    # Color based on label (assuming specific labels, likely 'Violence' vs 'Normal' or similar)
    # Adjust coloring logic based on actual model labels. 
    # Usually: 'violence', 'non-violence' or similar.
    color = "green"
    if "violence" in label.lower() or "fighting" in label.lower():
        color = "red"
        
    # Draw text with simple background for visibility
    # Use default font
    draw.text((10, 10), text, fill=color)
        
    return image_pil

def process_video(video_path):
    """Processes a video file frame by frame."""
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
    process_every_n = 3 # Frame skipping for speed
    last_annotated_frame = None
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % process_every_n == 0:
            # Convert BGR (OpenCV) to RGB (PIL)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            
            # Inference
            annotated_pil = process_frame(pil_image)
            
            # Convert back to BGR for OpenCV
            last_annotated_frame = cv2.cvtColor(np.array(annotated_pil), cv2.COLOR_RGB2BGR)
            
            out.write(last_annotated_frame)
        else:
            if last_annotated_frame is not None:
                out.write(last_annotated_frame)
            else:
                out.write(frame)
        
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
    title="Violence Detection Video Analysis",
    description="Upload a video to detect violence.",
    examples=[]
)

# Launch the app
if __name__ == "__main__":
    # Check if there is a sample input to auto-run (dev convenience)
    # Using absolute path to the video in violence-detection-main/data
    input_video = r"d:\Vigilo\violence-detection-main\data\office_fight.mp4" 
    if os.path.exists(input_video):
        print(f"Processing {input_video}...")
        output = process_video(input_video)
        if output:
            print(f"Processed video saved to {output}")
        else:
            print("Failed to process video.")
    else:
        print(f"Video '{input_video}' not found.")
    
    # iface.launch()