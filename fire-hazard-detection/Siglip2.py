import gradio as gr
from transformers import AutoImageProcessor
from transformers import SiglipForImageClassification
from PIL import Image, ImageDraw, ImageFont
import torch
import cv2
import numpy as np

# Check for CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load model and processor
model_name = "prithivMLmods/Fire-Detection-Siglip2"
model = SiglipForImageClassification.from_pretrained(model_name).to(device)
processor = AutoImageProcessor.from_pretrained(model_name)

def classify_frame(image_pil):
    """Classifies a PIL image frame."""
    inputs = processor(images=image_pil, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()
    
    labels = model.config.id2label
    # Get the label with the highest probability
    max_prob_idx = probs.index(max(probs))
    label = labels[max_prob_idx]
    score = probs[max_prob_idx]
    return label, score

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
            
        # Convert BGR (OpenCV) to RGB (PIL)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        
        # Classify frame
        label, score = classify_frame(pil_image)
        
        # Annotate frame
        # Draw on the CV2 frame
        color = (0, 255, 0) # Green for normal
        if label.lower() == "fire":
            color = (0, 0, 255) # Red for fire
        elif label.lower() == "smoke":
            color = (0, 165, 255) # Orange for smoke
            
        text = f"{label}: {score:.2f}"
        cv2.putText(frame, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
        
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
    title="Fire Detection Video Analysis",
    description="Upload a video to detect fire and smoke.",
    examples=[]
)

# Launch the app
if __name__ == "__main__":
    # Process the sample video directly
    input_video = "sample_input.mp4"
    if input_video:
        print(f"Processing {input_video}...")
        output = process_video(input_video)
        if output:
            print(f"Processed video saved to {output}")
        else:
            print("Failed to process video.")
    
    # iface.launch()