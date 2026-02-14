import gradio as gr
from transformers import AutoImageProcessor, AutoModelForObjectDetection
import torch
import cv2
import numpy as np
import os
from PIL import Image, ImageDraw

# Load model and processor
model_name = "hilmantm/detr-traffic-accident-detection"
processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModelForObjectDetection.from_pretrained(model_name)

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

    # Post-process outputs
    # target_sizes needs to be tensor of shape (batch, 2)
    target_sizes = torch.tensor([image_pil.size[::-1]]).to(device)
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.5)[0]

    draw = ImageDraw.Draw(image_pil)
    
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        box = [round(i, 2) for i in box.tolist()]
        label_name = model.config.id2label[label.item()]
        
        # Draw box
        draw.rectangle(box, outline="red", width=3)
        draw.text((box[0], box[1]), f"{label_name}: {round(score.item(), 2)}", fill="red")
        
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
    # Adjust output FPS because we are skipping frames, OR duplicate frames to keep sync?
    # Usually easier to keep input FPS but write fewer frames (video will play fast)
    # OR write the same annotated frame multiple times.
    # Let's write the same frame multiple times to maintain temporal sync if we skip.
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    
    # Optimization: resizing
    # If video is 4K, resize to something smaller for display/inference speed if needed, 
    # but DETR processor converts it anyway. The PIL conversion of 4K is slow.
    # Let's keep resolution for now but skip frames.
    
    process_every_n = 3 # Process every 3rd frame
    last_annotated_frame = None
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Optimization: Frame Skipping
        if frame_count % process_every_n == 0:
            # Convert BGR (OpenCV) to RGB (PIL)
            # Resize for faster PIL processing? 
            # frame_small = cv2.resize(frame, (1280, 720)) if width > 1920 else frame
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            
            # Inference
            annotated_pil = process_frame(pil_image)
            
            # Convert back to BGR for OpenCV
            last_annotated_frame = cv2.cvtColor(np.array(annotated_pil), cv2.COLOR_RGB2BGR)
            
            out.write(last_annotated_frame)
        else:
            # Write the last processed frame to keep video playing smoothly at original FPS
            if last_annotated_frame is not None:
                out.write(last_annotated_frame)
            else:
                # If checking first few frames and skipped, write original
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
    title="Accident Detection Video Analysis (Optimized)",
    description="Upload a video to detect traffic accidents. Uses FP16 and frame skipping for speed.",
    examples=[]
)

# Launch the app
if __name__ == "__main__":
    # Check if there is a sample input to auto-run (dev convenience)
    input_video = "sample_input(acc).mp4" 
    if os.path.exists(input_video):
        print(f"Processing {input_video}...")
        output = process_video(input_video)
        if output:
            print(f"Processed video saved to {output}")
        else:
            print("Failed to process video.")
    else:
        print(f"Sample video '{input_video}' not found.")
    
    # iface.launch()