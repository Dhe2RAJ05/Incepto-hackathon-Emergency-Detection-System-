import cv2
import argparse
import os
from model import Model
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def process_video(video_path, output_path="output_video.mp4"):
    print(f"Initializing model...")
    model = Model()
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file {video_path}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")

    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    process_every_n = 2 # Process every 2nd frame to speed up
    last_label = "Unknown"
    last_conf = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % process_every_n == 0:
            # Predict
            # Model expects RGB numpy array
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            prediction = model.predict(image=rgb_frame)
            last_label = prediction['label']
            last_conf = prediction['confidence']
        
        # Annotate frame
        # Red for violence, Green for others
        color = (0, 255, 0) # Green in BGR
        if "violence" in last_label.lower() or "fight" in last_label.lower():
            color = (0, 0, 255) # Red in BGR
            
        text = f"{last_label} ({last_conf:.2f})"
        cv2.putText(frame, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

        out.write(frame)
        
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processed {frame_count}/{total_frames} frames", end='\r')

    cap.release()
    out.release()
    print(f"\nVideo processing complete. Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=r"data\office_fight.mp4", help="Path to input video")
    args = parser.parse_args()
    
    if os.path.exists(args.video):
        process_video(args.video)
    else:
        print(f"Video not found: {args.video}")
