"""
Vigilo Web Server
Flask backend that wraps the integrated detection pipeline.
"""

import os
import uuid
import threading
import time
import json
from flask import Flask, request, jsonify, send_file, render_template, Response

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB max upload

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
OUTPUT_FOLDER = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Global state for jobs and models
jobs = {}  # job_id -> {status, progress, total, output_file, error}
models = None
models_lock = threading.Lock()


def get_models():
    """Lazy-load models once on first request."""
    global models
    if models is None:
        with models_lock:
            if models is None:
                from integrated_detection import setup_models
                models = setup_models()
    return models


def run_detection(job_id, video_path):
    """Run detection in a background thread."""
    from integrated_detection import process_video

    output_filename = f"{job_id}.mp4"
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)

    def progress_cb(current, total):
        jobs[job_id]['progress'] = current
        jobs[job_id]['total'] = total

    try:
        jobs[job_id] = {
            'status': 'loading_models',
            'progress': 0,
            'total': 0,
            'output_file': None,
            'error': None,
        }

        mdls = get_models()

        jobs[job_id]['status'] = 'processing'
        process_video(video_path, mdls, output_path=output_path, progress_callback=progress_cb)

        jobs[job_id]['status'] = 'done'
        jobs[job_id]['output_file'] = output_filename

    except Exception as e:
        jobs[job_id]['status'] = 'error'
        jobs[job_id]['error'] = str(e)
    finally:
        # Clean up uploaded video
        if os.path.exists(video_path):
            try:
                os.remove(video_path)
            except Exception:
                pass


# ── Routes ──────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    allowed_ext = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_ext:
        return jsonify({'error': f'Unsupported file type: {ext}'}), 400

    job_id = str(uuid.uuid4())[:8]
    save_path = os.path.join(UPLOAD_FOLDER, f"{job_id}{ext}")
    file.save(save_path)

    # Start background processing
    thread = threading.Thread(target=run_detection, args=(job_id, save_path), daemon=True)
    thread.start()

    return jsonify({'job_id': job_id}), 202


@app.route('/status/<job_id>')
def status(job_id):
    """Server-Sent Events stream for job progress."""
    def generate():
        while True:
            job = jobs.get(job_id)
            if job is None:
                data = json.dumps({'status': 'not_found'})
                yield f"data: {data}\n\n"
                break

            data = json.dumps({
                'status': job['status'],
                'progress': job['progress'],
                'total': job['total'],
                'error': job['error'],
                'output_file': job['output_file'],
            })
            yield f"data: {data}\n\n"

            if job['status'] in ('done', 'error'):
                break

            time.sleep(1)

    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@app.route('/download/<filename>')
def download(filename):
    filepath = os.path.join(OUTPUT_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    return send_file(filepath, as_attachment=True, download_name='vigilo_output.mp4')


if __name__ == '__main__':
    print("\n[Vigilo] Web Server starting...")
    print("   Open http://localhost:5000 in your browser\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
