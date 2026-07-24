import os
import uuid
import json
import shutil
from flask import (Flask, render_template, request,
                   url_for, send_from_directory, jsonify,
                   Response, stream_with_context, redirect)
from werkzeug.utils import secure_filename
from processing.pipeline import process_hyperspectral_image, process_hyperspectral_stream

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER      = 'static/uploads'
RESULTS_FOLDER     = 'static/results'
ALLOWED_EXTENSIONS = {'mat', 'hdr', 'dat', 'png', 'jpg', 'jpeg', 'webp', 'bmp', 'npy', 'tif', 'tiff', 'h5', 'hdf5', 'he5'}

app.config['UPLOAD_FOLDER']      = UPLOAD_FOLDER
app.config['RESULTS_FOLDER']     = RESULTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024   # 500 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Existing routes — preserved unchanged
# ---------------------------------------------------------------------------

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/clear', methods=['POST'])
def clear_files():
    # Clear UPLOAD_FOLDER
    for filename in os.listdir(app.config['UPLOAD_FOLDER']):
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            pass

    # Clear RESULTS_FOLDER
    for filename in os.listdir(app.config['RESULTS_FOLDER']):
        file_path = os.path.join(app.config['RESULTS_FOLDER'], filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            pass

    return jsonify({'success': True, 'message': 'All files cleared successfully'})


@app.route('/upload', methods=['POST'])
def upload_file():
    dataset_type = request.form.get('dataset_type', 'custom')
    algorithm    = request.form.get('algorithm', 'rx')
    try:
        threshold = float(request.form.get('threshold', 99.2))
    except ValueError:
        threshold = 99.2

    job_id = f"{dataset_type}_{uuid.uuid4().hex[:8]}"

    if dataset_type != 'custom':
        try:
            results = process_hyperspectral_image(
                filepath=None, results_dir=app.config['RESULTS_FOLDER'],
                job_id=job_id, dataset_type=dataset_type,
                algorithm=algorithm, threshold_pct=threshold,
            )
            return jsonify({'success': True, 'job_id': job_id, 'results': results})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        try:
            results = process_hyperspectral_image(
                filepath=filepath, results_dir=app.config['RESULTS_FOLDER'],
                job_id=job_id, dataset_type=dataset_type,
                algorithm=algorithm, threshold_pct=threshold,
            )
            return jsonify({'success': True, 'job_id': job_id, 'results': results})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/results/<job_id>')
def results(job_id):
    json_path = os.path.join(app.config['RESULTS_FOLDER'], f'{job_id}_results.json')
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
    else:
        data = {
            'stats': {
                'targets_detected': 0,
                'normal_pixels':    '100.00%',
                'anomaly_pixels':   '0.00%',
                'processing_time':  '0.000 seconds',
                'accuracy':         '100.0%',
            },
            'description': 'No report metadata found for this job ID.',
        }
    return render_template('results.html', job_id=job_id, data=data)


@app.route('/download/<path:filename>')
def download_file(filename):
    return send_from_directory(app.config['RESULTS_FOLDER'], filename, as_attachment=True)


# ---------------------------------------------------------------------------
# NEW — Real-time streaming routes
# ---------------------------------------------------------------------------

@app.route('/upload-stream', methods=['POST'])
def upload_stream():
    """
    Step 1 of the streaming flow.
    Accept dataset params + optional file, save the file immediately,
    write a small JSON meta file, then return job_id so the browser can
    open the SSE connection before heavy processing starts.
    """
    dataset_type = request.form.get('dataset_type', 'custom')
    algorithm    = request.form.get('algorithm', 'rx')
    try:
        threshold = float(request.form.get('threshold', 99.2))
    except ValueError:
        threshold = 99.2

    job_id   = f"{dataset_type}_{uuid.uuid4().hex[:8]}"
    filepath = None

    if dataset_type == 'custom':
        if 'file' not in request.files or request.files['file'].filename == '':
            return jsonify({'error': 'No file selected for custom upload'}), 400
        file = request.files['file']
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

    meta = {
        'filepath':     filepath,
        'dataset_type': dataset_type,
        'algorithm':    algorithm,
        'threshold':    threshold,
    }
    meta_path = os.path.join(app.config['RESULTS_FOLDER'], f'{job_id}_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f)

    return jsonify({'success': True, 'job_id': job_id})


@app.route('/stream/<job_id>')
def stream(job_id):
    """
    Step 2 of the streaming flow — Server-Sent Events endpoint.
    Reads the job meta, runs process_hyperspectral_stream(), and
    flushes each yielded stage dict as a properly-formatted SSE frame.
    """
    meta_path = os.path.join(app.config['RESULTS_FOLDER'], f'{job_id}_meta.json')
    if not os.path.exists(meta_path):
        return jsonify({'error': 'Job not found'}), 404

    with open(meta_path) as f:
        meta = json.load(f)

    results_dir  = app.config['RESULTS_FOLDER']
    filepath     = meta['filepath']
    dataset_type = meta['dataset_type']
    algorithm    = meta['algorithm']
    threshold    = float(meta['threshold'])

    def generate():
        try:
            for event in process_hyperspectral_stream(
                filepath=filepath,
                results_dir=results_dir,
                job_id=job_id,
                dataset_type=dataset_type,
                algorithm=algorithm,
                threshold_pct=threshold,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            import traceback
            err = json.dumps({
                'stage':    'error',
                'progress': 0,
                'message':  str(exc),
                'trace':    traceback.format_exc()[-800:],
            })
            yield f"data: {err}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control':    'no-cache',
            'X-Accel-Buffering': 'no',
        },
    )


@app.route('/live/<job_id>')
def live(job_id):
    """Renders the live real-time streaming results dashboard."""
    return render_template('live.html', job_id=job_id)


if __name__ == '__main__':
    # threaded=True is required so SSE response doesn't block other requests
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
