from flask import Flask, render_template_string, Response, request, jsonify
import cv2
import numpy as np
import time
import threading
import os
from werkzeug.utils import secure_filename


app = Flask(__name__)


UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024



metrics = {
    'fps': 0,
    'accuracy': 0,
    'confidence': 0
}
metrics_lock = threading.Lock()
current_video_path = None
video_lock = threading.Lock()


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def detect_lanes(frame):
    height, width = frame.shape[:2]
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    roi_vertices = np.array([[
        (int(0.05 * width), height),
        (int(0.4 * width), int(0.58 * height)),
        (int(0.6 * width), int(0.58 * height)),
        (int(0.95 * width), height)
    ]], dtype=np.int32)
    
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, roi_vertices, 255)
    masked_edges = cv2.bitwise_and(edges, mask)
    
    lines = cv2.HoughLinesP(
        masked_edges,
        rho=1,
        theta=np.pi/180,
        threshold=40,
        minLineLength=30,
        maxLineGap=150
    )
    
    left_lines = []
    right_lines = []
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            if x2 == x1:
                continue
                
            slope = (y2 - y1) / (x2 - x1)
            
            if abs(slope) < 0.4:
                continue
            
            if slope < 0 and x1 < width * 0.5 and x2 < width * 0.5:
                left_lines.append(line[0])
            elif slope > 0 and x1 > width * 0.5 and x2 > width * 0.5:
                right_lines.append(line[0])
    
    line_img = np.zeros_like(frame)
    lanes_detected = 0
    
    if len(left_lines) > 0:
        left_lane = average_lines(left_lines, height)
        if left_lane is not None:
            x1, y1, x2, y2 = left_lane
            cv2.line(line_img, (x1, y1), (x2, y2), (0, 255, 0), 10)
            lanes_detected += 1
    
    if len(right_lines) > 0:
        right_lane = average_lines(right_lines, height)
        if right_lane is not None:
            x1, y1, x2, y2 = right_lane
            cv2.line(line_img, (x1, y1), (x2, y2), (0, 255, 0), 10)
            lanes_detected += 1
    
    if len(left_lines) > 0 and len(right_lines) > 0:
        left_lane = average_lines(left_lines, height)
        right_lane = average_lines(right_lines, height)
        
        if left_lane is not None and right_lane is not None:
            lane_poly = np.array([[
                (left_lane[0], left_lane[1]),
                (left_lane[2], left_lane[3]),
                (right_lane[2], right_lane[3]),
                (right_lane[0], right_lane[1])
            ]], dtype=np.int32)
            
            overlay = line_img.copy()
            cv2.fillPoly(overlay, lane_poly, (0, 255, 255))
            cv2.addWeighted(overlay, 0.3, line_img, 0.7, 0, line_img)
    
    total_lines = len(left_lines) + len(right_lines)
    confidence = min(100, (lanes_detected * 40) + (total_lines * 2))
    
    result = cv2.addWeighted(frame, 0.85, line_img, 1, 0)
    
    return result, confidence, lanes_detected, total_lines


def average_lines(lines, height):
    if len(lines) == 0:
        return None
    
    x_coords = []
    y_coords = []
    
    for x1, y1, x2, y2 in lines:
        x_coords.extend([x1, x2])
        y_coords.extend([y1, y2])
    
    if len(x_coords) < 2:
        return None
    
    try:
        poly = np.polyfit(y_coords, x_coords, 1)
        
        y1 = height
        y2 = int(height * 0.6)
        
        x1 = int(poly[0] * y1 + poly[1])
        x2 = int(poly[0] * y2 + poly[1])
        
        return (x1, y1, x2, y2)
    except:
        return None


camera = None
camera_active = False


def init_camera(video_path=None):
    global camera, current_video_path
    
    if camera is not None:
        camera.release()
    
    if video_path:
        camera = cv2.VideoCapture(video_path)
        if camera.isOpened():
            current_video_path = video_path
            return True
    
    camera = cv2.VideoCapture(0)
    if camera.isOpened():
        return True
    
    return False


def generate_frames():
    global metrics, camera_active, camera, current_video_path
    prev_time = time.time()
    
    frame_count = 0
    accuracy_sum = 0
    camera_active = True

    while camera_active:
        with video_lock:
            if camera is None or not camera.isOpened():
                if current_video_path:
                    init_camera(current_video_path)
                else:
                    init_camera()
            
            success, frame = camera.read()
            
        if not success:
            with video_lock:
                if camera and camera.isOpened():
                    camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame = cv2.resize(frame, (1280, 720))
        
        processed, confidence, lanes_detected, total_lines = detect_lanes(frame)

        curr_time = time.time()
        fps_calc = 1 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time
        
        frame_accuracy = confidence if lanes_detected > 0 else 0
        frame_count += 1
        accuracy_sum += frame_accuracy
        running_accuracy = accuracy_sum / frame_count

        with metrics_lock:
            metrics['fps'] = round(fps_calc, 1)
            metrics['confidence'] = round(confidence, 1)
            metrics['accuracy'] = round(running_accuracy, 1)

        cv2.putText(processed, f"Confidence: {confidence:.1f}%", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(processed, f"Accuracy: {running_accuracy:.1f}%", (30, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(processed, f"FPS: {fps_calc:.1f}", (30, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(processed, f"Lanes: {lanes_detected}/2", (30, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(processed, f"Lines: {total_lines}", (30, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', processed, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/metrics')
def get_metrics():
    with metrics_lock:
        return jsonify(metrics)


@app.route('/upload', methods=['POST'])
def upload_video():
    global current_video_path, camera
    
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        with video_lock:
            current_video_path = filepath
            if camera is not None:
                camera.release()
            init_camera(filepath)
        
        return jsonify({
            'success': True, 
            'message': f'Video uploaded successfully: {filename}',
            'filepath': filepath
        }), 200
    else:
        return jsonify({'error': 'Invalid file type. Allowed: mp4, avi, mov, mkv, webm'}), 400


@app.route('/', methods=['GET', 'POST'])
def index():
    return render_template_string("""
<!DOCTYPE html>
<html>
<head>
    <title>SAE-3 Semiautonomous Lane Detection</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            background: linear-gradient(135deg, #d9f0e6, #b7d5c4);
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            color: #00303F;
            display: flex;
            flex-direction: column;
            height: 100vh;
            padding: 20px;
        }
        h1 {
            text-align: center;
            font-size: 32px;
            background: linear-gradient(90deg, #00303F, #DCAE1D);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 20px;
        }
        .container {
            display: flex;
            gap: 20px;
            flex: 1;
            overflow: hidden;
        }
        .left {
            flex: 2;
            background: #fff;
            border-radius: 20px;
            overflow: hidden;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.2);
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .left img {
            width: 100%;
            height: 100%;
            object-fit: contain;
        }
        .right {
            flex: 1;
            background: rgba(255,255,255,0.9);
            border-radius: 20px;
            padding: 25px;
            box-shadow: 0 10px 25px rgba(0,48,63,0.2);
            display: flex;
            flex-direction: column;
            overflow-y: auto;
        }
        .stat {
            margin-bottom: 20px;
        }
        .stat-label {
            font-weight: 600;
            font-size: 14px;
            margin-bottom: 5px;
        }
        .stat-value {
            font-size: 24px;
            font-weight: bold;
            color: #00303F;
        }
        .bar {
            width: 100%;
            height: 12px;
            border-radius: 6px;
            background: #e0e0e0;
            margin-top: 8px;
            overflow: hidden;
        }
        .bar-fill {
            height: 100%;
            border-radius: 6px;
            background: linear-gradient(90deg, #00303F, #DCAE1D);
            transition: width 0.3s ease;
        }
        canvas {
            width: 100%;
            height: 200px;
            margin-top: 20px;
        }
        .upload {
            margin-top: auto;
            padding-top: 20px;
            border-top: 2px solid #e0e0e0;
        }
        .file-input-wrapper {
            position: relative;
            overflow: hidden;
            display: inline-block;
            width: 100%;
        }
        .file-input-wrapper input[type=file] {
            position: absolute;
            left: -9999px;
        }
        .file-input-label {
            display: block;
            padding: 10px;
            background: #fff;
            border: 2px dashed #00303F;
            border-radius: 8px;
            text-align: center;
            cursor: pointer;
            margin-bottom: 10px;
            transition: all 0.3s;
        }
        .file-input-label:hover {
            background: #f0f0f0;
            border-color: #DCAE1D;
        }
        .file-name {
            font-size: 12px;
            color: #666;
            margin-bottom: 10px;
            text-align: center;
            min-height: 18px;
        }
        button {
            width: 100%;
            background: linear-gradient(90deg, #DCAE1D, #00303F);
            border: none;
            color: white;
            padding: 12px;
            border-radius: 8px;
            cursor: pointer;
            font-weight: bold;
            font-size: 16px;
            transition: opacity 0.3s;
        }
        button:hover:not(:disabled) {
            opacity: 0.85;
        }
        button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        .legend {
            display: flex;
            gap: 15px;
            justify-content: center;
            margin-top: 10px;
            font-size: 12px;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 5px;
        }
        .legend-box {
            width: 20px;
            height: 10px;
            border-radius: 2px;
        }
        .status-message {
            padding: 10px;
            border-radius: 6px;
            margin-top: 10px;
            text-align: center;
            font-size: 14px;
            display: none;
        }
        .status-message.success {
            background: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
        .status-message.error {
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
        .loader {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #00303F;
            border-radius: 50%;
            width: 30px;
            height: 30px;
            animation: spin 1s linear infinite;
            margin: 10px auto;
            display: none;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <h1>SAE-3 Semiautonomous Lane Detection</h1>
    <div class="container">
        <div class="left">
            <img src="{{ url_for('video_feed') }}" alt="Video Stream">
        </div>
        <div class="right">
            <div class="stat">
                <div class="stat-label">Detection Confidence:</div>
                <div class="stat-value"><span id="conf">0.0</span>%</div>
                <div class="bar"><div id="confBar" class="bar-fill" style="width:0%"></div></div>
            </div>
            <div class="stat">
                <div class="stat-label">Processing Speed:</div>
                <div class="stat-value"><span id="fps">0.0</span> FPS</div>
                <div class="bar"><div id="fpsBar" class="bar-fill" style="width:0%"></div></div>
            </div>
            <div class="stat">
                <div class="stat-label">Overall Accuracy:</div>
                <div class="stat-value"><span id="acc">0.0</span>%</div>
                <div class="bar"><div id="accBar" class="bar-fill" style="width:0%"></div></div>
            </div>

            <canvas id="perfChart"></canvas>
            <div class="legend">
                <div class="legend-item">
                    <div class="legend-box" style="background:#7A9D96"></div>
                    <span>Confidence</span>
                </div>
                <div class="legend-item">
                    <div class="legend-box" style="background:#DCAE1D"></div>
                    <span>Accuracy</span>
                </div>
                <div class="legend-item">
                    <div class="legend-box" style="background:#00303F"></div>
                    <span>FPS</span>
                </div>
            </div>

            <div class="upload">
                <form id="uploadForm" enctype="multipart/form-data">
                    <div class="file-input-wrapper">
                        <label for="videoFile" class="file-input-label">
                            📁 Choose Video File
                        </label>
                        <input type="file" id="videoFile" name="video" accept="video/*">
                    </div>
                    <div class="file-name" id="fileName">No file chosen</div>
                    <button type="submit" id="uploadBtn">🚀 Upload & Analyze</button>
                    <div class="loader" id="loader"></div>
                    <div class="status-message" id="statusMsg"></div>
                </form>
            </div>
        </div>
    </div>

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<script>
const ctx = document.getElementById('perfChart').getContext('2d');
const chart = new Chart(ctx, {
    type: 'line',
    data: { 
        labels: Array(20).fill(''),
        datasets: [
            { 
                label: 'Confidence', 
                borderColor: '#7A9D96', 
                backgroundColor: 'rgba(122, 157, 150, 0.1)',
                data: [], 
                fill: true, 
                tension: 0.4,
                pointRadius: 2
            },
            { 
                label: 'Accuracy', 
                borderColor: '#DCAE1D', 
                backgroundColor: 'rgba(220, 174, 29, 0.1)',
                data: [], 
                fill: true, 
                tension: 0.4,
                pointRadius: 2
            },
            { 
                label: 'FPS', 
                borderColor: '#00303F', 
                backgroundColor: 'rgba(0, 48, 63, 0.1)',
                data: [], 
                fill: true, 
                tension: 0.4,
                pointRadius: 2
            }
        ]
    },
    options: { 
        responsive: true,
        maintainAspectRatio: false,
        scales: { 
            x: {display:false}, 
            y: {
                min:0,
                max:100,
                ticks: {
                    callback: function(value) {
                        return value + '%';
                    }
                }
            } 
        },
        plugins: {
            legend: {
                display: false
            }
        }
    }
});

document.getElementById('videoFile').addEventListener('change', function(e) {
    const fileName = e.target.files[0]?.name || 'No file chosen';
    document.getElementById('fileName').textContent = fileName;
});

document.getElementById('uploadForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const fileInput = document.getElementById('videoFile');
    const uploadBtn = document.getElementById('uploadBtn');
    const loader = document.getElementById('loader');
    const statusMsg = document.getElementById('statusMsg');
    
    if (!fileInput.files[0]) {
        showStatus('Please select a video file first!', 'error');
        return;
    }
    
    const formData = new FormData();
    formData.append('video', fileInput.files[0]);
    
    uploadBtn.disabled = true;
    loader.style.display = 'block';
    statusMsg.style.display = 'none';
    
    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok) {
            showStatus('✅ ' + data.message, 'success');
            setTimeout(() => {
                fileInput.value = '';
                document.getElementById('fileName').textContent = 'No file chosen';
            }, 2000);
        } else {
            showStatus('❌ ' + data.error, 'error');
        }
    } catch (error) {
        showStatus('❌ Upload failed: ' + error.message, 'error');
    } finally {
        uploadBtn.disabled = false;
        loader.style.display = 'none';
    }
});

function showStatus(message, type) {
    const statusMsg = document.getElementById('statusMsg');
    statusMsg.textContent = message;
    statusMsg.className = 'status-message ' + type;
    statusMsg.style.display = 'block';
}

function updateStats() {
    fetch('/metrics')
        .then(response => response.json())
        .then(data => {
            const conf = data.confidence;
            const acc = data.accuracy;
            const fps = data.fps;

            document.getElementById("conf").innerText = conf.toFixed(1);
            document.getElementById("fps").innerText = fps.toFixed(1);
            document.getElementById("acc").innerText = acc.toFixed(1);
            
            document.getElementById("confBar").style.width = conf + "%";
            document.getElementById("fpsBar").style.width = Math.min(100, (fps/60*100)) + "%";
            document.getElementById("accBar").style.width = acc + "%";

            const datasets = chart.data.datasets;
            [conf, acc, fps].forEach((v, i) => {
                if (datasets[i].data.length > 20) datasets[i].data.shift();
                datasets[i].data.push(v);
            });
            chart.update('none');
        })
        .catch(err => console.error('Error fetching metrics:', err));
}

setInterval(updateStats, 500);
updateStats();
</script>
</body>
</html>
    """)


if __name__ == "__main__":
    init_camera()
    app.run(debug=False, threaded=True, host='0.0.0.0', port=8000)
