from flask import Flask, render_template, jsonify, request, redirect, url_for, flash
from flask_cors import CORS
import os
import json
from werkzeug.utils import secure_filename
from utils import generate_predictions, createFloor, createScene, generate3D

app = Flask(__name__)
CORS = CORS(app, origins=["*"])
UPLOAD_FOLDER = 'public'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'uploadedImage' not in request.files:
        print('No file part')
        return jsonify({"error": "No file part"}), 400

    file = request.files['uploadedImage']

    if file.filename == '':
        print('No selected file')
        return jsonify({"error": "No selected file"}), 400

    if file:
        # Secure the filename to prevent malicious file names
        from werkzeug.utils import secure_filename
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        print(f'File {filename} uploaded successfully!')

        generate_predictions(file_path)
        with open("detections.json", 'r') as f:
          detections = json.load(f)
        createScene()
        createFloor()
        generate3D(detections)
        return jsonify({"message": "Prediction completed successfully!"}), 200


@app.route('/tic', methods=['POST'])
def tac():
    return jsonify({"message": "Hoorayy"}), 200

if __name__ == '__main__':
    app.run(debug=True)

