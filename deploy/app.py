import json
from pathlib import Path
import tempfile
import shutil
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import librosa
import tensorflow as tf
from flask import Flask, request, render_template_string


HTML = """
<!doctype html>
<title>Dysarthria Detection (Minimal)</title>
<h2>Upload a WAV file</h2>
<form method=post enctype=multipart/form-data>
  <input type=file name=wav accept=.wav><br><br>
  <input type=submit value=Predict>
  <p>{{ message }}</p>
  {% if result %}
  <pre>{{ result }}</pre>
  {% endif %}
</form>
"""


def trim_and_normalize(x, top_db=30.0):
    x_trim, _ = librosa.effects.trim(x, top_db=top_db)
    peak = np.max(np.abs(x_trim)) if x_trim.size > 0 else 0.0
    if peak > 0:
        x_trim = x_trim / peak
    return x_trim


def extract_mfcc_frames(audio_path, n_mfcc, target_frames, frame_hop, frame_win):
    x, sr = librosa.load(audio_path, mono=True)
    x = trim_and_normalize(x)
    hop_length = int(frame_hop * sr)
    win_length = int(frame_win * sr)
    mfcc = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length, n_fft=win_length)
    t = mfcc.shape[1]
    if t < target_frames:
        pad = target_frames - t
        mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode='constant')
    else:
        mfcc = mfcc[:, :target_frames]
    mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-8)
    mfcc = np.transpose(mfcc, (1, 0))
    return mfcc[..., np.newaxis]


def load_artifacts(export_dir="export"):
    export_dir = Path(export_dir)
    model_path = export_dir / "dysarthria_cnn_keras.h5"
    meta_path = export_dir / "metadata.json"
    model = tf.keras.models.load_model(str(model_path))
    with open(meta_path, "r") as f:
        meta = json.load(f)
    return model, meta


app = Flask(__name__)
model, meta = load_artifacts("export")


@app.route('/', methods=['GET', 'POST'])
def index():
    message = ""
    result_text = None
    if request.method == 'POST':
        file = request.files.get('wav')
        if not file:
            message = "Please choose a .wav file"
        else:
            tmpdir = tempfile.mkdtemp()
            try:
                temp_path = Path(tmpdir) / 'upload.wav'
                file.save(str(temp_path))
                n_mfcc = int(meta.get("n_mfcc", 40))
                target_frames = int(meta.get("target_frames", 200))
                frame_hop = float(meta.get("frame_hop", 0.025))
                frame_win = float(meta.get("frame_win", 0.025))
                threshold = float(meta.get("threshold", 0.5))

                feats = extract_mfcc_frames(str(temp_path), n_mfcc, target_frames, frame_hop, frame_win)
                batch = np.expand_dims(feats, 0)
                score = float(model.predict(batch, verbose=0).ravel()[0])
                label = 1.0 if score >= threshold else 0.0
                label_meaning = {"0.0": "non_dysarthria", "1.0": "dysarthria"}[str(label)]
                result = {
                    "score": score,
                    "threshold": threshold,
                    "predicted_label": label,
                    "label_meaning": label_meaning,
                }
                result_text = json.dumps(result, indent=2)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
    return render_template_string(HTML, message=message, result=result_text)


if __name__ == '__main__':
    app.run(debug=True)


