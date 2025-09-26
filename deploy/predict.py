import argparse
import json
from pathlib import Path

import numpy as np
import librosa
import tensorflow as tf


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


def load_artifacts(export_dir):
    export_dir = Path(export_dir)
    model_path = export_dir / "dysarthria_cnn_keras.h5"
    meta_path = export_dir / "metadata.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata not found at {meta_path}")
    model = tf.keras.models.load_model(str(model_path))
    with open(meta_path, "r") as f:
        meta = json.load(f)
    return model, meta


def predict(wav_path, export_dir="export"):
    model, meta = load_artifacts(export_dir)
    n_mfcc = int(meta["n_mfcc"]) if "n_mfcc" in meta else 40
    target_frames = int(meta["target_frames"]) if "target_frames" in meta else 200
    frame_hop = float(meta["frame_hop"]) if "frame_hop" in meta else 0.025
    frame_win = float(meta["frame_win"]) if "frame_win" in meta else 0.025
    threshold = float(meta["threshold"]) if "threshold" in meta else 0.5

    feats = extract_mfcc_frames(wav_path, n_mfcc, target_frames, frame_hop, frame_win)
    batch = np.expand_dims(feats, 0)
    score = float(model.predict(batch, verbose=0).ravel()[0])
    label = 1.0 if score >= threshold else 0.0
    return {
        "score": score,
        "threshold": threshold,
        "predicted_label": label,
        "label_meaning": {"0.0": "non_dysarthria", "1.0": "dysarthria"}[str(label)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True, help="Path to input .wav file")
    parser.add_argument("--export", default="export", help="Path to export directory")
    args = parser.parse_args()

    result = predict(args.wav, args.export)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


