from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from sign_language.checkpoint import ModelBundle, load_model_bundle, model_output
from sign_language.decoder import DecoderResult, TemporalDecoder
from sign_language.speech import SpeechWorker


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time sign-language translator")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights.pth"))
    parser.add_argument("--classes", type=Path, default=Path("classes.json"))
    parser.add_argument("--architecture", default="auto")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--confidence", type=float, default=0.8)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--empty-seconds", type=float, default=5.0)
    parser.add_argument("--release-seconds", type=float, default=0.35)
    parser.add_argument("--smoothing-frames", type=int, default=5)
    parser.add_argument("--roi", default="0.56,0.12,0.38,0.68")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--tts-rate", type=int, default=165)
    parser.add_argument("--allow-unsafe-checkpoint", action="store_true")
    parser.add_argument("--list-cameras", action="store_true")
    return parser.parse_args()


def parse_roi(value: str) -> tuple[float, float, float, float]:
    parts = tuple(float(item.strip()) for item in value.split(","))
    if len(parts) != 4:
        raise ValueError("ROI must contain x,y,width,height")
    x, y, width, height = parts
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > 1 or y + height > 1:
        raise ValueError("ROI values must describe a valid normalized rectangle")
    return parts


def camera_indexes(limit: int = 10) -> list[int]:
    available = []
    for index in range(limit):
        capture = cv2.VideoCapture(index)
        if capture.isOpened():
            success, _ = capture.read()
            if success:
                available.append(index)
        capture.release()
    return available


def roi_coordinates(frame: np.ndarray, roi: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    height, width = frame.shape[:2]
    x, y, roi_width, roi_height = roi
    left = int(round(x * width))
    top = int(round(y * height))
    right = int(round((x + roi_width) * width))
    bottom = int(round((y + roi_height) * height))
    return left, top, right, bottom


def preprocess(region: np.ndarray, bundle: ModelBundle) -> torch.Tensor:
    resized = cv2.resize(region, (bundle.image_size[1], bundle.image_size[0]), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    values = rgb.astype(np.float32) / 255.0
    values = np.transpose(values, (2, 0, 1))
    tensor = torch.from_numpy(np.ascontiguousarray(values)).unsqueeze(0).to(bundle.device)
    mean = torch.tensor(bundle.mean, dtype=tensor.dtype, device=bundle.device).view(1, 3, 1, 1)
    standard_deviation = torch.tensor(
        bundle.standard_deviation, dtype=tensor.dtype, device=bundle.device
    ).view(1, 3, 1, 1)
    return (tensor - mean) / standard_deviation


def predict(region: np.ndarray, bundle: ModelBundle) -> np.ndarray:
    inputs = preprocess(region, bundle)
    with torch.inference_mode():
        logits = model_output(bundle.model(inputs))
        probabilities = torch.softmax(logits, dim=1)[0]
    return probabilities.detach().cpu().numpy()


def draw_progress(frame: np.ndarray, origin: tuple[int, int], width: int, value: float, color: tuple[int, int, int]) -> None:
    x, y = origin
    bounded = min(1.0, max(0.0, value))
    cv2.rectangle(frame, (x, y), (x + width, y + 12), (50, 50, 50), -1)
    cv2.rectangle(frame, (x, y), (x + int(width * bounded), y + 12), color, -1)


def draw_overlay(
    frame: np.ndarray,
    coordinates: tuple[int, int, int, int],
    result: DecoderResult,
    fps: float,
    speech_error: str | None,
    confidence_threshold: float,
) -> None:
    left, top, right, bottom = coordinates
    roi_color = (80, 220, 80) if result.confidence >= confidence_threshold else (0, 180, 255)
    cv2.rectangle(frame, (left, top), (right, bottom), roi_color, 3)
    cv2.putText(frame, "Place one hand inside the box", (left, max(30, top - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, roi_color, 2)
    panel_height = 170
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], panel_height), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.putText(frame, f"Prediction: {result.label}  Confidence: {result.confidence:.1%}", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2)
    cv2.putText(frame, f"Text: {result.text or '-'}", (24, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 240, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 150, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)
    draw_progress(frame, (24, 92), 300, result.candidate_progress, (80, 220, 80))
    cv2.putText(frame, "Stable sign", (335, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    draw_progress(frame, (24, 120), 300, result.empty_progress, (255, 180, 40))
    cv2.putText(frame, "Empty frame", (335, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    cv2.putText(frame, "Q/Esc quit  C clear  S speak  Backspace delete  Space add", (24, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
    if speech_error:
        cv2.putText(frame, f"TTS unavailable: {speech_error[:70]}", (24, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1)


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open camera {index}")
    return capture


def run(arguments: argparse.Namespace) -> None:
    roi = parse_roi(arguments.roi)
    classes_path = arguments.classes if arguments.classes.exists() else None
    bundle = load_model_bundle(
        checkpoint_path=arguments.checkpoint,
        classes_path=classes_path,
        architecture=arguments.architecture,
        image_size=arguments.image_size,
        device_name=arguments.device,
        allow_unsafe_checkpoint=arguments.allow_unsafe_checkpoint,
    )
    decoder = TemporalDecoder(
        class_names=bundle.class_names,
        confidence_threshold=arguments.confidence,
        hold_seconds=arguments.hold_seconds,
        empty_seconds=arguments.empty_seconds,
        release_seconds=arguments.release_seconds,
        smoothing_frames=arguments.smoothing_frames,
    )
    speaker = SpeechWorker(enabled=not arguments.no_tts, rate=arguments.tts_rate)
    capture = open_camera(arguments.camera, arguments.width, arguments.height)
    frame_failures = 0
    last_time = time.monotonic()
    fps = 0.0
    window_name = "AI Project 3 - Real-time Sign Language Translator"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        while True:
            success, frame = capture.read()
            if not success:
                frame_failures += 1
                if frame_failures >= 20:
                    raise RuntimeError("Camera stopped returning frames")
                continue
            frame_failures = 0
            if not arguments.no_mirror:
                frame = cv2.flip(frame, 1)
            coordinates = roi_coordinates(frame, roi)
            left, top, right, bottom = coordinates
            region = frame[top:bottom, left:right]
            probabilities = predict(region, bundle)
            now = time.monotonic()
            result = decoder.update(probabilities, now)
            if result.finalized:
                speaker.speak(result.finalized)
            elapsed = max(now - last_time, 1e-6)
            current_fps = 1.0 / elapsed
            fps = current_fps if fps == 0 else fps * 0.9 + current_fps * 0.1
            last_time = now
            draw_overlay(frame, coordinates, result, fps, speaker.error, arguments.confidence)
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                decoder.clear()
            elif key == ord("s"):
                speaker.speak(decoder.text)
            elif key in (8, 127):
                decoder.delete_last()
            elif key == 32:
                decoder.add_space()
    finally:
        capture.release()
        cv2.destroyAllWindows()
        speaker.close()


def main() -> None:
    arguments = parse_arguments()
    if arguments.list_cameras:
        print(json.dumps({"cameras": camera_indexes()}))
        return
    run(arguments)


if __name__ == "__main__":
    main()
