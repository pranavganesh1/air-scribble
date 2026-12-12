"""
AirLetters — Real-Time Air-Drawing Recognition

Production-ready live inference application using an asynchronous 3D ResNet-101
model pipeline for air-drawn characters (A-Z, 0-9, and OTHER/Noise rejection).

Key Highlights:
    • Zero-Freeze Asynchronous Inference: Camera and UI remain fluid (30+ FPS)
      while 3D ResNet forward passes execute in a dedicated worker thread.
    • Clean Class Mapping: Correctly identifies 37 classes ('A'-'Z', '0'-'9', 'OTHER').
      Rejection class 'OTHER' is cleanly filtered from the word buffer.
    • Morphological Noise Suppression: Removes webcam CMOS sensor noise and false
      motion triggers using elliptical morphological opening.
    • Fast Stroke-End Detection: Smart settling timeout (0.5s) eliminates long pauses
      after writing a letter.
    • Clipboard Export: Instant copy to system clipboard with 'Y' or Enter.
    • Responsive HUD: Smoothed FPS counter, blinking cursor, and color-coded status.
    • Robust Window Management: Clean termination on window close ('X') and Ctrl+C.

Usage:
    python demo.py
    python demo.py --model-path best.pt --confidence-threshold 0.4
    python demo.py --help

Controls:
    Q / ESC - Quit application
    R       - Reset background subtractor (recalibrate motion detection)
    C       - Clear word buffer and prediction
    Bksp    - Delete last character from word buffer
    Space   - Add space to word buffer
    Y / Ret - Copy word buffer to system clipboard
"""

import argparse
import collections
import logging
import os
import queue
import signal
import sys
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from pytorchvideo.models.resnet import create_resnet

try:
    import pyperclip
    HAS_PYPERCLIP = True
except ImportError:
    HAS_PYPERCLIP = False


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("AirLetters")


# ============================================================
# UTILITIES & PADDING
# ============================================================

def pad_frames(frames: list, target_count: int) -> list:
    """Pad a list of frame tensors to target_count via uniform temporal sampling."""
    n = len(frames)
    if n >= target_count:
        return frames[:target_count]
    if n == 0 or target_count <= 0:
        return frames

    indices = [int(i * n / target_count) for i in range(target_count)]
    indices = [min(idx, n - 1) for idx in indices]
    return [frames[idx] for idx in indices]


def label_id_to_name(label_id: int, class_names=None) -> str:
    """Map class index to human-readable label.
    
    Classes: 0-25 -> 'A'-'Z', 26-35 -> '0'-'9', 36 -> 'OTHER' (Reject/Noise).
    """
    if class_names and 0 <= label_id < len(class_names):
        return class_names[label_id]
    if label_id < 26:
        return chr(ord('A') + label_id)
    elif label_id < 36:
        return str(label_id - 26)
    elif label_id == 36:
        return "OTHER"
    return "Unknown"


# ============================================================
# MODEL LOADER
# ============================================================

def load_model(model_path: str, device: torch.device, use_jit: bool = False, jit_path: str = None):
    """Load model checkpoint (or cached TorchScript JIT) and return (model, class_names, trained_frames)."""

    # 1. Try loading cached TorchScript model if requested
    if use_jit and jit_path and os.path.exists(jit_path):
        logger.info("Loading cached TorchScript JIT model from %s ...", jit_path)
        try:
            model = torch.jit.load(jit_path, map_location=device)
            model.eval()
            logger.info("TorchScript JIT model loaded successfully.")

            # Load checkpoint config for class names if available
            class_names = None
            trained_frames = 16
            if os.path.exists(model_path):
                ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict):
                    cfg = ckpt.get("config", {})
                    class_names = cfg.get("classes", None)
                    trained_frames = cfg.get("frames", 16)
            return model, class_names, trained_frames
        except Exception as exc:
            logger.warning("Could not load TorchScript model: %s. Falling back to PyTorch checkpoint.", exc)

    # 2. Standard PyTorch checkpoint loading
    if not os.path.exists(model_path):
        logger.error("Model path '%s' does not exist.", model_path)
        sys.exit(1)

    logger.info("Loading checkpoint from %s ...", model_path)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    if not isinstance(checkpoint, dict):
        logger.error("Checkpoint is not a dictionary — unsupported format.")
        sys.exit(1)

    state_dict = checkpoint.get("model", checkpoint)
    config = checkpoint.get("config", {})
    num_classes = len(config.get("classes", [])) or 37
    class_names = config.get("classes", None)
    model_depth = config.get("depth", 101)
    trained_frames = config.get("frames", 16)

    if "epoch" in checkpoint:
        logger.info("Checkpoint epoch: %s", checkpoint["epoch"])
    if "val_macro_f1" in checkpoint:
        logger.info("Validation Macro F1: %.4f", checkpoint["val_macro_f1"])

    logger.info(
        "Creating ResNet-%d model (classes=%d, frames=%d) ...",
        model_depth, num_classes, trained_frames,
    )

    model = create_resnet(
        input_channel=3,
        model_num_class=num_classes,
        model_depth=model_depth,
        norm=nn.BatchNorm3d,
        activation=nn.ReLU,
    )

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        logger.error("Model architecture mismatch:\n%s", exc)
        raise

    model = model.to(device)
    model.eval()

    # Optional JIT export
    if use_jit and jit_path:
        logger.info("Exporting TorchScript JIT model to %s ...", jit_path)
        try:
            dummy_input = torch.randn(1, 3, trained_frames, 224, 224, device=device)
            traced_model = torch.jit.trace(model, dummy_input)
            traced_model.save(jit_path)
            logger.info("TorchScript JIT model saved successfully.")
            model = traced_model
        except Exception as exc:
            logger.warning("TorchScript tracing failed: %s. Continuing with PyTorch model.", exc)

    logger.info("Model loaded successfully.")
    return model, class_names, trained_frames


# ============================================================
# ASYNCHRONOUS INFERENCE WORKER
# ============================================================

class InferenceWorker(threading.Thread):
    """Background worker thread that executes model forward passes asynchronously.
    Ensures camera polling and UI rendering never freeze."""

    def __init__(self, model, device, class_names, task_queue, result_queue):
        super().__init__(name="InferenceWorker", daemon=True)
        self.model = model
        self.device = device
        self.class_names = class_names
        self.task_queue = task_queue
        self.result_queue = result_queue
        self.stop_event = threading.Event()

    def run(self):
        logger.debug("Inference worker started.")
        while not self.stop_event.is_set():
            try:
                task = self.task_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if task is None:
                break

            frames_list, frame_count = task
            try:
                # Prepare tensor shape: [1, 3, T, 224, 224]
                input_tensor = (
                    torch.stack(frames_list)
                    .permute(1, 0, 2, 3)
                    .unsqueeze(0)
                    .to(self.device)
                )

                start_time = time.time()
                with torch.inference_mode():
                    outputs = self.model(input_tensor)
                    probs = torch.softmax(outputs, dim=1)
                    pred_idx = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_idx].item()
                inf_time = time.time() - start_time

                pred_label = label_id_to_name(pred_idx, self.class_names)
                self.result_queue.put((pred_label, confidence, inf_time, frame_count))
            except Exception as exc:
                logger.error("Error during model inference: %s", exc)
                self.result_queue.put(("ERROR", 0.0, 0.0, frame_count))
            finally:
                self.task_queue.task_done()
        logger.debug("Inference worker finished.")

    def stop(self):
        self.stop_event.set()
        try:
            self.task_queue.put_nowait(None)
        except Exception:
            pass


# ============================================================
# HUD RENDERER
# ============================================================

def draw_hud(
    frame: np.ndarray,
    num_captured: int,
    num_frames: int,
    status: str,
    pred_label: str,
    confidence: float,
    conf_threshold: float,
    word_buffer: list,
    fps: float,
    is_inferring: bool = False,
    copied_notification: bool = False,
) -> np.ndarray:
    """Draw the modern heads-up display overlay on the camera frame."""

    overlay = frame.copy()
    h, w = overlay.shape[:2]

    # Glassmorphic top bar
    bar_height = min(168, h)
    bar = np.zeros((bar_height, w, 3), dtype=np.uint8)
    cv2.addWeighted(bar, 0.65, overlay[:bar_height], 0.35, 0, overlay[:bar_height])

    # ---- 1. Progress Bar & Frame Count ----
    bar_x, bar_y, bar_w, bar_h = 12, 10, 200, 14
    progress = min(1.0, num_captured / num_frames if num_frames > 0 else 0.0)
    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)

    if is_inferring:
        # Pulsing activity indicator while recognizing
        pulse_phase = int((time.time() * 8) % 8)
        pulse_x = bar_x + int(bar_w * (pulse_phase / 8.0))
        cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 40, 100), -1)
        cv2.rectangle(overlay, (pulse_x, bar_y), (min(bar_x + bar_w, pulse_x + 40), bar_y + bar_h), (255, 120, 255), -1)
        frames_text = "AI Analyzing..."
    else:
        fill_w = int(bar_w * progress)
        if fill_w > 0:
            bar_color = (0, 255, 120) if progress < 1.0 else (0, 200, 255)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
        frames_text = f"Frames: {num_captured}/{num_frames}"

    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (180, 180, 180), 1)
    cv2.putText(
        overlay, frames_text,
        (bar_x + bar_w + 10, bar_y + 11),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1, cv2.LINE_AA,
    )

    # ---- 2. Status Badge ----
    if is_inferring:
        status_color = (255, 120, 255)
        display_status = "Status: Recognizing character..."
    elif status == "Ready":
        status_color = (0, 255, 255)
        display_status = f"Status: {status}"
    elif "Ready in" in status:
        status_color = (120, 180, 255)
        display_status = f"Status: {status}"
    elif "Finishing" in status or "Drawing" in status:
        status_color = (0, 220, 255)
        display_status = f"Status: {status}"
    else:
        status_color = (200, 200, 200)
        display_status = f"Status: {status}"

    cv2.putText(
        overlay, display_status, (12, 48),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 1, cv2.LINE_AA,
    )

    # ---- 3. Prediction & Confidence Card ----
    if pred_label:
        if pred_label == "OTHER":
            pred_color = (0, 140, 255)  # Muted warning orange
            pred_text = "Prediction: [No Letter Detected]"
            conf_text = f"Confidence: {confidence:.1%} (Filtered as noise/non-gesture)"
        elif confidence >= conf_threshold:
            if confidence >= 0.80:
                pred_color = (0, 255, 0)
            elif confidence >= 0.50:
                pred_color = (0, 255, 255)
            else:
                pred_color = (0, 165, 255)
            pred_text = f"Prediction: {pred_label}"
            conf_text = f"Confidence: {confidence:.1%}"
        else:
            pred_color = (0, 60, 240)  # Red (Low confidence)
            pred_text = f"Prediction: {pred_label} (?)"
            conf_text = f"Confidence: {confidence:.1%} (Below threshold)"

        cv2.putText(
            overlay, pred_text, (12, 86),
            cv2.FONT_HERSHEY_SIMPLEX, 0.95, pred_color, 2, cv2.LINE_AA,
        )
        cv2.putText(
            overlay, conf_text, (12, 112),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, pred_color, 1, cv2.LINE_AA,
        )
    else:
        cv2.putText(
            overlay, "Prediction: --", (12, 86),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (130, 130, 130), 2, cv2.LINE_AA,
        )

    # ---- 4. Word Buffer & Clipboard Notification ----
    cursor = "_" if (int(time.time() * 2) % 2 == 0) else " "
    if copied_notification:
        word_text = f"Word: {''.join(word_buffer)}   [Copied to Clipboard!]"
        word_color = (0, 255, 120)
    elif word_buffer:
        word_text = f"Word: {''.join(word_buffer)}{cursor}"
        word_color = (255, 255, 255)
    else:
        word_text = "Word: (Draw letters in air or press Space)"
        word_color = (150, 150, 150)

    cv2.putText(
        overlay, word_text, (12, 148),
        cv2.FONT_HERSHEY_SIMPLEX, 0.70, word_color, 2, cv2.LINE_AA,
    )

    # ---- 5. FPS Meter (Top Right) ----
    fps_text = f"{fps:.0f} FPS"
    (tw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(
        overlay, fps_text, (w - tw - 12, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA,
    )

    # ---- 6. Footer Controls Hint ----
    controls_text = "Q:Quit  R:Reset BG  C:Clear  Space:Space  Bksp:Delete  Y:Copy"
    cv2.putText(
        overlay, controls_text, (12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA,
    )

    return overlay


# ============================================================
# TRANSFORM PIPELINE
# ============================================================

def build_transform(size: int = 224):
    """Build preprocessing transform matching 3D ResNet training."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.45, 0.45, 0.45],
            std=[0.225, 0.225, 0.225],
        ),
    ])


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="AirLetters — Real-Time Air-Drawing Recognition (Production)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-path", type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt"),
        help="Path to the model checkpoint (.pt file)",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Camera device index")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--motion-threshold", type=int, default=3500,
                        help="Min clean non-zero pixels to trigger motion capture")
    parser.add_argument("--capture-interval", type=float, default=0.18,
                        help="Seconds between frame captures while drawing")
    parser.add_argument("--post-prediction-delay", type=float, default=0.45,
                        help="Cooldown seconds after receiving a prediction")
    parser.add_argument("--confidence-threshold", type=float, default=0.35,
                        help="Min confidence to accept prediction into word buffer")
    parser.add_argument("--idle-timeout", type=float, default=0.50,
                        help="Seconds of stillness before auto-predicting partial strokes")
    parser.add_argument("--min-frames-for-idle", type=int, default=4,
                        help="Min frames collected before idle timeout can trigger prediction")
    parser.add_argument("--use-jit", action="store_true",
                        help="Use or generate cached TorchScript JIT model for inference acceleration")
    parser.add_argument("--jit-path", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_traced.pt"),
                        help="Path to cached TorchScript JIT model file")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logger.setLevel(getattr(logging, args.log_level))

    # CPU threading optimization
    if not torch.cuda.is_available():
        cpu_count = os.cpu_count() or 4
        torch.set_num_threads(max(1, cpu_count - 1))
        torch.set_num_interop_threads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window_title = "AirLetters — ResNet-101"

    logger.info("=" * 60)
    logger.info("AirLetters — Real-Time Air-Drawing Recognition (Production Ready)")
    logger.info("=" * 60)

    # ---- 1. Load Model ----
    model, class_names, trained_frames = load_model(
        args.model_path, device, use_jit=args.use_jit, jit_path=args.jit_path
    )
    num_frames = trained_frames
    transform = build_transform(size=224)

    # ---- 2. Initialize Camera ----
    logger.info("Opening camera %d (%dx%d) ...", args.camera_index, args.camera_width, args.camera_height)
    cap = cv2.VideoCapture(args.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        logger.error("Could not open camera device %d.", args.camera_index)
        sys.exit(1)

    # ---- 3. Background Subtractor & Morphological Filter ----
    fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # ---- 4. Threaded Inference Setup ----
    task_queue = queue.Queue(maxsize=2)
    result_queue = queue.Queue()
    worker = InferenceWorker(model, device, class_names, task_queue, result_queue)
    worker.start()

    # ---- 5. Application State ----
    frames = []
    pred_label = ""
    confidence = 0.0
    word_buffer = []

    is_inferring = False
    last_capture_time = 0.0
    last_motion_time = 0.0
    cooldown_until = 0.0

    fps_smoothed = 30.0
    prev_frame_time = time.time()
    consecutive_failures = 0
    copied_until = 0.0

    shutdown_requested = False

    def signal_handler(sig, frame_obj):
        nonlocal shutdown_requested
        shutdown_requested = True
        logger.info("Termination signal received. Cleaning up...")

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        while not shutdown_requested:
            ret, frame = cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    logger.error("Camera disconnected or 30 consecutive read failures occurred. Exiting.")
                    break
                time.sleep(0.01)
                continue
            consecutive_failures = 0

            # ---- FPS Smoothing (Exponential Moving Average) ----
            now = time.time()
            dt = now - prev_frame_time
            prev_frame_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps_smoothed = 0.90 * fps_smoothed + 0.10 * inst_fps

            current_time = now
            in_cooldown = current_time < cooldown_until

            # ---- Asynchronous Result Check ----
            try:
                res_label, res_conf, res_inf_time, _ = result_queue.get_nowait()
                is_inferring = False
                pred_label = res_label
                confidence = res_conf

                logger.info(
                    "Prediction: %s | Confidence: %.1f%% | Inference Time: %.2fs",
                    pred_label, confidence * 100, res_inf_time,
                )

                # Append to word buffer if valid character
                is_valid_char = pred_label not in ("OTHER", "Unknown", "ERROR", "")
                if confidence >= args.confidence_threshold and is_valid_char:
                    word_buffer.append(pred_label)

                # Set cooldown to prevent immediate capture of trailing hand motion
                cooldown_until = current_time + args.post_prediction_delay
                last_capture_time = cooldown_until
                last_motion_time = current_time
            except queue.Empty:
                pass

            # ---- Motion Detection with Morphological Noise Suppression ----
            fgmask = fgbg.apply(frame)
            # Remove shadows (gray 127) by keeping only high confidence foreground
            thresh = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)[1]
            # Eliminate CMOS sensor noise via morphological opening
            clean_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, morph_kernel)
            non_zero_count = cv2.countNonZero(clean_mask)

            has_motion = non_zero_count > args.motion_threshold
            if has_motion and not in_cooldown and not is_inferring:
                last_motion_time = current_time

            # ---- Capture Frame During Drawing ----
            if (
                has_motion
                and not in_cooldown
                and not is_inferring
                and len(frames) < num_frames
                and (current_time - last_capture_time >= args.capture_interval)
            ):
                last_capture_time = current_time
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_tensor = transform(frame_rgb)
                frames.append(frame_tensor)
                logger.debug("Captured frame %d/%d (motion: %d px)", len(frames), num_frames, non_zero_count)

            # ---- Smart Stroke Settling (Idle Timeout on Partial Strokes) ----
            if (
                len(frames) >= args.min_frames_for_idle
                and len(frames) < num_frames
                and not in_cooldown
                and not is_inferring
                and (current_time - last_motion_time >= args.idle_timeout)
            ):
                logger.info("Stroke completed (%d frames) — padding to %d and dispatching to worker...", len(frames), num_frames)
                padded_frames = pad_frames(frames, num_frames)
                try:
                    task_queue.put_nowait((padded_frames, len(frames)))
                    is_inferring = True
                except queue.Full:
                    logger.warning("Inference queue full. Dropping frame buffer.")
                frames = []

            # ---- Complete Frame Buffer Dispatch ----
            if len(frames) == num_frames and not is_inferring:
                logger.info("Full sequence (%d frames) captured — dispatching to worker...", num_frames)
                try:
                    task_queue.put_nowait((list(frames), len(frames)))
                    is_inferring = True
                except queue.Full:
                    logger.warning("Inference queue full. Dropping frame buffer.")
                frames = []

            # ---- Status Formatting ----
            if is_inferring:
                status = "Recognizing..."
            elif in_cooldown:
                remaining = max(0, cooldown_until - current_time)
                status = f"Ready in {remaining:.1f}s"
            elif len(frames) > 0:
                idle_elapsed = current_time - last_motion_time
                if idle_elapsed > 0.25 and len(frames) >= args.min_frames_for_idle:
                    idle_remaining = max(0, args.idle_timeout - idle_elapsed)
                    status = f"Finishing in {idle_remaining:.1f}s ({len(frames)}/{num_frames})"
                else:
                    status = f"Drawing... ({len(frames)}/{num_frames})"
            else:
                status = "Ready"

            # ---- Draw HUD ----
            copied_active = (current_time < copied_until)
            overlay = draw_hud(
                frame=frame,
                num_captured=len(frames),
                num_frames=num_frames,
                status=status,
                pred_label=pred_label,
                confidence=confidence,
                conf_threshold=args.confidence_threshold,
                word_buffer=word_buffer,
                fps=fps_smoothed,
                is_inferring=is_inferring,
                copied_notification=copied_active,
            )

            cv2.imshow(window_title, overlay)

            # ---- Check for Window Close ('X' Button) ----
            if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                logger.info("Window close ('X') requested by user.")
                break

            # ---- Keyboard Controls ----
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q') or key == 27:  # Q or ESC
                break
            elif key == ord('r') or key == ord('R'):
                fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
                frames = []
                logger.info("Background subtractor reset.")
            elif key == ord('c') or key == ord('C'):
                word_buffer.clear()
                pred_label = ""
                confidence = 0.0
                frames = []
                logger.info("Word buffer and prediction cleared.")
            elif key == 32:  # Spacebar
                word_buffer.append(" ")
                logger.info("Space added to word buffer.")
            elif key == 8:  # Backspace
                if word_buffer:
                    popped = word_buffer.pop()
                    logger.info("Deleted character: '%s'", popped)
            elif key == ord('y') or key == ord('Y') or key == 13:  # Y or Enter
                if HAS_PYPERCLIP:
                    word_str = "".join(word_buffer)
                    pyperclip.copy(word_str)
                    copied_until = time.time() + 2.0
                    logger.info("Copied word buffer to clipboard: '%s'", word_str)
                else:
                    logger.warning("pyperclip is not available; cannot copy to clipboard.")

    finally:
        logger.info("Shutting down application...")
        worker.stop()
        worker.join(timeout=2.0)
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Clean shutdown completed.")


if __name__ == "__main__":
    main()