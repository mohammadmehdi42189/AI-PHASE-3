# AI Project 3 - Phase 3

This repository implements the real-time sign-language-to-speech system required by Phase 3.

## Features

- Live webcam capture with OpenCV
- Visible hand region of interest
- PyTorch inference on CPU, CUDA, or Apple MPS
- Rolling probability smoothing
- Configurable confidence threshold
- Two-second stable-sign confirmation
- Five-second `nothing` or `background` phrase finalization
- Offline text-to-speech with `pyttsx3`
- Non-blocking speech worker
- Support for letters, `space`, and `del`
- TorchScript and standard PyTorch checkpoint loading
- Residual CNN and MobileNetV3-Small support
- Automated temporal-decoder and model tests

## Required files

Place the trained Phase 2 checkpoint in the repository root:

```text
weights.pth
```

The default class order is stored in `classes.json`:

```text
A ... Z, del, nothing, space
```

The class order must exactly match the output order used during Phase 2 training.

## Recommended Phase 2 checkpoint format

```python
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "architecture": "residual_cnn",
        "image_size": 64,
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "dropout": 0.35,
    },
    "weights.pth",
)
```

For a different Phase 2 architecture, TorchScript is the safest integration format:

```python
model.eval()
example = torch.zeros(1, 3, 64, 64, device=next(model.parameters()).device)
traced = torch.jit.trace(model, example)
traced.save("weights.pt")
```

Then run:

```bash
python main.py --checkpoint weights.pt
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py --checkpoint weights.pth
```

Useful options:

```bash
python main.py --list-cameras
python main.py --camera 1
python main.py --device cpu
python main.py --confidence 0.85
python main.py --hold-seconds 2 --empty-seconds 5
python main.py --roi 0.56,0.12,0.38,0.68
python main.py --no-tts
```

## Controls

| Key | Action |
| --- | --- |
| `Q` or `Esc` | Quit |
| `C` | Clear text |
| `S` | Speak current text |
| `Backspace` | Delete last character |
| `Space` | Add a space |

To enter the same letter twice, briefly show `nothing` or move the hand away between letters.

## Recognition logic

The application averages recent model probabilities. A prediction is accepted only when it stays above the confidence threshold for two continuous seconds. It is then added to the visible text.

When `nothing`, `background`, `blank`, or `no_gesture` remains active for five seconds, the current text is finalized, spoken, and cleared for the next phrase.

## Checkpoint compatibility

The loader accepts:

- TorchScript models
- Checkpoints containing `model_state_dict`
- Checkpoints containing `state_dict`
- Raw state dictionaries for the included architectures
- Full serialized modules only with `--allow-unsafe-checkpoint`

Supported metadata keys include `class_names`, `classes`, `architecture`, `image_size`, `mean`, `std`, and `dropout`.

## Validation

```bash
python -m compileall -q main.py sign_language tests
python -m unittest discover -s tests -v
```

The webcam and final trained accuracy must be validated locally with the actual Phase 2 weights because cameras and trained weights are not available in automated CI.
