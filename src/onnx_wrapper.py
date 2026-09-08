"""ONNX Runtime wrapper — drop-in replacement for FallDetector.predict().

Usage:
    from src.onnx_wrapper import OnnxFallDetector
    model = OnnxFallDetector("models/checkpoints/best.onnx")
    probs = model.predict(tensor)  # same interface as FallDetector
"""
from pathlib import Path

import numpy as np


class OnnxFallDetector:
    """Thin wrapper around onnxruntime that mirrors FallDetector.predict()."""

    def __init__(self, onnx_path):
        try:
            import onnxruntime as ort
        except ImportError:
            raise SystemExit(
                "onnxruntime not installed: pip install onnxruntime"
            ) from None
        p = Path(onnx_path)
        if not p.is_file():
            raise SystemExit(f"ONNX model not found: {p}")
        self._session = ort.InferenceSession(
            str(p), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name

    def predict(self, x, threshold=0.4):
        """Run inference and return softmax probabilities.

        Args:
            x: torch.Tensor of shape (B, 30, 5) or numpy array.
        Returns:
            torch.Tensor of shape (B, 4) with probabilities [NORMAL, SITTING, FALLING, FALLEN].
        """
        import torch

        if isinstance(x, torch.Tensor):
            arr = x.detach().cpu().numpy()
        else:
            arr = np.asarray(x, dtype=np.float32)

        logits = self._session.run(None, {self._input_name: arr})[0]
        # softmax
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp / exp.sum(axis=-1, keepdims=True)
        return torch.from_numpy(probs)
