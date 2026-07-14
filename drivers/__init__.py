# integration/drivers/__init__.py
"""
Auto-discover driver modules and adapt them to a stable API:
  - get_model(weights_path=None) -> model_obj (or module)
  - run_on_image(model, image: np.ndarray, *, conf_thresh=0.25, imgsz=416) -> dict

The dict returned by run_on_image should be:
  - detection:
      {
        "type": "detection",
        "centers": [(cx,cy), ...],   # may be empty if driver only returns a count
        "vis": bgr_numpy_image_or_None,
        "count": int_or_None        # optional; used when centers list is empty
      }
  - classification:
      {
        "type": "classification",
        "label": "class name",
        "confidence": float,
        "vis": bgr_numpy_image_or_None
      }

We DO NOT modify driver internals or paths; we just adapt their outputs.
"""
print(">>> DRIVER ADAPTER LOADED <<<")

import importlib
import pkgutil
from pathlib import Path
import tempfile
import inspect
import os
from typing import Dict

import numpy as np
import cv2

_THIS_DIR = Path(__file__).resolve().parent

# discover driver modules (files ending with _driver.py)
_module_names = []
for _finder, _name, _ispkg in pkgutil.iter_modules([str(_THIS_DIR)]):
    if _name.endswith("_driver") and _name != "__init__":
        _module_names.append(_name)

DRIVERS: Dict[str, object] = {}


def _save_tmp_image_and_get_path(img: np.ndarray) -> str:
    """Save BGR numpy image to a temp JPG and return path."""
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    path = tf.name
    cv2.imwrite(path, img)
    tf.close()
    return path


def _make_adapter(mod, display_name=None):
    """
    Build an adapter object with:
      - get_model(weights_path=None)
      - run_on_image(model, image: np.ndarray, *, conf_thresh=0.25, imgsz=416)
    """

    class Adapter:
        DRIVER_NAME = getattr(mod, "DRIVER_NAME", display_name or mod.__name__.replace("_driver", ""))
        DRIVER_TYPE = getattr(mod, "DRIVER_TYPE", None)
        __original_module__ = mod

        @staticmethod
        def get_model(weights_path=None):

            # NEW: support class drivers
            for attr in dir(mod):
                obj = getattr(mod, attr)
                if inspect.isclass(obj):
                    try:
                        return obj()
                    except Exception:
                        pass

            for name in ("get_model", "get_banana_model", "load_model"):
                if hasattr(mod, name):
                    fn = getattr(mod, name)
                    try:
                        return fn(weights_path) if weights_path else fn()
                    except TypeError:
                        return fn()

            return mod

        @staticmethod
        def run_on_image(model, image: np.ndarray, *, conf_thresh=0.25, imgsz=416):

            # ---- NEW: Support class-based drivers with detect() ----
            if hasattr(model, "detect") and callable(model.detect):
                try:
                    res = model.detect(image)
                except Exception:
                    return {
                        "type": "detection",
                        "centers": [],
                        "vis": image,
                        "count": 0,
                    }

                if isinstance(res, dict):
                    return {
                        "type": "detection",
                        "centers": [],
                        "vis": res.get("annotated_image", image),
                        "count": res.get("count", 0),
                    }

            # ---- Existing run_* logic (for old drivers) ----

            if hasattr(mod, "run_on_image"):
                try:
                    return mod.run_on_image(model, image, conf_thresh=conf_thresh, imgsz=imgsz)
                except TypeError:
                    return mod.run_on_image(image, conf_thresh=conf_thresh, imgsz=imgsz)

            def call_with_image_path(fn):
                tmp_path = _save_tmp_image_and_get_path(image)
                try:
                    return fn(tmp_path)
                finally:
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass

            run_names = [n for n in dir(mod) if n.startswith("run_")]
            chosen = run_names[0] if run_names else None

            if chosen is None:
                return {
                    "type": "detection",
                    "centers": [],
                    "vis": image,
                    "count": 0,
                }

            fn = getattr(mod, chosen)

            try:
                res = fn(image)
            except Exception:
                res = call_with_image_path(fn)

            if getattr(Adapter, "DRIVER_TYPE", None) == "classification":
                label = "unknown"
                conf = 0.0
                vis = image
                
                if isinstance(res, (tuple, list)):
                    if len(res) >= 1:
                        label = str(res[0])
                    if len(res) == 2:
                        if isinstance(res[1], dict) and "confidence" in res[1]:
                            try:
                                conf_str = str(res[1]["confidence"]).replace("%", "")
                                conf = float(conf_str) / 100.0
                            except Exception:
                                conf = 0.0
                    elif len(res) >= 3:
                        if isinstance(res[1], dict) and "confidence" in res[1]:
                            try:
                                conf_str = str(res[1]["confidence"]).replace("%", "")
                                conf = float(conf_str) / 100.0
                            except Exception:
                                conf = 0.0
                        elif isinstance(res[1], (float, int)):
                            conf = float(res[1])
                        if isinstance(res[-1], np.ndarray):
                            vis = res[-1]
                
                return {
                    "type": "classification",
                    "label": label,
                    "confidence": conf,
                    "vis": vis
                }
                
            if isinstance(res, (tuple, list)) and len(res) >= 2:
                try:
                    count = int(res[0])
                    vis_cand = res[1] if isinstance(res[1], np.ndarray) else image
                    return {
                        "type": "detection",
                        "centers": [],
                        "vis": vis_cand,
                        "count": count,
                    }
                except (ValueError, TypeError):
                    pass
                    
            return {
                "type": "detection",
                "centers": [],
                "vis": image,
                "count": 0,
            }

    return Adapter


# Discover and register all driver adapters
for name in _module_names:
    try:
        full = f"{__package__}.{name}"
        mod = importlib.import_module(full)
        display = getattr(mod, "DRIVER_NAME", name.replace("_driver", "").replace("_", " ").title())
        adapter = _make_adapter(mod, display)
        DRIVERS[display] = adapter
    except Exception:
        # Skip broken drivers but keep going
        continue
