import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

DRIVER_TYPE = "classification"

device = torch.device("cpu")

# === Load model ===
variety_model_path = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "models",
        "banana_variety.pth"
    )
)
variety_class_path = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "models",
        "banana_variety_class_names.pth"
    )
)

if os.path.exists(variety_model_path) and os.path.exists(variety_class_path):
    variety_class_names = torch.load(variety_class_path)
    model = models.resnet50(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(variety_class_names))
    model.load_state_dict(torch.load(variety_model_path, map_location=device))
    model = model.to(device)
    model.eval()
else:
    model, variety_class_names = None, None

preprocess = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def run_banana_variety(image_input):
    if model is None:
        return "Model not found", None
        
    if isinstance(image_input, str):
        image = Image.open(image_input).convert("RGB")
    else:
        import cv2
        import numpy as np
        if len(image_input.shape) == 3 and image_input.shape[2] == 3:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = image_input
        image = Image.fromarray(img_rgb)
        
    input_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        _, pred_idx = torch.max(outputs, 1)
        pred_class = variety_class_names[pred_idx.item()]
    return pred_class, None
