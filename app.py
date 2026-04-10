
import os
import json

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

try:
    import timm
except ImportError:
    timm = None


st.set_page_config(page_title="⚽ Celebrity & Football Player Classifier", layout="wide")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_FILE   = "celebrity_classifier_efficientnet_b0.pth"
CLASSES_FILE = "class_names.json"

@st.cache_resource
def load_model():
    with open(CLASSES_FILE, "r") as f:
        class_names = json.load(f)
    if timm is None:
        st.error("timm not installed. Run: pip install timm")
        st.stop()
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(class_names))
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    model.to(device)
    model.eval()
    return model, class_names

input_size = 224

eval_transform = transforms.Compose([
    transforms.Resize((input_size, input_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

tta_transforms = [
    transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(input_size),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
]


def predict_pil(image, model, class_names, topk=3, use_tta=True):
    if use_tta:
        avg_probs = torch.zeros(len(class_names)).to(device)
        with torch.no_grad():
            for t in tta_transforms:
                tensor = t(image).unsqueeze(0).to(device)
                avg_probs += torch.softmax(model(tensor), dim=1).squeeze(0)
        avg_probs /= len(tta_transforms)
        top_probs, top_idxs = torch.topk(avg_probs, k=topk)
    else:
        with torch.no_grad():
            tensor = eval_transform(image).unsqueeze(0).to(device)
            probs  = torch.softmax(model(tensor), dim=1)
            top_probs, top_idxs = torch.topk(probs, k=topk, dim=1)
        top_probs = top_probs[0]
        top_idxs  = top_idxs[0]
    return [(class_names[i.item()], p.item())
            for p, i in zip(top_probs.cpu(), top_idxs.cpu())]



# ── UI ──────────────────────────────────────────────────────────────
st.title("⚽ Celebrity & Football Player Classifier")
st.markdown(
    "Upload a face photo to identify who it is — includes football players "
    "(Ronaldo, Messi, Neymar, Mbappé...) and other famous athletes.  \n"
    "Model: **EfficientNet-B0** · Dataset: **HuggingFace `ares1123/celebrity_dataset`** · "
    "GitHub: [Ag-neto](https://github.com/Ag-neto)"
)

if not (os.path.exists(MODEL_FILE) and os.path.exists(CLASSES_FILE)):
    st.warning(
        f"Model files not found.\n\n"
        f"Please place `{MODEL_FILE}` and `class_names.json` in the same folder as `app.py`.\n\n"
        "Run the training notebook first to generate these files."
    )
    st.stop()

model, class_names = load_model()

use_tta = True

with st.sidebar:
    st.markdown(f"**Classes:** {len(class_names)}")
    st.markdown("**GitHub:** [Ag-neto](https://github.com/Ag-neto/football-player-classifier-capstone)")
    with st.expander("All classes"):
        for name in sorted(class_names):
            st.write(f"• {name}")

uploaded_file = st.file_uploader(
    "Upload a face photo", type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        with st.spinner("Classifying..."):
            results = predict_pil(image, model, class_names, topk=1, use_tta=use_tta)

        name, prob = results[0]
        st.subheader("🏆 Prediction")
        st.progress(prob, text=f"**{name}** — {prob*100:.1f}%")
