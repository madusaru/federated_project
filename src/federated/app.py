
import streamlit as st
import torch
import torch.nn.functional as F

from pathlib import Path
from PIL import Image, ImageOps
from torchvision import transforms

from src.model import build_model


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Federated AI Skin Cancer",
    page_icon="🔬",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "federated_global_model.pth"

DEVICE = torch.device("cpu")

CLASSES = [
    "Actinic keratoses (akiec)",
    "Basal cell carcinoma (bcc)",
    "Benign keratosis-like lesions (bkl)",
    "Dermatofibroma (df)",
    "Melanoma (mel)",
    "Melanocytic nevi (nv)",
    "Vascular lesions (vasc)"
]


# --------------------------------------------------
# 2. IMAGE PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 3. LOAD FEDERATED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = build_model(pretrained=False)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, checkpoint


# --------------------------------------------------
# 4. PREDICTION FUNCTION
# --------------------------------------------------

def predict(image, model):

    image = ImageOps.exif_transpose(image).convert("RGB")

    tensor = transform(image)
    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        output = model(tensor)

        probabilities = F.softmax(output, dim=1)[0]

    predicted_index = int(
        torch.argmax(probabilities).item()
    )

    predicted_class = CLASSES[predicted_index]

    confidence = probabilities[predicted_index].item() * 100

    scores = {
        CLASSES[i]: probabilities[i].item() * 100
        for i in range(7)
    }

    return predicted_class, confidence, scores


# --------------------------------------------------
# 5. APPLICATION HEADER
# --------------------------------------------------

st.title("🔬 Federated AI for Skin Cancer")

st.markdown(
    "### Skin Lesion Image Classification Using Federated Learning"
)

st.write(
    "Upload a skin-lesion image to classify it into "
    "one of seven HAM10000 categories using the trained "
    "federated global model."
)

st.divider()


# --------------------------------------------------
# 6. LOAD MODEL
# --------------------------------------------------

try:

    with st.spinner("Loading trained federated model..."):
        model, checkpoint = load_model()

    st.success("Federated model loaded successfully!")

except Exception as error:

    st.error(f"Model loading failed: {error}")
    st.stop()


# --------------------------------------------------
# 7. MODEL DETAILS
# --------------------------------------------------

with st.expander("View Model Information"):

    st.write("Architecture: ResNet-18")
    st.write("Learning method: Federated Learning")
    st.write("Aggregation: FedAvg")
    st.write("Hospital clients:", checkpoint.get("num_clients", 3))
    st.write(
        "Communication rounds:",
        checkpoint.get("communication_rounds", 5)
    )
    st.write("Number of classes: 7")
    st.write("Device: CPU")


# --------------------------------------------------
# 8. IMAGE UPLOAD
# --------------------------------------------------

st.subheader("Upload Skin Lesion Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Selected skin-lesion image",
            use_container_width=True
        )

        if st.button(
            "Classify Image",
            type="primary"
        ):

            with st.spinner("Classifying image..."):

                predicted_class, confidence, scores = predict(
                    image,
                    model
                )

                st.session_state["result"] = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "scores": scores
                }

        # Display prediction
        if "result" in st.session_state:

            result = st.session_state["result"]

            st.divider()

            st.subheader("Classification Result")

            st.success(
                f"Predicted Category: {result['class']}"
            )

            st.metric(
                "Model Confidence Score",
                f"{result['confidence']:.2f}%"
            )

            st.caption(
                "This score is the model's softmax output, "
                "not a clinically calibrated probability."
            )

            st.subheader("All Class Scores")

            sorted_scores = sorted(
                result["scores"].items(),
                key=lambda item: item[1],
                reverse=True
            )

            for name, score in sorted_scores:

                st.write(f"**{name}: {score:.2f}%**")

                st.progress(
                    min(max(score / 100, 0.0), 1.0)
                )

    except Exception as error:

        st.error(f"Image processing error: {error}")


# --------------------------------------------------
# 9. MEDICAL DISCLAIMER
# --------------------------------------------------

st.divider()

st.warning(
    """
    **Medical Disclaimer**

    This application is developed as an academic research
    prototype. Its predictions are not medical diagnoses.

    Do not use this application to determine whether a
    lesion is cancerous or to make treatment decisions.
    Consult a qualified dermatologist for medical advice.
    """
)


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.caption(
    "Federated AI for Skin Cancer | ResNet-18 | "
    "Flower | FedAvg | HAM10000 Dataset"
)
