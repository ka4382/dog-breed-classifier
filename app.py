"""Run with python -m streamlit run app.py."""
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.model import class_names, load_classifier
from src.predict import predict


@st.cache_resource
def classifier():
    return load_classifier()


def display_name(folder):
    return folder.split("-", 1)[1].replace("_", " ").title()


st.set_page_config(page_title="Dog Breed Classifier")
st.title("Dog Breed Classifier")
st.write("Choose a photo of one dog. The model always picks one of 20 breeds, even for other animals.")
with st.expander("Which breeds can the model recognize?"):
    st.write(", ".join(display_name(label) for label in class_names()))

upload = st.file_uploader("Dog photo", type=["jpg", "jpeg", "png"])
if upload is not None:
    try:
        with Image.open(upload) as image:
            image.load()
            st.image(image, caption="Uploaded photo", width=380)
            breed, score = predict(classifier(), image)
        st.subheader(display_name(breed))
        st.write(f"Softmax score {score:.1%}")
        st.caption("This score compares the supported breeds. It is not calibrated confidence.")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as error:
        st.error(f"Could not classify this image. {error}")
