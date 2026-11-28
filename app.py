import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Crop Disease Detection", page_icon="🌿")

@st.cache_resource
def load():
    m = tf.keras.models.load_model("plant_disease_model.keras")
    names = json.load(open("class_names.json"))
    return m, names

model, class_names = load()

THRESHOLD = 0.75
tips = {
    "healthy": "Plant healthy hai. Koi treatment nahi chahiye.",
    "Early_blight": "Infected patte hata do, copper ya mancozeb based fungicide use karo, aur paudhon ke beech jagah rakho.",
    "Late_blight": "Turant infected hissa hata do, fungicide (chlorothalonil ya mancozeb) lagao, aur paani patton pe mat do.",
}

st.title("🌿 Crop Disease Detection")
st.caption("Tomato aur Potato (Early blight, Late blight, healthy). Saaf, single leaf ki photo upload karo.")

f = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
if f:
    img = Image.open(f).convert("RGB")
    st.image(img, use_container_width=True)
    x = np.expand_dims(np.array(img.resize((224, 224)), dtype="float32"), 0)
    p = model.predict(x, verbose=0)[0]
    order = np.argsort(p)[::-1]
    name, conf = class_names[order[0]], p[order[0]]
    pretty = lambda n: n.replace("___", " - ").replace("_", " ")

    if conf < THRESHOLD:
        st.warning("Not sure. Ek saaf, single leaf ki photo dobara lo.")
    else:
        st.success(f"{pretty(name)} ({conf*100:.1f}%)")
        st.info(next((v for k, v in tips.items() if k in name), ""))

    st.subheader("Top 3")
    for j in order[:3]:
        st.write(f"{pretty(class_names[j])}: {p[j]*100:.1f}%")