import streamlit as st
from PIL import Image
from src.clip_model import load_clip, predict, PROMPTS

cached_model = st.cache_resource(load_clip)

st.set_page_config(page_title="Archetype | Fantasy character classifier", page_icon="✦")
st.markdown("""<style>
.stApp {background:radial-gradient(ellipse at top left,#223934,transparent 48%),#101619;color:#f5eedb}
h1,h2,h3 {font-family:Georgia,serif!important}
</style>""", unsafe_allow_html=True)
st.caption("✦   VISUAL FIELD GUIDE     /     CLIP ViT-B/32")
st.title("Character archetypes")
st.write("Upload a fantasy character to see which description fits best.")
file = st.file_uploader("Character artwork", type=["jpg","jpeg","png","webp"])
if file is None:
    for column, (label, prompt) in zip(st.columns(3), PROMPTS.items()):
        with column:
            st.subheader(label.title())
            st.write(prompt)
else:
    try:
        with Image.open(file) as source:
            if source.width * source.height > 24000000:
                raise ValueError("Image exceeds 24 megapixels.")
            image = source.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Choose a valid image of up to 24 megapixels.")
        st.stop()
    left, right = st.columns(2)
    left.image(image, width="stretch")
    with right:
        with st.spinner("Comparing image and descriptions…"):
            try:
                ranked = predict(image, *cached_model())
            except Exception:
                st.error("CLIP could not process the image. Check the model download and dependencies.")
                st.caption("Try again in a moment.")
                st.stop()
        st.caption("BEST MATCH")
        st.header(ranked[0][0].title())
        for label, score in ranked:
            st.write(f"{label.title()}  ·  {score:.1%}")
            st.progress(float(score))
        st.caption("Scores are relative to these three prompts. A high score can still be wrong.")
with st.expander("How it works and where it struggles"):
    st.write("CLIP compares the image with three descriptions. The highest score determines the label. The model weights stay frozen.")
    st.write("Exploratory evaluation · 21 of 32 correct · Macro F1 0.6611. Four of the 13 combatants were labeled civilian. A character’s role can be hard to infer from clothing alone.")
    for label, prompt in PROMPTS.items():
        st.markdown(f"**{label.title()}** — {prompt}")
