"""Customer Feedback Analyzer - Streamlit UI.   Run:  streamlit run app.py"""
import streamlit as st
from src.config import CHANNELS, CUSTOMER_TYPES
from src.predict import analyze, load_models

st.set_page_config(page_title="Customer Feedback Analyzer", page_icon="💬", layout="centered")

EXAMPLES = {
    "Delivery problem": "The product arrived two days late and the package was badly damaged. I also had difficulty getting support to respond.",
    "Happy customer": "Everything worked out well in the end. The billing team resolved the charge issue without any trouble.",
    "Technical issue": "The app keeps crashing and troubleshooting did not help. I am very disappointed with this experience.",
}
COLORS = {"Positive": "#1b8a5a", "Neutral": "#8a7a1b", "Negative": "#c0392b", "Low": "#1b8a5a", "Medium": "#b9770e", "High": "#c0392b"}


@st.cache_resource
def _models():
    return load_models()


def badge(label, value, conf=None):
    c = COLORS.get(value, "#2c3e50")
    sub = f"<div style='font-size:.8rem;opacity:.7'>confidence {conf:.0%}</div>" if conf is not None else ""
    st.markdown(f"<div style='border-left:6px solid {c};padding:.4rem .8rem;margin:.3rem 0;background:rgba(127,127,127,.08);border-radius:4px'>"
                f"<div style='font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;opacity:.7'>{label}</div>"
                f"<div style='font-size:1.4rem;font-weight:700;color:{c}'>{value}</div>{sub}</div>", unsafe_allow_html=True)


st.title("💬 Customer Feedback Analyzer")
st.caption("Enter a customer review or complaint to get its sentiment, complaint type and priority.")

if "text" not in st.session_state:
    st.session_state.text = ""
cols = st.columns(len(EXAMPLES))
for col, (name, txt) in zip(cols, EXAMPLES.items()):
    if col.button(name, use_container_width=True):
        st.session_state.text = txt

text = st.text_area("Enter customer feedback:", key="text", height=130, placeholder="The customer enters a review here...")

with st.expander("Optional customer details (used by the priority model)"):
    c1, c2 = st.columns(2)
    channel = c1.selectbox("Channel", CHANNELS)
    ctype = c2.selectbox("Customer type", CUSTOMER_TYPES, index=1)
    order_value = c1.number_input("Order value ($)", min_value=0.0, value=44.29, step=5.0)
    days = c2.number_input("Days as customer", min_value=0, value=339, step=10)

if st.button("ANALYZE", type="primary", use_container_width=True):
    try:
        r = analyze(text, channel, ctype, order_value, days)
    except ValueError as e:
        st.warning(str(e))
    else:
        st.subheader("Result")
        badge("Sentiment", r["sentiment"], r["sentiment_confidence"])
        badge("Complaint type", r["complaint_type"], r["complaint_confidence"])
        badge("Priority", r["priority"], r["priority_confidence"])
        if r["priority_confidence"] < 0.5:
            st.info("Priority confidence is low. In this dataset priority is only weakly predictable from the feedback "
                    "(about 48% accuracy for every model I tried), so treat it as a suggestion.")
        if "ann_priority" in r:
            st.caption(f"{r['ann_model']} priority prediction: **{r['ann_priority']}** ({r['ann_confidence']:.0%})")
        with st.expander("All class probabilities"):
            st.write({"Sentiment": r["sentiment_probs"], "Complaint type": r["complaint_probs"], "Priority": r["priority_probs"]})
