import streamlit as st

from bot import reply, train

st.set_page_config(page_title="Future Support AI", page_icon="🤖")
model = st.cache_resource(train)()

st.title("Future Support AI")
st.caption("Demo customer support chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("FAQs")
    faqs = ["How do I reset my password?", "How long does shipping take?", "What is your return policy?"]
    clicked = next((q for q in faqs if st.button(q)), None)
    if st.button("Clear chat"):
        st.session_state.messages = []

prompt = st.chat_input("How can we help you?") or clicked
if prompt:
    st.session_state.messages.append(("user", prompt))
    st.session_state.messages.append(("assistant", reply(model, prompt)))

for role, text in st.session_state.messages:
    with st.chat_message(role):
        st.write(text)
