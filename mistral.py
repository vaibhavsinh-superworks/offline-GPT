import streamlit as st
import requests
import json

OLLAMA_URL = "http://localhost:11434/api/generate"

def stream_gpt(prompt: str):
    """
    Stream response from local Ollama server running on GPU.
    """
    payload = {
        "model": "gpt-oss:20b",  
        "prompt": prompt,
        "stream": True
    }
    try:
        with requests.post(OLLAMA_URL, json=payload, stream=True) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    if "response" in data:
                        yield data["response"]
    except Exception as e:
        yield f"Error connecting to Ollama: {e}"


st.set_page_config(page_title="gpt-oss:20b Chat (Ollama GPU)", page_icon="🤖", layout="centered")

st.title("gpt-oss:20b Chat (Offline with Ollama GPU)")
st.markdown("Running **gpt-oss:20b** locally on your GPU with streaming.")


if "history" not in st.session_state:
    st.session_state.history = []

user_prompt = st.text_area("Enter your prompt:", height=100)

if st.button("Send"):
    if user_prompt.strip():
        st.session_state.history.append(("You", user_prompt))

        bot_reply = ""
        response_placeholder = st.empty()

        for chunk in stream_gpt(user_prompt):
            bot_reply += chunk
            response_placeholder.markdown(f"**gpt-oss:20b:** {bot_reply}")

        st.session_state.history.append(("gpt-oss:20b", bot_reply))


st.markdown("### Chat History")
for role, text in st.session_state.history:
    if role == "You":
        st.markdown(f"**{role}:** {text}")
    else:
        st.markdown(f"**{role}:** {text}")