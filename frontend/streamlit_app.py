import streamlit as st
import json
import requests
import websocket

BACKEND_WS = "ws://localhost:8000/ws/chat"
BACKEND_HTTP = "http://localhost:8000"

st.set_page_config(page_title="Cerebro - Demo", layout="wide")
st.title("Cerebro — Real-time AI Assistant (Demo)")

user_id = st.text_input("User ID", value="pavitra")

col1, col2 = st.columns([3,1])
with col1:
    chat_placeholder = st.container()
    message = st.text_input("Your message:")
    if st.button("Send"):
        ws = websocket.create_connection(BACKEND_WS)
        req = {"user_id": user_id, "message": message, "stream": True}
        ws.send(json.dumps(req))
        with chat_placeholder:
            st.info("Assistant:")
            partial = ""
            while True:
                raw = ws.recv()
                payload = json.loads(raw)
                if payload.get("type") == "partial":
                    partial += payload["text"]
                    st.write(partial)
                elif payload.get("type") == "done":
                    st.success("Done")
                    break
        ws.close()

with col2:
    st.write("Upload doc (text)")
    uploaded = st.file_uploader("Choose a text file", type=["txt"])
    if uploaded:
        text = uploaded.getvalue().decode()
        resp = requests.post(f"{BACKEND_HTTP}/ingest", json={"user_id": user_id, "doc_name": uploaded.name, "text": text})
        st.write(resp.json())
