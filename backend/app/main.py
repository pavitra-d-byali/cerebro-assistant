
import os
import json
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from .config import settings
from .llm_engine import LLMEngine
from .rag import ingest_document, retrieve_context
import tempfile
from typing import Optional

app = FastAPI(title="Cerebro Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = LLMEngine()

class IngestForm(BaseModel):
    user_id: str
    doc_name: Optional[str] = "doc"
    text: Optional[str] = None

@app.get("/health")
async def health():
    return {"status":"ok"}

@app.post("/ingest")
async def ingest(user_id: str = Form(...), doc_name: str = Form(...), text: Optional[str] = Form(None), file: Optional[UploadFile] = File(None)):
    """
    Accepts either text via form field or a file upload (pdf).
    """
    if file is not None:
        # read file bytes
        contents = await file.read()
        # save to temp and let rag handle extraction
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        # RAG ingestion should detect pdf by filename
        ingest_document(user_id, doc_name, None, file_path=tmp_path)
    else:
        if not text:
            raise HTTPException(status_code=400, detail="text or file required")
        ingest_document(user_id, doc_name, text)
    return {"status":"ingested"}

@app.websocket("/ws/chat")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            try:
                payload = json.loads(data)
            except Exception:
                await websocket.send_json({"type":"error","detail":"invalid json"})
                continue
            user_id = payload.get("user_id")
            message = payload.get("message")
            stream = payload.get("stream", True)
            temperature = float(payload.get("temperature", settings.DEFAULT_TEMPERATURE))
            model = payload.get("model", settings.DEFAULT_MODEL)
            persona = payload.get("persona", "default")
            if not user_id or not message:
                await websocket.send_json({"type":"error","detail":"user_id and message required"})
                continue

            # Retrieve context
            context = retrieve_context(user_id, message, top_k=settings.DEFAULT_TOP_K)
            system_prompt = settings.SYSTEM_PROMPT or "You are a helpful assistant. Use retrieved facts where relevant. Return sources when possible."
            prompt = f"{system_prompt}\nRetrieved context:\n{context}\nUser: {message}\nAssistant:"

            if stream:
                # stream chunks from llm
                try:
                    async for chunk in llm.stream(prompt, model=model, temperature=temperature):
                        await websocket.send_json({"type":"partial", "text": chunk})
                    await websocket.send_json({"type":"done"})
                except Exception as e:
                    await websocket.send_json({"type":"error","detail": str(e)})
            else:
                resp = llm.generate(prompt, model=model, temperature=temperature)
                await websocket.send_json({"type":"response", "text": resp})
    except WebSocketDisconnect:
        return
