from pydantic import BaseModel
from typing import List, Optional

class ChatRequest(BaseModel):
    user_id: str
    message: str
    stream: bool = True

class ChatResponse(BaseModel):
    text: str
    sources: Optional[List[str]] = []
    metadata: Optional[dict] = {}

class IngestRequest(BaseModel):
    user_id: str
    doc_name: str
    text: str
