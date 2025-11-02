
import os
import openai
import asyncio
from typing import AsyncGenerator

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

class LLMEngine:
    def __init__(self):
        pass

    def generate(self, prompt: str, model: str = "gpt-3.5-turbo", temperature: float = 0.7) -> str:
        """
        Non-streaming single response (fallback)
        """
        if not OPENAI_API_KEY:
            # simple echo fallback
            return "OPENAI_API_KEY not set. Prompt received: " + prompt[:500]
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role":"system","content":""},{"role":"user","content":prompt}],
            temperature=temperature,
            max_tokens=512,
            n=1
        )
        return resp["choices"][0]["message"]["content"]

    async def stream(self, prompt: str, model: str = "gpt-3.5-turbo", temperature: float = 0.7) -> AsyncGenerator[str, None]:
        """
        Async generator yielding partial text chunks.
        Uses OpenAI streaming if key present, otherwise yields chunks of prompt as fallback.
        """
        if not OPENAI_API_KEY:
            # fallback: yield prompt in small slices
            text = ("[no-openai-key] " + prompt)
            for i in range(0, len(text), 80):
                await asyncio.sleep(0.05)
                yield text[i:i+80]
            return

        # OpenAI streaming
        loop = asyncio.get_event_loop()
        def run():
            return openai.ChatCompletion.create(
                model=model,
                messages=[{"role":"system","content":""},{"role":"user","content":prompt}],
                temperature=temperature,
                stream=True,
                max_tokens=512
            )
        # call in thread to avoid blocking
        resp_iter = await loop.run_in_executor(None, run)
        # resp_iter is a generator
        for chunk in resp_iter:
            if "choices" in chunk and len(chunk["choices"])>0:
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content")
                if content:
                    yield content
