import os
from typing import Dict

import gradio as gr
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from textblob import TextBlob
from deep_translator import GoogleTranslator


def analyze(text: str) -> Dict[str, object]:
    if not text or not text.strip():
        return {"label": "neutral", "score": 0.0}

    # Translate TR -> EN and compute sentiment using TextBlob (polarity in [-1,1])
    try:
        eng_text = GoogleTranslator(source="tr", target="en").translate(text)
    except Exception as e:
        return {"label": "error", "score": 0.0, "error": f"translation_failed: {e}"}

    blob = TextBlob(eng_text)
    polarity = float(blob.sentiment.polarity)

    if polarity > 0:
        label = "positive"
    elif polarity < 0:
        label = "negative"
    else:
        label = "neutral"

    # map polarity [-1,1] -> [0,1] magnitude
    score = abs(polarity)
    return {"label": label, "score": round(score, 4)}


demo = gr.Interface(
    fn=analyze,
    inputs=gr.Textbox(label="Message"),
    outputs=[gr.JSON(label="Sentiment")],
    title="Türkçe Metin Duygu Analizi",
    description="Google Translate (tr->en) + TextBlob polarity ile duygu analizi.",
)


# FastAPI app to provide a simple REST endpoint for programmatic calls
api = FastAPI(title="AI Sentiment API")
api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class AnalyzeRequest(BaseModel):
    text: str


@api.post("/analyze")
def analyze_endpoint(req: AnalyzeRequest):
    return analyze(req.text)


if __name__ == "__main__":
    # Mount Gradio into FastAPI when running locally; in Spaces, set SDK to Gradio and it will serve the demo UI
    try:
        import uvicorn
        from fastapi.middleware.wsgi import WSGIMiddleware
        # Mount gradio to /ui
        api.mount("/", demo.app)
        uvicorn.run(api, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
    except Exception:
        demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))


