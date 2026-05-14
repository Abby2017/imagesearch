import tempfile
import os
import json

from fastapi import FastAPI, UploadFile, File
from ppstruct import pipeline_v6, pipeline_v7

app = FastAPI(title="OCR 识别服务")


@app.post("/api/id-card")
async def id_card(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = pipeline_v6(tmp_path)
        return result
    finally:
        os.unlink(tmp_path)


@app.post("/api/contract")
async def contract(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        text = pipeline_v7(tmp_path)
        return {"text": text}
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
