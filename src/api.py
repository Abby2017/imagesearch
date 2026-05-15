import tempfile
import os
import uuid
import time
import threading
import json
import re

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import httpx
from ppstruct import pipeline_v6, pipeline_v7

DIFY_API_URL = "https://aivr-dify.bytebroad.com.cn/v1/workflows/run"
DIFY_API_KEY = "app-EXw2k6BPuJcGb1ZXcz9ud13J"

app = FastAPI(title="OCR 识别服务")

# 内存任务存储: task_id -> {status, text, error, created_at}
tasks = {}

# TTL 过期时间（秒）
TASK_TTL = 300 * 60  # 300分钟


def _cleanup_expired_tasks():
    """后台守护线程，定期清理过期任务"""
    while True:
        time.sleep(120)
        now = time.time()
        expired = [tid for tid, t in tasks.items() if now - t["created_at"] > TASK_TTL]
        for tid in expired:
            del tasks[tid]


threading.Thread(target=_cleanup_expired_tasks, daemon=True).start()


@app.post("/api/id-card")
async def id_card(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = pipeline_v6(tmp_path)
        return {"code": 0, "msg": "识别成功", "data": result}
    except Exception as e:
        return {"code": -1, "msg": str(e), "data": None}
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
        outputs = _call_dify_workflow(text)
        data = _parse_dify_output(outputs)
        return {"code": 0, "msg": "识别成功", "data": data}
    except Exception as e:
        return {"code": -1, "msg": str(e), "data": None}
    finally:
        os.unlink(tmp_path)


def _call_dify_workflow(ocr_text: str) -> dict:
    """将 OCR 文本发送到 Dify 工作流，返回工作流 outputs"""
    headers = {
        "Authorization": f"Bearer {DIFY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": {"ocrStr": ocr_text},
        "response_mode": "blocking",
        "user": "ocr-api",
    }
    with httpx.Client(timeout=120) as client:
        resp = client.post(DIFY_API_URL, json=payload, headers=headers)
        resp.raise_for_status()
        result = resp.json()
    return result["data"]["outputs"]


def _parse_dify_output(outputs: dict) -> dict:
    """从 Dify 工作流 outputs 中提取 JSON 数据对象"""
    text = outputs.get("text", "")
    m = re.search(r"```json\s*\n(.*?)\n\s*```", text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    # 兜底：尝试直接解析整个 text
    return json.loads(text)


def _run_contract(task_id, file_path):
    try:
        text = pipeline_v7(file_path)
        outputs = _call_dify_workflow(text)
        data = _parse_dify_output(outputs)
        tasks[task_id].update({"status": "done", "text": data})
    except Exception as e:
        tasks[task_id].update({"status": "error", "error": str(e)})
    finally:
        os.unlink(file_path)


@app.post("/api/contract/async")
async def contract_async(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    task_id = str(uuid.uuid4())
    tasks[task_id] = {"status": "processing", "created_at": time.time()}
    thread = threading.Thread(target=_run_contract, args=(task_id, tmp_path))
    thread.start()
    return {"code": 0, "msg": "任务已提交", "data": {"task_id": task_id}}


@app.get("/api/contract/async/{task_id}")
async def contract_result(task_id: str):
    if task_id not in tasks:
        return {"code": -1, "msg": "任务未开始，请重试", "data": None}
    task = tasks[task_id]
    if task["status"] == "done":
        return {"code": 0, "msg": "识别成功", "data": task["text"]}
    if task["status"] == "error":
        return {"code": -1, "msg": task["error"], "data": None}
    return {"code": -1, "msg": "任务识别中，请重试", "data": None}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
