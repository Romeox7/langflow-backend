from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from my_flow import run_agent
import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("LANGFLOW_API_KEY")
if not API_KEY:
    raise ValueError("Please set LANGFLOW_API_KEY in .env")

app = FastAPI(title="Watson Agent API")

class ChatRequest(BaseModel):
    input_value: str

@app.post("/api/v1/run/{flow_id}")
async def run_flow(flow_id: str, chat_request: ChatRequest):
    try:
        output = run_agent(chat_request.input_value)
        return {
            "session_id": flow_id,
            "outputs": [
                {
                    "outputs": [
                        {"results": {"message": {"data": {"text": output}}}}
                    ]
                }
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/upload/{flow_id}")
async def upload_file(flow_id: str, file: UploadFile = File(...), question: str = ""):
    try:
        content = await file.read()
        output = run_agent(content.decode(), question)
        return {
            "session_id": flow_id,
            "outputs": [
                {
                    "outputs": [
                        {"results": {"message": {"data": {"text": output}}}}
                    ]
                }
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
