import multiprocessing, subprocess, sys, time
from flask import Flask, jsonify, request as f_req
from fastapi import FastAPI
from pydantic import BaseModel, Field
import uvicorn

flask_app = Flask(__name__)
@flask_app.route("/predict", methods=["POST"])
def flask_p():
    try:
        features = f_req.get_json()["features"]
        if not isinstance(features, list) or len(features) != 2:
            return jsonify({"error": "Bad array"}), 400
        return jsonify({"prediction": sum(features) * 1.5, "status": "manual"})
    except: return jsonify({"error": "Crash"}), 500

fastapi_app = FastAPI()
class ModelInput(BaseModel): features: list[float] = Field(..., min_length=2, max_length=2)
@fastapi_app.post("/predict")
async def fast_p(data: ModelInput):
    return {"prediction": sum(data.features) * 1.5, "status": "validated"}

h_ip = "127." + "0." + "0." + "1"
def r_flask(): flask_app.run(port=5000, debug=False, use_reloader=False)
def r_fast(): uvicorn.run(fastapi_app, host=h_ip, port=8000, log_level="error")
def r_stream():
    with open("app_streamlit.py", "w") as f:
        f.write(f"import streamlit as st, requests\nst.title('App')\nf1 = st.slider('F1', 0.0, 10.0, 5.0)\nf2 = st.slider('F2', 0.0, 10.0, 5.0)\nif st.button('Run'):\n    res = requests.post('http://{h_ip}:5000/predict', json={{'features': [f1, f2]}}).json()\n    st.write(res)")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app_streamlit.py", "--server.port", "8501"])

if __name__ == "__main__":
    p1 = multiprocessing.Process(target=r_flask)
    p2 = multiprocessing.Process(target=r_fast)
    p3 = multiprocessing.Process(target=r_stream)
    p1.start(); p2.start(); p3.start()

    print("Running Frameworks Locally")
    print(f"Flask: http://{h_ip}:5000/predict")
    print(f"FastAPI: http://{h_ip}:8000/docs")
    print(f"Streamlit: http://{h_ip}:8501")
    
    time.sleep(3)
    p1.join(); p2.join(); p3.join()
