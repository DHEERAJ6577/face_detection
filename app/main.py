from fastapi import FastAPI, UploadFile, File, HTTPException
import numpy as np
import cv2
from insightface.app import FaceAnalysis

app = FastAPI()

model = FaceAnalysis()
model.prepare(ctx_id=-1)  # CPU only

def read_img(data):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid Image File")
    return img

@app.get("/")
def root():
    return {"message": "Face API Running"}

@app.post("/compare")
async def compare(file1: UploadFile = File(...), file2: UploadFile = File(...)):
    img1 = read_img(await file1.read())
    img2 = read_img(await file2.read())
    
    f1 = model.get(img1)
    f2 = model.get(img2)

    if not f1 or not f2:
        return {"error": "Face not found"}

    emb1 = f1[0].normed_embedding
    emb2 = f2[0].normed_embedding

    score = float(np.dot(emb1, emb2))
    return {"similarity_score": score}

    # if score > 0.6:
    #     return {"match": True, "similarity_score": score}
    # else: 
    #     return {"match": False, "similarity_score": score}
