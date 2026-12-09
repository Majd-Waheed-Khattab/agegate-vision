import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from src.config import settings
from src.detector import AgeGateDetector
from src.schemas import AnalysisResponse, PrivacyMode
from src.storage import StorageManager

app = FastAPI(
    title="AgeGate Vision API",
    description="Privacy-First Age & Gender Estimation API powered by InsightFace & MiVOLO V2.",
    version="1.0.0",
)

detector = AgeGateDetector()
storage = StorageManager()


async def _decode_uploaded_image(file: UploadFile) -> np.ndarray:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise HTTPException(
            status_code=400, detail="Invalid or unsupported image format."
        )
    return image


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "model": settings.mivolo_model_path}


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_image_json(
    file: UploadFile = File(...),
    age_limit: int = Query(default=settings.age_limit, ge=1, le=100),
    privacy_mode: PrivacyMode = Query(default=PrivacyMode.MINORS_ONLY),
) -> AnalysisResponse:
    """تحليل الصورة وإرجاع النتائج بصيغة JSON منظمة."""
    image = await _decode_uploaded_image(file)
    _, response = detector.analyze(
        image, age_limit=age_limit, privacy_mode=privacy_mode
    )
    storage.log_analysis(file.filename or "uploaded_image", response)
    return response


@app.post("/analyze/image")
async def analyze_image_annotated(
    file: UploadFile = File(...),
    age_limit: int = Query(default=settings.age_limit, ge=1, le=100),
    privacy_mode: PrivacyMode = Query(default=PrivacyMode.MINORS_ONLY),
) -> Response:
    """تحليل الصورة وإرجاع الصورة المعدّلة مع التغبيش والإطارات بصيغة JPEG."""
    image = await _decode_uploaded_image(file)
    annotated, response = detector.analyze(
        image, age_limit=age_limit, privacy_mode=privacy_mode
    )
    storage.log_analysis(file.filename or "uploaded_image", response)

    success, encoded = cv2.imencode(".jpg", annotated)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode output image.")

    return Response(content=encoded.tobytes(), media_type="image/jpeg")


@app.get("/logs")
def get_logs(limit: int = Query(default=20, ge=1, le=100)) -> dict:
    """عرض أحدث سجلات التحليل وملخص الإحصائيات."""
    return {
        "summary": storage.get_summary_stats(),
        "recent_logs": storage.get_recent_logs(limit=limit),
    }
