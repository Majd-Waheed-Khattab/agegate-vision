import logging
import time
from typing import Tuple

import cv2
import numpy as np
import torch
from insightface.app import FaceAnalysis
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

from src.config import settings
from src.privacy import render_annotations
from src.schemas import AgeStatus, AnalysisResponse, FaceResult, PrivacyMode

logger = logging.getLogger(__name__)


class AgeGateDetector:
    """محرك كشف الوجوه وتقدير العمر والنوع باستخدام InsightFace و MiVOLO V2."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.face_app = None
        self.image_processor = None
        self.mivolo_model = None

    def load_models(self) -> None:
        """تحميل النماذج مرة واحدة عند بدء التشغيل."""
        if self.face_app is not None and self.mivolo_model is not None:
            return

        logger.info("Loading InsightFace (%s)...", settings.insightface_model)
        self.face_app = FaceAnalysis(
            name=settings.insightface_model,
            providers=[settings.execution_provider],
        )
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))

        logger.info(
            "Loading MiVOLO V2 from '%s' (local_files_only=%s)...",
            settings.mivolo_model_path,
            settings.local_files_only,
        )
        AutoConfig.from_pretrained(
            settings.mivolo_model_path,
            trust_remote_code=True,
            local_files_only=settings.local_files_only,
        )
        self.image_processor = AutoImageProcessor.from_pretrained(
            settings.mivolo_model_path,
            trust_remote_code=True,
            local_files_only=settings.local_files_only,
        )
        self.mivolo_model = AutoModelForImageClassification.from_pretrained(
            settings.mivolo_model_path,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            local_files_only=settings.local_files_only,
        )
        self.mivolo_model.to(self.device)
        self.mivolo_model.eval()
        logger.info("All models loaded successfully on %s.", self.device)

    @staticmethod
    def preprocess_image(
        image: np.ndarray, max_width: int = settings.max_image_width
    ) -> np.ndarray:
        """توحيد قنوات الصورة وتقليص عرضها إذا تجاوز الحد المسموح."""
        if image is None or image.size == 0:
            raise ValueError("Input image is empty or unreadable.")

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        h, w = image.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            image = cv2.resize(
                image, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA
            )

        return image

    @staticmethod
    def classify_age(
        age: int,
        age_limit: int = settings.age_limit,
        borderline_buffer: int = settings.borderline_buffer,
    ) -> AgeStatus:
        """تصنيف العمر إلى قاصر، حالة حدية للمراجعة، أو بالغ."""
        if age < age_limit:
            return AgeStatus.MINOR
        if age <= age_limit + borderline_buffer:
            return AgeStatus.CHECK
        return AgeStatus.ADULT

    @staticmethod
    def _extract_crops(
        image: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """استخراج قصاصة الوجه وقصاصة تقريبية للجزء العلوي من الجسم بصيغة RGB."""
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        face_crop = image[y1:y2, x1:x2]

        # توسيع الإطار لتقدير قصاصة الجسم (يساعد MiVOLO على رفع الدقة)
        fw, fh = x2 - x1, y2 - y1
        bx1 = max(0, int(x1 - fw * 0.8))
        by1 = max(0, int(y1 - fh * 0.2))
        bx2 = min(w, int(x2 + fw * 0.8))
        by2 = min(h, int(y2 + fh * 3.0))
        body_crop = image[by1:by2, bx1:bx2]

        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        body_rgb = cv2.cvtColor(body_crop, cv2.COLOR_BGR2RGB)
        return face_rgb, body_rgb

    def analyze(
        self,
        image: np.ndarray,
        age_limit: int = settings.age_limit,
        privacy_mode: PrivacyMode = PrivacyMode.MINORS_ONLY,
    ) -> Tuple[np.ndarray, AnalysisResponse]:
        """تشغيل خط التحليل الكامل وإرجاع الصورة المعدّلة + التقرير المنظم."""
        self.load_models()
        start_time = time.perf_counter()

        processed = self.preprocess_image(image)
        detected_faces = self.face_app.get(processed)

        results: list[FaceResult] = []
        for det in detected_faces:
            bbox = tuple(int(v) for v in det.bbox)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue

            face_rgb, body_rgb = self._extract_crops(processed, bbox)
            faces_input = self.image_processor(images=[face_rgb])["pixel_values"].to(
                dtype=self.mivolo_model.dtype, device=self.device
            )
            body_input = self.image_processor(images=[body_rgb])["pixel_values"].to(
                dtype=self.mivolo_model.dtype, device=self.device
            )

            with torch.no_grad():
                output = self.mivolo_model(
                    faces_input=faces_input, body_input=body_input
                )

            estimated_age = int(round(output.age_output[0].item()))
            gender_idx = output.gender_class_idx[0].item()
            gender_label = self.mivolo_model.config.gender_id2label[
                gender_idx
            ].capitalize()
            status = self.classify_age(estimated_age, age_limit=age_limit)

            results.append(
                FaceResult(
                    bbox=bbox,
                    estimated_age=estimated_age,
                    gender=gender_label,
                    status=status,
                    det_score=round(float(det.det_score), 4),
                )
            )

        annotated = render_annotations(processed, results, privacy_mode=privacy_mode)
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        response = AnalysisResponse(
            total_faces=len(results),
            minors_count=sum(1 for r in results if r.status == AgeStatus.MINOR),
            check_count=sum(1 for r in results if r.status == AgeStatus.CHECK),
            adults_count=sum(1 for r in results if r.status == AgeStatus.ADULT),
            latency_ms=latency_ms,
            privacy_mode=privacy_mode,
            faces=results,
        )
        return annotated, response
