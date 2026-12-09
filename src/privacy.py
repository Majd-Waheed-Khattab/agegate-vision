import cv2
import numpy as np
from typing import List

from src.schemas import AgeStatus, FaceResult, PrivacyMode

# ألوان BGR لـ OpenCV
STATUS_COLORS = {
    AgeStatus.MINOR: (0, 0, 255),  # أحمر
    AgeStatus.CHECK: (0, 215, 255),  # أصفر
    AgeStatus.ADULT: (0, 200, 0),  # أخضر
}


def blur_region(image: np.ndarray, bbox: tuple[int, int, int, int]) -> None:
    """تغبيش منطقة الوجه داخل الصورة مباشرة (in-place)."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return

    # حجم التغبيش يتناسب مع حجم الوجه ويجب أن يكون عدداً فردياً
    ksize = max(15, ((x2 - x1) // 3) | 1)
    image[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (ksize, ksize), 0)


def render_annotations(
    image: np.ndarray,
    faces: List[FaceResult],
    privacy_mode: PrivacyMode = PrivacyMode.MINORS_ONLY,
) -> np.ndarray:
    """تطبيق سياسة الخصوصية ورسم الإطارات وشريط الحالة على نسخة من الصورة."""
    annotated = image.copy()

    for face in faces:
        # 1. تطبيق التغبيش حسب وضع الخصوصية
        should_blur = privacy_mode == PrivacyMode.ALL_FACES or (
            privacy_mode == PrivacyMode.MINORS_ONLY and face.status == AgeStatus.MINOR
        )
        if should_blur:
            blur_region(annotated, face.bbox)

        # 2. رسم الإطار والنص
        x1, y1, x2, y2 = face.bbox
        color = STATUS_COLORS[face.status]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"{face.gender}, {face.estimated_age}y [{face.status.value}]"
        text_y = max(25, y1 - 10)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    # 3. رسم شريط الحالة العلوي
    minors_count = sum(1 for f in faces if f.status == AgeStatus.MINOR)
    bar_text = f"Faces: {len(faces)} | Under-Age Alerts: {minors_count} | Privacy: {privacy_mode.value}"
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (25, 25, 25), -1)
    cv2.putText(
        annotated,
        bar_text,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return annotated
