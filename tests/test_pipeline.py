import numpy as np
import pytest
from pydantic import ValidationError

from src.privacy import render_annotations
from src.schemas import AgeStatus, AnalysisResponse, FaceResult, PrivacyMode
from src.storage import StorageManager


def _make_textured_image() -> np.ndarray:
    """إنشاء صورة عشوائية بنقوش لضمان ظهور أثر التغبيش عند الاختبار."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(300, 300, 3), dtype=np.uint8)


def _sample_faces() -> list[FaceResult]:
    return [
        FaceResult(
            bbox=(20, 50, 120, 150),
            estimated_age=14,
            gender="Female",
            status=AgeStatus.MINOR,
            det_score=0.95,
        ),
        FaceResult(
            bbox=(160, 50, 260, 150),
            estimated_age=28,
            gender="Male",
            status=AgeStatus.ADULT,
            det_score=0.98,
        ),
    ]


def test_privacy_minors_only_blurs_only_minors():
    img = _make_textured_image()
    faces = _sample_faces()

    result = render_annotations(img, faces, privacy_mode=PrivacyMode.MINORS_ONLY)

    # المنطقة الداخلية لوجه القاصر يجب أن تتغير (بسبب التغبيش)
    minor_orig = img[60:140, 30:110]
    minor_out = result[60:140, 30:110]
    assert not np.array_equal(minor_orig, minor_out)

    # المنطقة الداخلية لوجه البالغ يجب أن تبقى كما هي بدون تغبيش
    adult_orig = img[60:140, 170:250]
    adult_out = result[60:140, 170:250]
    assert np.array_equal(adult_orig, adult_out)


def test_privacy_all_faces_blurs_everyone():
    img = _make_textured_image()
    faces = _sample_faces()

    result = render_annotations(img, faces, privacy_mode=PrivacyMode.ALL_FACES)

    assert not np.array_equal(img[60:140, 30:110], result[60:140, 30:110])
    assert not np.array_equal(img[60:140, 170:250], result[60:140, 170:250])


def test_schema_rejects_invalid_confidence():
    with pytest.raises(ValidationError):
        FaceResult(
            bbox=(0, 0, 50, 50),
            estimated_age=20,
            gender="Male",
            status=AgeStatus.CHECK,
            det_score=1.5,  # قيمة غير صالحة (أكبر من 1.0)
        )


def test_storage_logging_and_summary(tmp_path):
    db_file = tmp_path / "test_agegate.db"
    storage = StorageManager(db_path=str(db_file))

    response = AnalysisResponse(
        total_faces=2,
        minors_count=1,
        check_count=0,
        adults_count=1,
        latency_ms=125.5,
        privacy_mode=PrivacyMode.MINORS_ONLY,
        faces=_sample_faces(),
    )

    row_id = storage.log_analysis("sample.jpg", response)
    assert row_id == 1

    logs = storage.get_recent_logs(limit=5)
    assert len(logs) == 1
    assert logs[0]["source_name"] == "sample.jpg"
    assert logs[0]["minors_count"] == 1

    stats = storage.get_summary_stats()
    assert stats["total_requests"] == 1
    assert stats["total_faces"] == 2
    assert stats["total_minors"] == 1
    assert stats["avg_latency_ms"] == 125.5
