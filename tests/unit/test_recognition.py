import numpy as np

import pytest

from stanley.vision.recognition import (
    FaceIdentityStore,
    FaceRecognitionService,
    FaceTracker,
    analyze_faces,
    descriptor_similarity,
    extract_descriptor,
)
from stanley.vision.faces import FaceDetection


def _make_frame():
    # Frame avec variation (dégradé) pour que le descripteur ait une norme > 0.
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :, 0] = np.tile(np.linspace(0, 255, 160, dtype=np.uint8), (120, 1))
    frame[:, :, 1] = np.tile(np.linspace(255, 0, 120, dtype=np.uint8).reshape(-1, 1), (1, 160))
    return frame


def test_descriptor_dimension():
    det = FaceDetection(cx=0.5, cy=0.5, width=0.2, height=0.2, score=0.9)
    desc = extract_descriptor(_make_frame(), det)
    assert desc is not None
    from stanley.vision.recognition import DESC_DIM
    assert desc.shape[0] == DESC_DIM


def test_descriptor_similarity_self():
    det = FaceDetection(cx=0.5, cy=0.5, width=0.2, height=0.2, score=0.9)
    d1 = extract_descriptor(_make_frame(), det)
    d2 = extract_descriptor(_make_frame(), det)
    assert descriptor_similarity(d1, d2) > 0.9


def test_tracker_basic():
    tr = FaceTracker()
    out = tr.update([{"cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}])
    assert len(out) == 1
    assert out[0]["track_id"] == 1
    out2 = tr.update([{"cx": 0.51, "cy": 0.51, "width": 0.2, "height": 0.2}])
    assert out2[0]["track_id"] == 1
    out3 = tr.update([
        {"cx": 0.51, "cy": 0.51, "width": 0.2, "height": 0.2},
        {"cx": 0.9, "cy": 0.9, "width": 0.2, "height": 0.2},
    ])
    ids = {o["track_id"] for o in out3}
    assert 1 in ids and 2 in ids


def test_face_store_enroll_identify(tmp_path):
    db = tmp_path / "faces.db"
    store = FaceIdentityStore(db)
    svc = FaceRecognitionService(store)
    det = FaceDetection(cx=0.5, cy=0.5, width=0.2, height=0.2, score=0.9)
    frame = _make_frame()
    d = extract_descriptor(frame, det)
    assert d is not None
    r = svc.enroll("alice", [d, d, d])
    assert r["ok"]
    ident = svc.identify(frame, det)
    assert ident["known"] is True
    assert ident["name"] == "alice"
    st = svc.status()
    assert st["profile_count"] == 1
    assert store.delete_profile("alice") is True
    ident2 = svc.identify(frame, det)
    assert ident2["known"] is False


def test_analyze_faces_with_tracker():
    frame = _make_frame()
    dets = [FaceDetection(cx=0.5, cy=0.5, width=0.2, height=0.2, score=0.9)]
    out = analyze_faces(frame, dets, None, FaceTracker())
    assert len(out) == 1
    assert out[0]["track_id"] == 1
    assert out[0]["known"] is False
