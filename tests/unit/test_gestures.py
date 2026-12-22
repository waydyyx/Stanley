"""Tests de la machine d'états des gestes : dwell, hystérésis, anti-rebond."""

from __future__ import annotations

from stanley.config import GestureSettings
from stanley.vision.features import HandFeatures
from stanley.vision.gestures import GestureEngine

DT = 33  # ms (~30 fps)


def feat_open(ratio: float = 1.10) -> HandFeatures:
    return HandFeatures(
        present=True, handedness="Right", confidence=0.97, hand_size=0.2,
        extended=[True, True, True, True, True], finger_count=4, thumb_extended=True,
        pinch_ratio=ratio, palm_facing=True, pointer=(0.4, 0.3),
    )


def feat_neutral(ratio: float = 0.33, fingers: int = 3) -> HandFeatures:
    ext = [True, fingers >= 1, fingers >= 2, fingers >= 3, fingers >= 4]
    return HandFeatures(
        present=True, handedness="Right", confidence=0.95, hand_size=0.2,
        extended=ext, finger_count=fingers, pinch_ratio=ratio, palm_facing=True,
        pointer=(0.45, 0.35),
    )


def feat_pinch(ratio: float = 0.15) -> HandFeatures:
    return HandFeatures(
        present=True, handedness="Right", confidence=0.96, hand_size=0.2,
        extended=[True, False, True, True, True], finger_count=3, thumb_extended=True,
        pinch_ratio=ratio, palm_facing=True, pointer=(0.42, 0.32),
    )


def feat_fist(ratio: float = 0.30) -> HandFeatures:
    return HandFeatures(
        present=True, handedness="Right", confidence=0.94, hand_size=0.2,
        extended=[False, False, False, False, False], finger_count=0,
        pinch_ratio=ratio, palm_facing=True, pointer=(0.5, 0.4),
    )


def run(engine: GestureEngine, feat, start_ts: int, frames: int) -> tuple[list[str], int]:
    events: list[str] = []
    ts = start_ts
    for _ in range(frames):
        events += [e.type for e in engine.update(feat, ts)]
        ts += DT
    return events, ts


def test_main_ouverte_declenche_apres_dwell():
    engine = GestureEngine(GestureSettings())
    events, ts = run(engine, feat_open(), 0, 30)
    assert events.count("OPEN_PALM_START") == 1
    # 30 frames = ~990 ms d'appui continu : un seul événement (anti-rebond)
    assert engine.snapshot.open_active is True
    assert engine.snapshot.pinch_active is False


def test_latence_de_declenchement_dans_la_fenetre():
    engine = GestureEngine(GestureSettings())
    start = 1000
    ts = start
    trigger_ts = None
    for _ in range(20):
        for e in engine.update(feat_open(), ts):
            if e.type == "OPEN_PALM_START":
                trigger_ts = e.ts
        ts += DT
    assert trigger_ts is not None
    latence = trigger_ts - start
    # Seuils validés : 150-250 ms
    assert 150 <= latence <= 260, f"latence main ouverte = {latence} ms"


def test_brief_flicker_ignore():
    engine = GestureEngine(GestureSettings())
    ts = 0
    # 3 frames ouvertes puis main neutre : pas assez pour confirmer
    for _ in range(3):
        assert "OPEN_PALM_START" not in [e.type for e in engine.update(feat_open(), ts)]
        ts += DT
    events, ts = run(engine, feat_neutral(), ts, 20)
    assert "OPEN_PALM_START" not in events
    assert engine.snapshot.open_active is False


def test_pincement_hysteresis_et_relachement():
    engine = GestureEngine(GestureSettings())
    # Zone morte (0.28 < ratio < 0.38) : rien ne se déclenche
    events, ts = run(engine, feat_neutral(0.33), 0, 20)
    assert [e for e in events if e != "HAND_PRESENT"] == []
    # Fermeture -> PINCH_START unique
    events, ts = run(engine, feat_pinch(0.15), ts, 30)
    assert events.count("PINCH_START") == 1
    assert "OPEN_PALM_START" not in events
    # Retour dans la zone morte : reste actif (hystérésis)
    events, ts = run(engine, feat_neutral(0.33), ts, 15)
    assert "PINCH_END" not in events
    assert engine.snapshot.pinch_active is True
    # Au-dessus du seuil de sortie -> PINCH_END
    events, ts = run(engine, feat_neutral(0.50), ts, 15)
    assert events.count("PINCH_END") == 1
    assert engine.snapshot.pinch_active is False


def test_pincement_ne_se_declenche_pas_sur_un_poing():
    engine = GestureEngine(GestureSettings())
    events, _ = run(engine, feat_fist(0.10), 0, 40)
    assert "PINCH_START" not in events
    assert events.count("FIST_START") == 1


def test_poing_non_confondu_avec_main_ouverte():
    engine = GestureEngine(GestureSettings())
    events, _ = run(engine, feat_fist(), 0, 30)
    assert "OPEN_PALM_START" not in events
    assert events.count("FIST_START") == 1


def test_main_perdue_emet_hand_lost_une_seule_fois():
    engine = GestureEngine(GestureSettings())
    events, ts = run(engine, feat_open(), 0, 5)
    assert "HAND_PRESENT" in events
    lost_events: list[str] = []
    for _ in range(80):  # ~2.6 s sans main
        lost_events += [e.type for e in engine.update(None, ts)]
        ts += DT
    assert lost_events.count("HAND_LOST") == 1
    assert engine.snapshot.pinch_active is False
    assert engine.snapshot.open_active is False


def test_paume_de_dos_ou_paume_non_orientee_refusee():
    cfg = GestureSettings(require_palm_facing=True)
    engine = GestureEngine(cfg)
    dos = feat_open()
    dos.palm_facing = False
    events, _ = run(engine, dos, 0, 30)
    assert "OPEN_PALM_START" not in events


def test_sans_exigence_orientation():
    engine = GestureEngine(GestureSettings(require_palm_facing=False))
    dos = feat_open()
    dos.palm_facing = False
    events, _ = run(engine, dos, 0, 30)
    assert events.count("OPEN_PALM_START") == 1
