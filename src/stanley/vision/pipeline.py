"""Pipeline vision temps réel : caméra → landmarks → features → gestes → événements.

Tourne dans un thread dédié. Publie sur le bus :
- ``gesture_event`` : événements stables (OPEN_PALM_START, PINCH_START, ...)
- ``vision_state``  : instantané de diagnostic (~12 Hz)
- ``vision_status`` : changement d'état du module (starting/running/error/stopped)
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from ..bus import EventBus
from ..config import Settings
from .capture import CameraCapture
from .features import HandFeatures, extract_features, select_primary
from .gestures import GestureEngine, GestureEvent, GestureSnapshot
from .landmarks import HandLandmarkerWrapper
from .overlay import annotate_frame, encode_jpeg


class VisionPipeline:
    def __init__(
        self,
        settings_provider: Callable[[], Settings],
        bus: EventBus,
        logger: logging.Logger,
        on_gesture: Callable[[GestureEvent], object] | None = None,
        publish_interval_s: float = 1.0 / 12.0,
    ) -> None:
        self._settings_provider = settings_provider
        self._bus = bus
        self._logger = logger.getChild("vision")
        self._on_gesture = on_gesture
        self._publish_interval_s = publish_interval_s

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._preview_jpeg: bytes | None = None
        self._snapshot: dict = {}
        self._status: dict = {
            "status": "stopped",
            "error": None,
            "backend": None,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "inference_ms": 0.0,
            "latency_ms": 0.0,
            "frames": 0,
        }

    # ------------------------------------------------------------------ API
    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run, name="stanley-vision", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=3.0)

    def restart(self) -> None:
        self.stop()
        self.start()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def get_status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def get_snapshot(self) -> dict:
        with self._lock:
            return dict(self._snapshot)

    def get_preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._preview_jpeg

    # ------------------------------------------------------------- interne
    def _set_status(self, **changes: object) -> None:
        with self._lock:
            self._status.update(changes)
            payload = dict(self._status)
        self._bus.publish({"type": "vision_status", **payload})

    def _run(self) -> None:
        settings = self._settings_provider()
        vs, gs = settings.vision, settings.gestures
        cap = CameraCapture(vs)
        landmarker: HandLandmarkerWrapper | None = None
        try:
            self._set_status(status="starting", error=None, fps=0.0, backend=None, frames=0)
            if not cap.open():
                self._set_status(
                    status="error",
                    error=f"Caméra inaccessible (index {vs.camera_index}). Vérifie qu'aucune autre application ne l'utilise.",
                )
                self._logger.error("Caméra inaccessible (index %s)", vs.camera_index)
                return
            self._set_status(
                status="running",
                backend=cap.backend_name,
                width=cap.actual_width,
                height=cap.actual_height,
            )
            self._logger.info(
                "Caméra ouverte (%s, %dx%d)", cap.backend_name, cap.actual_width, cap.actual_height
            )
            landmarker = HandLandmarkerWrapper(vs)
            engine = GestureEngine(gs)

            t_start = time.perf_counter()
            last_loop = t_start
            fps = 0.0
            frames = 0
            last_publish = 0.0
            had_hand = False
            primary_label: str | None = None

            while not self._stop_event.is_set():
                frame = cap.read()
                t_frame = time.perf_counter()
                if frame is None:
                    time.sleep(0.01)
                    continue
                ts_ms = int((t_frame - t_start) * 1000)
                obs_list = landmarker.detect_all(frame, ts_ms)
                hands: list[HandFeatures] = [
                    extract_features(
                        o.landmarks,
                        o.label,
                        o.score,
                        flip_handedness_label=gs.flip_handedness_label,
                    )
                    for o in obs_list
                ]
                primary_idx = select_primary(hands, primary_label)
                features: HandFeatures | None = hands[primary_idx] if primary_idx >= 0 else None
                if features is not None:
                    primary_label = features.handedness
                    if not had_hand:
                        had_hand = True
                        self._logger.info(
                            "Main détectée (%s, conf %.2f)%s",
                            features.handedness,
                            features.confidence,
                            f" +{len(hands) - 1} autre(s)" if len(hands) > 1 else "",
                        )
                else:
                    primary_label = None
                    if had_hand:
                        had_hand = False

                events = engine.update(features, ts_ms)
                t_done = time.perf_counter()
                inference_ms = (t_done - t_frame) * 1000.0

                dt = t_done - last_loop
                last_loop = t_done
                if dt > 0:
                    inst_fps = 1.0 / dt
                    fps = inst_fps if fps == 0 else fps * 0.9 + inst_fps * 0.1
                frames += 1

                snap: GestureSnapshot = engine.snapshot
                snap_dict = snap.to_dict()
                snap_dict.update(
                    {
                        "fps": round(fps, 1),
                        "inference_ms": round(inference_ms, 1),
                        "pinch_enter": gs.pinch_enter_ratio,
                        "pinch_exit": gs.pinch_exit_ratio,
                        "camera": f"{cap.backend_name}",
                        "hand_count": len(hands),
                        "primary_index": primary_idx,
                        "hands": [
                            {
                                "handedness": h.handedness,
                                "confidence": round(h.confidence, 3),
                                "pointer": [round(h.pointer[0], 4), round(h.pointer[1], 4)],
                                "pinch_ratio": h.pinch_ratio,
                                "finger_count": h.finger_count,
                                "palm_facing": h.palm_facing,
                                "hand_size": h.hand_size,
                                "thumb_extended": h.thumb_extended,
                            }
                            for h in hands
                        ],
                    }
                )

                # Événements (immédiats)
                for ev in events:
                    self._bus.publish(
                        {
                            "type": "gesture_event",
                            "event": ev.type,
                            "gesture": ev.gesture,
                            "data": ev.data,
                            "ts": ev.ts,
                        }
                    )
                    if self._on_gesture is not None:
                        try:
                            self._on_gesture(ev)
                        except Exception:
                            self._logger.exception("Erreur dans le contrôleur de gestes")

                # Instantané périodique + aperçu diagnostic
                now = time.perf_counter()
                if now - last_publish >= self._publish_interval_s:
                    last_publish = now
                    snap_dict["latency_ms"] = round((time.perf_counter() - t_frame) * 1000.0, 1)
                    with self._lock:
                        self._snapshot = snap_dict
                        self._status.update(
                            fps=round(fps, 1),
                            inference_ms=round(inference_ms, 1),
                            latency_ms=snap_dict["latency_ms"],
                            frames=frames,
                        )
                    self._bus.publish({"type": "vision_state", **snap_dict})

                if vs.preview_enabled:
                    annotated = annotate_frame(
                        frame,
                        [o.landmarks for o in obs_list],
                        snap_dict,
                        mirror=vs.mirror_preview,
                    )
                    jpeg = encode_jpeg(annotated)
                    with self._lock:
                        self._preview_jpeg = jpeg
        except Exception as exc:  # pragma: no cover - garde-fou runtime
            self._logger.exception("Erreur du pipeline vision")
            self._set_status(status="error", error=str(exc))
        finally:
            if landmarker is not None:
                landmarker.close()
            cap.close()
            with self._lock:
                self._preview_jpeg = None
            self._set_status(status="stopped")
            self._logger.info("Pipeline vision arrêté")
