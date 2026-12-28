"""Serveur local Stanley : API REST + WebSocket + flux MJPEG diagnostic + UI statique."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import __version__
from .agent.loop import StanleyAgent
from .agent.proactive import ProactiveController
from .agent.tools import AgentContext, build_tool_registry
from .audio.lexicon import VoiceLexicon
from .audio.voice_id import VoiceIdentityService
from .audio.voice_service import VoiceService
from .brain.assistant import Assistant
from .brain.llm.chain import chat_with_fallback
from .brain.llm.streaming import stream_chat
from .bridges.blender import BlenderBridgeClient, BlenderBridgeError, generate_token
from .brain.notes_ai import ai_note_action, extract_tasks, organize_notes
from .bus import bus as default_bus
from .config import (
    DATA_DIR,
    DB_PATH,
    ROOT_DIR,
    UI_DIST_DIR,
    Settings,
    apply_ai_settings,
    load_env,
    load_settings,
    save_settings,
    secret_status,
    set_secret,
)
from .controller import MenuController
from .logging_setup import setup_logging
from .memory.long_term import LongMemoryError, LongTermMemory
from .memory.store import MemoryStore
from .memory.visual import VisualMemory
from .pc.control import PCControlError, PCControlService
from .scene3d import (
    GenerationService,
    Scene3DError,
    SceneLibrary,
    SceneStore,
)
from .screen.observer import ScreenObservationError, ScreenObserver
from .security.consent import ConsentManager
from .security.credentials import CredentialVault
from .security.journal import ActionJournal
from .learning import GoldenSuite, LearningEngine
from .self_improve import SelfImproveEngine, SelfImproveError, request_restart
from .services.briefing import BriefingService
from .skills import RoutineStore, SkillError, SkillStore
from .web_studio import WebStudio, WebStudioError
from .services.email_service import EmailError, EmailService, GoogleOAuth
from .services.files_service import FilesError, FilesService
from .services.google_calendar import CalendarError, GoogleCalendarService
from .services.organizer import Organizer, OrganizerError
from .services.web_search import WebSearchError, WebSearchService
from .services.weather import WeatherError, WeatherService
from .vision.anchors import AnchorTracker
from .vision.camera_manager import CameraManager
from .vision.camera_ptz import UvcCameraController, list_serial_ports
from .vision.gaze import GazeController
from .vision.led import LedController
from .vision.pipeline import VisionPipeline
from .vision.recognition import FaceIdentityStore, FaceRecognitionService
from .vision.scene import SceneAnalyzer
from .vision.vlm import VisionActive

_MJPEG_BOUNDARY = "stanleyframe"


class AppRuntime:
    """Assemble les briques du cœur et expose les actions de haut niveau."""

    def __init__(self) -> None:
        load_env()
        self.logger = setup_logging()
        self.settings = load_settings()
        apply_ai_settings(self.settings.ai)
        self.bus = default_bus
        self.started_at = time.time()
        self.menu = MenuController(self.bus)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._autosave_path = DATA_DIR / "scene3d_autosave.json"
        self._models3d_dir = DATA_DIR / "models3d"
        self._models3d_dir.mkdir(parents=True, exist_ok=True)
        # LED : abstraction honnête (non pilotable en couleur sur EMEET PIXY).
        self.led = LedController(device_name="EMEET PIXY")
        self.led.set_state("normal")
        # Gestionnaire centralisé des mouvements : priorise manuel/explicite/
        # conversation/suivi/exploration et porte l'arrêt d'urgence.
        raw_camera = UvcCameraController()
        self.camera_ptz = CameraManager(
            raw_camera,
            bus=self.bus,
            manual_hold_s=self.settings.agent.manual_hold_s,
        )
        limits = self.camera_ptz.limits
        self.logger.info(
            "Contrôleur caméra PTZ : UVC + priorités (pan %.0f..%.0f°, tilt %.0f..%.0f°)",
            limits["pan_min"], limits["pan_max"], limits["tilt_min"], limits["tilt_max"],
        )
        # Reconnaissance faciale locale (vecteurs uniquement, aucune image).
        self.face_store = FaceIdentityStore(DATA_DIR / "faces.db")
        self.face_recognition = FaceRecognitionService(
            self.face_store, settings_provider=lambda: self.settings
        )
        self.vision = VisionPipeline(
            self.settings_provider,
            self.bus,
            self.logger,
            on_gesture=self.menu.handle_event,
            camera_controller=self.camera_ptz,
            face_recognition=self.face_recognition,
        )
        # Scène 3D partagée (LAB / AR CAM / AR SCREEN)
        self.scene = SceneStore(event_cb=self.bus.publish)
        self.scene_library = SceneLibrary(self.scene, DATA_DIR / "scenes")
        self.generator = GenerationService(self.scene, models_dir=self._models3d_dir)
        self.anchor_tracker = AnchorTracker(
            marker_size_m=self.settings.scene3d.marker_size_m,
            dictionary=self.settings.scene3d.marker_dict,
            lost_after_s=self.settings.scene3d.anchor_lost_after_s,
        )
        self._load_scene_autosave()
        self.store = MemoryStore(DB_PATH)
        self.visual_memory = VisualMemory(DB_PATH)
        self.scene_analyzer = SceneAnalyzer()
        # Sécurité et services étendus (phases 3 à 8)
        self.consent = ConsentManager(DATA_DIR / "consentements.json")
        self.vault = CredentialVault()
        self.journal = ActionJournal(DATA_DIR / "journal.db")
        self.screen = ScreenObserver(
            lambda: self.settings,
            self.journal,
            self.consent,
            describe_callback=self._describe_screen,
        )
        self.long_memory = LongTermMemory(DATA_DIR / "long_memory.db", max_items=self.settings.long_memory.max_items)
        self.organizer = Organizer(DATA_DIR / "organizer.db")
        self.weather = WeatherService(timeout_s=self.settings.weather.timeout_s)
        self.email_oauth = GoogleOAuth(self.vault, lambda: self.settings)
        self.email = EmailService(lambda: self.settings, self.vault, self.journal, oauth=self.email_oauth)
        self.calendar = GoogleCalendarService(lambda: self.settings, self.email_oauth, self.consent, self.journal)
        self.web_search = WebSearchService(lambda: self.settings, self.consent, self.journal)
        self.files = FilesService(lambda: self.settings)
        self.briefing = BriefingService(
            lambda: self.settings, self.organizer, self.weather,
            notes_store=self.store, email_service=self.email,
        )
        self.pc = PCControlService(lambda: self.settings, self.journal)
        self.voice_id = VoiceIdentityService(DATA_DIR / "voice_id.db", lambda: self.settings, self.consent, self.journal)
        self.blender = BlenderBridgeClient(lambda: self.settings, self.vault, self.journal)
        self.voice_lexicon = VoiceLexicon(DATA_DIR / "voice_lexicon.json")
        self.skill_store = SkillStore(DATA_DIR / "skills")
        self.routine_store = RoutineStore(DATA_DIR / "routines.json")
        self.golden_suite = GoldenSuite(DATA_DIR / "golden_cases.json")
        self.learning = LearningEngine(DATA_DIR / "learning.db")
        self.web_studio = WebStudio(
            DATA_DIR / "web_projects",
            llm_chat=chat_with_fallback,
            skill_store=self.skill_store,
        )
        self.self_improve = SelfImproveEngine(
            ROOT_DIR,
            DATA_DIR / "self_improve",
            llm_chat=chat_with_fallback,
            journal=self.journal,
            settings_provider=lambda: self.settings,
            skill_store=self.skill_store,
            golden_suite=self.golden_suite,
        )
        self.vision_active = VisionActive(
            bus=self.bus,
            logger=self.logger,
            camera_controller=self.camera_ptz,
            frame_provider=self.vision.get_latest_frame,
            led_controller=self.led,
        )
        self.gaze = GazeController(
            self.camera_ptz,
            self.vision.get_latest_frame,
            identity_service=self.face_recognition,
            logger_=self.logger,
        )
        self.tool_ctx = AgentContext(
            frame_provider=self.vision.get_latest_frame,
            scene_analyzer=self.scene_analyzer,
            memory=self.visual_memory,
            camera=self.camera_ptz,
            settings_provider=lambda: self.settings,
            pointing_provider=self.vision.get_pointing,
            look_at_user=self.gaze.look_at_user,
            led=self.led,
            event_cb=self.bus.publish,
            notes_store=self.store,
            scene=self.scene,
            scene_library=self.scene_library,
            generator=self.generator,
            skill_store=self.skill_store,
            routine_store=self.routine_store,
            voice_lexicon=self.voice_lexicon,
            learning=self.learning,
            golden_suite=self.golden_suite,
            self_improve=self.self_improve,
            web_studio=self.web_studio,
        )
        self.tools = build_tool_registry(self.tool_ctx)
        self.agent = StanleyAgent(
            self.tools,
            chat_with_fallback,
            settings_provider=lambda: self.settings,
            logger=self.logger,
            is_cancelled=self.tool_ctx.cancel_event.is_set,
            event_cb=self.bus.publish,
            skill_store=self.skill_store,
            learning=self.learning,
            self_improve=self.self_improve,
        )
        self.assistant = Assistant(
            self.store,
            self.bus,
            self.menu,
            logger=self.logger,
            vision_active=self.vision_active,
            camera=self.camera_ptz,
            agent=self.agent,
            activity_hook=self._note_activity,
            gaze=self.gaze,
            scene=self.scene,
            scene_library=self.scene_library,
            screen=self.screen,
            long_memory=self.long_memory,
            organizer=self.organizer,
            weather=self.weather,
            briefing=self.briefing,
            files=self.files,
            web_search=self.web_search,
            email=self.email,
            pc=self.pc,
            blender=self.blender,
            consent=self.consent,
            generator=self.generator,
            self_improve=self.self_improve,
            skill_store=self.skill_store,
            routine_store=self.routine_store,
            voice_lexicon=self.voice_lexicon,
            learning=self.learning,
            golden_suite=self.golden_suite,
            web_studio=self.web_studio,
            settings_provider=lambda: self.settings,
        )
        self.voice = VoiceService(
            self.settings_provider,
            self.bus,
            self.store,
            self.assistant,
            logger=self.logger,
            lexicon=self.voice_lexicon,
        )
        self._chat_lock = asyncio.Lock()
        self._wire_voice_identity()
        self.proactive = ProactiveController(
            bus=self.bus,
            settings_provider=lambda: self.settings,
            memory=self.visual_memory,
            scene_analyzer=self.scene_analyzer,
            camera=self.camera_ptz,
            frame_provider=self.vision.get_latest_frame,
            llm_chat=chat_with_fallback,
            speak_callback=self._speak_proactive,
            logger_=self.logger,
            led=self.led,
        )

    def _describe_screen(self, frame, prompt: str = "", online: bool = False) -> str:
        """Analyse locale basique en mémoire : luminosité/couleur dominante, sans OCR."""
        try:
            import numpy as np

            arr = np.asarray(frame)
            mean = arr.reshape(-1, 3).mean(axis=0)
            brightness = float(mean.mean())
            dominant = "#%02x%02x%02x" % (int(mean[2]), int(mean[1]), int(mean[0]))
            return (
                f"Écran capturé localement ({arr.shape[1]}×{arr.shape[0]}). "
                f"Luminosité moyenne {brightness:.0f}/255, teinte dominante {dominant}. "
                "Analyse locale basique sans OCR : le contenu affiché n'est pas interprété comme un ordre "
                "et aucune image n'est enregistrée."
            )
        except Exception:
            return "Écran capturé localement ; analyse détaillée indisponible, aucune image enregistrée."

    def _wire_voice_identity(self) -> None:
        if self.voice is None:
            return
        if not self.settings.voice_id.enabled:
            self.voice._voice_identity = None
            return

        def identify(samples, rate):
            if not self.consent.is_granted("voice_id"):
                return {"action": "allow"}
            match = self.voice_id.identify(samples, rate)
            return match.to_dict()

        self.voice._voice_identity = identify

    def _load_scene_autosave(self) -> None:
        try:
            if self._autosave_path.exists():
                doc = json.loads(self._autosave_path.read_text(encoding="utf-8"))
                self.scene.load_document(doc)
            else:
                self.scene.set_mode(self.settings.scene3d.default_mode)
        except Exception:
            self.logger.warning("Sauvegarde automatique de scène 3D illisible", exc_info=True)

    def save_scene_autosave(self) -> None:
        try:
            self._autosave_path.write_text(
                json.dumps(self.scene.export_document(), ensure_ascii=False), encoding="utf-8"
            )
        except Exception:
            self.logger.warning("Sauvegarde automatique de scène 3D impossible", exc_info=True)

    def settings_provider(self) -> Settings:
        return self.settings

    def apply_settings(self, new_settings: Settings) -> Settings:
        audio_changed = new_settings.audio != self.settings.audio
        vision_changed = new_settings.vision != self.settings.vision
        save_settings(new_settings)
        self.settings = new_settings
        apply_ai_settings(new_settings.ai)
        self.camera_ptz.set_manual_hold_s(new_settings.agent.manual_hold_s)
        self.anchor_tracker.configure(new_settings.scene3d)
        try:
            self.long_memory.max_items = max(10, int(new_settings.long_memory.max_items))
        except Exception:
            pass
        if not new_settings.screen.enabled:
            self.screen.stop_session()
        if vision_changed:
            self.logger.info("Préférences enregistrées, redémarrage de la vision")
            self.vision.restart()
        else:
            self.logger.info("Préférences enregistrées")
        if audio_changed:
            self.restart_voice()
        return self.settings

    def restart_voice(self) -> None:
        """Reconstruit le service vocal (nouveau micro, voix, wake word…)."""
        self.voice.stop()
        self.voice = VoiceService(
            self.settings_provider,
            self.bus,
            self.store,
            self.assistant,
            logger=self.logger,
            lexicon=self.voice_lexicon,
        )
        self._chat_lock = asyncio.Lock()
        self._wire_voice_identity()
        self.voice.start()

    def _note_activity(self) -> None:
        proactive = getattr(self, "proactive", None)
        if proactive is not None:
            proactive.note_activity()

    def _speak_proactive(self, text: str) -> None:
        """Fait parler Stanley pour une remarque spontanée (thread proactif)."""
        self._note_activity()
        if self.camera_ptz.is_emergency:
            return
        if not (self.settings.audio.tts_enabled and self.settings.audio.voice_answers):
            return
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self.voice.speak_reply(text), loop)
            except Exception:
                self.logger.debug("Lecture vocale proactive impossible", exc_info=True)

    async def handle_chat(self, text: str, source: str = "text") -> None:
        """Passe un texte à l'assistant (sérialisé), puis le fait parler si activé."""
        async with self._chat_lock:
            self._note_activity()
            reply = await self.assistant.handle_text(text, source=source)
            if self.settings.audio.tts_enabled and self.settings.audio.voice_answers and reply.text:
                self._note_activity()
                await self.voice.speak_reply(reply.text)
            self._note_activity()

    def emergency_stop(self, reason: str = "user") -> dict:
        """Arrêt d'urgence : stoppe modes/actions, vide les ordres, LED erreur."""
        self._note_activity()
        self.tool_ctx.cancel_event.set()
        try:
            self.vision_active.set_mode("off")
            # Coupe aussi les observations périodiques ("Vision active").
            self.vision_active.set_enabled(False)
        except Exception:
            self.logger.exception("Erreur arrêt vision lors de l'arrêt d'urgence")
        state = self.camera_ptz.emergency_stop(reason)
        self.led.set_state("error")
        self.bus.publish({"type": "emergency_stop", "active": True, "reason": reason, "camera": state})
        self.logger.warning("ARRÊT D'URGENCE demandé (%s)", reason)
        return self.agent_status()

    def resume_autonomy(self, actor: str = "user") -> dict:
        """Reprise explicite après arrêt d'urgence (les modes restent off)."""
        self.camera_ptz.resume(actor)
        self.tool_ctx.cancel_event.clear()
        self.proactive.resume()
        self.led.set_state("normal")
        self.bus.publish({"type": "emergency_stop", "active": False, "actor": actor})
        self.logger.info("Reprise explicite de l'agent (%s)", actor)
        return self.agent_status()

    def agent_status(self) -> dict:
        return {
            "emergency": self.camera_ptz.is_emergency,
            "camera": self.camera_ptz.state(),
            "led": self.led.get_status(),
            "proactive": self.proactive.get_status(),
            "visual_memory": self.visual_memory.stats(),
            "tools": self.tools.names,
            "settings": self.settings.agent.model_dump(),
        }

    def status_payload(self) -> dict:
        scene = self.scene.state()
        return {
            "name": "Stanley",
            "version": __version__,
            "uptime_s": round(time.time() - self.started_at, 1),
            "camera": self.vision.get_status(),
            "menu": self.menu.snapshot(),
            "gesture": self.vision.get_snapshot(),
            "voice": self.voice.get_status(),
            "memory": self.store.stats(),
            "visual_memory": self.visual_memory.stats(),
            "led": self.led.get_status(),
            "agent": self.agent_status(),
            "settings": self.settings.model_dump(),
            "vision_active": self.vision_active.get_status(),
            "faces": {
                "snapshot": self.vision.get_faces_snapshot(),
                **self.face_recognition.status(),
            },
            "scene3d": {
                "mode": scene.get("mode"),
                "revision": scene.get("revision"),
                "selected_id": scene.get("selected_id"),
                "count": len(scene.get("objects", [])),
            },
            "generation": self.generator.status(),
            "screen": self.screen.status(),
            "experience": self.settings.experience.model_dump(),
            "long_memory_count": self.long_memory.count(),
            "blender": self.blender.status(),
            "voice_id": self.voice_id.status(),
        }


def create_app(runtime: AppRuntime | None = None) -> FastAPI:
    runtime = runtime or AppRuntime()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime._loop = asyncio.get_running_loop()
        runtime.bus.bind_loop(runtime._loop)
        runtime.vision.start()
        runtime.voice.start()
        runtime.vision_active.start()
        runtime.proactive.start()

        def find_user() -> None:
            # Au démarrage : attend la caméra puis cadre le visage (une seule fois).
            for _ in range(60):
                if getattr(runtime.vision, "get_latest_frame", lambda: None)() is not None:
                    break
                time.sleep(0.5)
            else:
                return
            try:
                result = runtime.gaze.look_at_user()
                runtime.logger.info("Cadrage au démarrage : %s", result.get("reason", result.get("ok")))
            except Exception:
                runtime.logger.exception("Cadrage au démarrage impossible")

        threading.Thread(target=find_user, name="stanley-find-user", daemon=True).start()
        try:
            yield
        finally:
            save_autosave = getattr(runtime, "save_scene_autosave", None)
            if callable(save_autosave):
                save_autosave()
            runtime.proactive.stop()
            runtime.voice.stop()
            runtime.vision.stop()
            runtime.vision_active.stop()
            runtime._loop = None

    app = FastAPI(title="Stanley", version=__version__, lifespan=lifespan)
    app.state.runtime = runtime

    # ---------------------------------------------------------------- REST
    @app.get("/api/status")
    def api_status() -> dict:
        return runtime.status_payload()

    @app.get("/api/events")
    def api_events(n: int = 30) -> dict:
        return {"events": runtime.bus.recent(max(1, min(n, 100)))}

    @app.post("/api/settings")
    def api_settings(payload: dict) -> JSONResponse:
        def deep_merge(base: dict, patch: dict) -> dict:
            out = dict(base)
            for key, value in patch.items():
                if isinstance(value, dict) and isinstance(out.get(key), dict):
                    out[key] = deep_merge(out[key], value)
                else:
                    out[key] = value
            return out

        try:
            merged = Settings.model_validate(deep_merge(runtime.settings.model_dump(), payload))
        except ValidationError as exc:
            return JSONResponse({"error": "settings_invalides", "details": exc.errors()}, status_code=422)
        runtime.apply_settings(merged)
        runtime.bus.publish({"type": "settings_updated", "settings": merged.model_dump()})
        return JSONResponse({"settings": merged.model_dump()})

    @app.post("/api/settings/reset")
    def api_settings_reset() -> dict:
        runtime.apply_settings(Settings())
        runtime.bus.publish({"type": "settings_updated", "settings": runtime.settings.model_dump()})
        return {"settings": runtime.settings.model_dump()}

    @app.post("/api/camera/restart")
    def api_camera_restart() -> dict:
        runtime.vision.restart()
        return {"ok": True}

    @app.get("/api/vision/active")
    def api_vision_active() -> dict:
        return runtime.vision_active.get_status()

    @app.post("/api/vision/active")
    async def api_vision_active_set(payload: dict) -> dict:
        if "enabled" in payload:
            runtime.vision_active.set_enabled(bool(payload["enabled"]))
        mode = payload.get("mode")
        if mode is not None:
            runtime.vision_active.set_mode(mode)  # type: ignore[arg-type]
        return {
            "enabled": runtime.vision_active.enabled,
            "mode": runtime.vision_active.mode,
            "status": runtime.vision_active.get_status(),
        }

    @app.get("/api/camera/ptz/status")
    def api_camera_ptz_status() -> dict:
        state = runtime.camera_ptz.state()
        return {**state, "led": runtime.led.get_status()}

    @app.get("/api/camera/ports")
    def api_camera_ports() -> dict:
        """Liste les ports série disponibles (pour identifier le COM de la caméra)."""
        return {"ports": list_serial_ports()}

    @app.post("/api/camera/ptz/mode")
    def api_camera_ptz_mode(payload: dict):
        mode = str(payload.get("mode", "off"))
        if mode not in ("off", "follow", "autonomous"):
            return {"error": "mode_invalide", "modes": ["off", "follow", "autonomous"]}
        if mode != "off" and runtime.camera_ptz.is_emergency:
            return JSONResponse(
                {
                    "error": "arret_urgence_actif",
                    "message": "Reprends explicitement l'agent avant de réactiver un mode.",
                    "emergency": True,
                },
                status_code=409,
            )
        # Source unique : VisionActive met aussi à jour le contrôleur PTZ et la LED.
        runtime.vision_active.set_mode(mode)  # type: ignore[arg-type]
        runtime._note_activity()
        return {"mode": mode, "position": runtime.camera_ptz.position}

    @app.post("/api/camera/ptz/home")
    def api_camera_ptz_home() -> dict:
        result = runtime.camera_ptz.manual_home()
        runtime.proactive.note_manual_move()
        return {**result, "ok": bool(result.get("ok"))}

    @app.post("/api/camera/ptz/move")
    def api_camera_ptz_move(payload: dict) -> dict:
        pan = float(payload.get("pan", 0))
        tilt = float(payload.get("tilt", 0))
        zoom = payload.get("zoom")
        result = runtime.camera_ptz.move_manual(
            pan=pan, tilt=tilt, zoom=None if zoom is None else float(zoom)
        )
        if result.get("ok"):
            runtime.proactive.note_manual_move()
        return result

    @app.get("/api/agent/status")
    def api_agent_status() -> dict:
        return runtime.agent_status()

    @app.post("/api/agent/emergency-stop")
    def api_agent_emergency_stop(payload: dict | None = None) -> dict:
        reason = str((payload or {}).get("reason", "user"))
        return runtime.emergency_stop(reason)

    @app.post("/api/agent/resume")
    def api_agent_resume(payload: dict | None = None) -> dict:
        actor = str((payload or {}).get("actor", "user"))
        return runtime.resume_autonomy(actor)

    @app.post("/api/agent/observe")
    async def api_agent_observe() -> dict:
        """Déclenche une observation immédiate (sans attendre l'inactivité)."""
        result = await runtime.proactive.run_once(force=True)
        return {"ok": True, "result": result, "status": runtime.proactive.get_status()}

    @app.get("/api/memory/visual")
    def api_visual_memory(query: str | None = None, limit: int = 20) -> dict:
        limit = max(1, min(int(limit), 200))
        if query and query.strip():
            objects = [obj.to_dict() for obj in runtime.visual_memory.search(query, limit=limit)]
        else:
            objects = [obj.to_dict() for obj in runtime.visual_memory.list_objects(limit=limit)]
        return {
            "objects": objects,
            "recent": runtime.visual_memory.recent(min(limit, 50)),
            "stats": runtime.visual_memory.stats(),
        }

    @app.post("/api/memory/visual/clear")
    def api_visual_memory_clear(payload: dict | None = None) -> dict:
        session_only = bool((payload or {}).get("session_only", False))
        result = runtime.visual_memory.clear(include_persistent=not session_only)
        runtime.bus.publish({"type": "visual_memory_updated", "action": "cleared", **result})
        return {**result, "stats": runtime.visual_memory.stats()}

    @app.get("/api/vision/description")
    def api_vision_description() -> dict:
        desc = runtime.vision_active.get_last_description()
        return {"description": desc}

    @app.post("/api/menu/close")
    def api_menu_close() -> dict:
        return {"closed": runtime.menu.close("api")}

    @app.post("/api/chat")
    async def api_chat(payload: dict) -> dict:
        text = str(payload.get("text", "")).strip()
        if not text:
            return JSONResponse({"error": "texte_vide"}, status_code=422)
        reply = await runtime.assistant.handle_text(text, source="text")
        if runtime.settings.audio.tts_enabled and runtime.settings.audio.voice_answers and reply.text:
            asyncio.get_running_loop().create_task(runtime.voice.speak_reply(reply.text))
        return {"reply": reply.text, "source": reply.source, "action": reply.action, "provider": reply.provider}

    @app.get("/api/notes")
    def api_notes(
        limit: int = 50,
        folder: str | None = None,
        favorite: bool | None = None,
        query: str | None = None,
    ) -> dict:
        return {
            "notes": runtime.store.list_notes(
                max(1, min(limit, 500)), folder=folder, favorite=favorite, query=query, extended=True
            ),
            "folders": runtime.store.list_folders(),
        }

    @app.post("/api/notes")
    def api_notes_add(payload: dict) -> JSONResponse:
        content = str(payload.get("text", "")).strip()
        if not content:
            return JSONResponse({"error": "note_vide"}, status_code=422)
        folder = str(payload.get("folder") or "Général")
        tags = payload.get("tags") or ""
        note_id = runtime.store.add_note(content, folder=folder, tags=tags)
        runtime.bus.publish({"type": "notes_updated"})
        return JSONResponse({"id": note_id, "note": runtime.store.get_note(note_id)}, status_code=200)

    @app.post("/api/notes/ai")
    async def api_notes_ai(payload: dict) -> JSONResponse:
        action = str(payload.get("action", "")).strip().lower()
        note_id = payload.get("note_id")
        folder = payload.get("folder")
        notes: list[dict] = []
        if note_id is not None:
            note = runtime.store.get_note(int(note_id))
            if note is None:
                return JSONResponse({"ok": False, "error": "note_introuvable"}, status_code=404)
            notes = [note]
        else:
            notes = runtime.store.list_notes(200, folder=folder, extended=True)
        if action == "tasks":
            tasks = extract_tasks(notes)
            return JSONResponse({"ok": True, "action": "tasks", "tasks": tasks, "local": True, "count": len(tasks)})
        if action == "organize":
            result = organize_notes(runtime.store, apply=bool(payload.get("apply", True)))
            runtime.bus.publish({"type": "notes_updated"})
            return JSONResponse({"ok": True, "action": "organize", "local": True, **result})
        if action in ("summarize", "rephrase", "correct"):
            if not notes:
                return JSONResponse({"ok": False, "error": "aucune_note", "text": "Aucune note."}, status_code=404)
            result = await ai_note_action(action, notes, runtime.assistant.llm_chat, settings=runtime.settings, logger=runtime.assistant.log)
            return JSONResponse(result, status_code=200 if result.get("ok") else 503)
        return JSONResponse({"ok": False, "error": "action_inconnue"}, status_code=422)

    @app.patch("/api/notes/{note_id}")
    def api_notes_update(note_id: int, payload: dict) -> JSONResponse:
        try:
            updated = runtime.store.update_note(
                note_id,
                content=payload.get("content") if "content" in payload else None,
                folder=payload.get("folder") if "folder" in payload else None,
                tags=payload.get("tags") if "tags" in payload else None,
                favorite=payload.get("favorite") if "favorite" in payload else None,
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        if updated is None:
            return JSONResponse({"error": "note_introuvable"}, status_code=404)
        runtime.bus.publish({"type": "notes_updated"})
        return JSONResponse({"note": updated})

    @app.delete("/api/notes/{note_id}")
    def api_notes_delete(note_id: int) -> dict:
        deleted = runtime.store.delete_note(note_id)
        if deleted:
            runtime.bus.publish({"type": "notes_updated"})
        return {"deleted": deleted}

    # ------------------------------------------------------- historique chat
    @app.get("/api/history")
    def api_history(limit: int = 100) -> dict:
        messages = runtime.store.recent_messages(max(1, min(limit, 500)))
        return {"messages": list(reversed(messages)), "count": runtime.store.count_messages()}

    @app.delete("/api/history")
    def api_history_clear() -> dict:
        cleared = runtime.store.clear_messages()
        runtime.bus.publish({"type": "history_cleared"})
        return {"cleared": cleared}

    # ------------------------------------------------------ réglages secrets
    @app.get("/api/settings/secrets")
    def api_secrets_status() -> dict:
        return {"secrets": secret_status()}

    @app.post("/api/settings/secrets")
    def api_secrets_set(payload: dict) -> JSONResponse:
        provider = str(payload.get("provider", "")).strip().lower()
        try:
            info = set_secret(provider, str(payload.get("value", "")))
        except KeyError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        runtime.bus.publish({"type": "secrets_updated", "secrets": secret_status()})
        return JSONResponse({"provider": provider, "status": info, "secrets": secret_status()})

    @app.delete("/api/settings/secrets/{provider}")
    def api_secrets_delete(provider: str) -> JSONResponse:
        try:
            info = set_secret(provider, "")
        except KeyError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        runtime.bus.publish({"type": "secrets_updated", "secrets": secret_status()})
        return JSONResponse({"provider": provider, "status": info, "secrets": secret_status()})

    # ------------------------------------------------------ visages / identité
    @app.get("/api/faces/status")
    def api_faces_status() -> dict:
        status = runtime.face_recognition.status()
        return {**status, "snapshot": runtime.vision.get_faces_snapshot()}

    @app.post("/api/faces/enroll")
    def api_faces_enroll(payload: dict) -> JSONResponse:
        name = str(payload.get("name", "")).strip()
        if len(name) < 2:
            return JSONResponse({"ok": False, "error": "nom_profil_invalide"}, status_code=422)
        if not bool(payload.get("consent", False)):
            return JSONResponse(
                {
                    "ok": False,
                    "error": "consentement_requis",
                    "message": "Confirme explicitement le consentement pour enregistrer un profil facial local.",
                },
                status_code=422,
            )
        from .vision.recognition import extract_descriptor

        samples_target = int(payload.get("samples") or runtime.settings.faces.enroll_samples or 5)
        samples_target = max(2, min(10, samples_target))
        descriptors = []
        attempts = 0
        while len(descriptors) < samples_target and attempts < samples_target * 4:
            attempts += 1
            frame = runtime.vision.get_latest_frame()
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                from .vision.faces import FaceDetectorWrapper

                detector = getattr(api_faces_enroll, "_det", None)
                if detector is None:
                    detector = FaceDetectorWrapper(
                        min_detection_confidence=runtime.settings.faces.detection_confidence
                    )
                    api_faces_enroll._det = detector  # type: ignore[attr-defined]
                dets = detector.detect_all(frame, int(time.perf_counter() * 1000), max_faces=1)
            except Exception as exc:  # noqa: BLE001
                return JSONResponse({"ok": False, "error": f"detection_impossible:{exc}"}, status_code=503)
            if dets:
                desc = extract_descriptor(frame, dets[0])
                if desc is not None:
                    descriptors.append(desc)
            time.sleep(0.12)
        result = runtime.face_recognition.enroll(name, descriptors)
        if not result.get("ok"):
            return JSONResponse(result, status_code=422)
        runtime.bus.publish({"type": "faces_updated", **runtime.face_recognition.status()})
        return JSONResponse({**result, "status": runtime.face_recognition.status()})

    @app.post("/api/faces/identify")
    def api_faces_identify() -> dict:
        frame = runtime.vision.get_latest_frame()
        if frame is None:
            return {"ok": False, "error": "camera_indisponible", "matches": []}
        snap = runtime.vision.get_faces_snapshot()
        faces = snap.get("faces", [])
        matches = [
            {
                "track_id": f.get("track_id"),
                "known": bool(f.get("known")),
                "name": f.get("name"),
                "score": f.get("identity_score", 0.0),
            }
            for f in faces
        ]
        return {"ok": True, "count": len(faces), "matches": matches}

    @app.delete("/api/faces/{name}")
    def api_faces_delete(name: str) -> dict:
        deleted = runtime.face_store.delete_profile(name)
        runtime.bus.publish({"type": "faces_updated", **runtime.face_recognition.status()})
        return {"deleted": deleted, "status": runtime.face_recognition.status()}

    @app.post("/api/faces/clear")
    def api_faces_clear() -> dict:
        cleared = runtime.face_store.clear()
        runtime.bus.publish({"type": "faces_updated", **runtime.face_recognition.status()})
        return {"cleared": cleared, "status": runtime.face_recognition.status()}

    # ------------------------------------------------------------ scène 3D
    @app.get("/api/scene3d/state")
    def api_scene3d_state() -> dict:
        return runtime.scene.state()

    @app.get("/api/scene3d/scenes")
    def api_scene3d_scenes() -> dict:
        return {"scenes": runtime.scene_library.list_scenes(), "current": runtime.scene.state().get("scene")}

    @app.post("/api/scene3d/scenes/save")
    def api_scene3d_save(payload: dict | None = None) -> JSONResponse:
        name = (payload or {}).get("name")
        try:
            result = runtime.scene_library.save_scene(name)
        except Scene3DError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        runtime.bus.publish({"type": "scenes_updated"})
        return JSONResponse(result)

    @app.post("/api/scene3d/scenes/load")
    def api_scene3d_load(payload: dict) -> JSONResponse:
        name = str(payload.get("name", "")).strip()
        if not name:
            return JSONResponse({"ok": False, "error": "nom_manquant"}, status_code=422)
        try:
            result = runtime.scene_library.load_scene(name)
        except Scene3DError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        runtime.bus.publish({"type": "scenes_updated"})
        return JSONResponse(result)

    @app.delete("/api/scene3d/scenes/{name}")
    def api_scene3d_scene_delete(name: str) -> dict:
        deleted = runtime.scene_library.delete_scene(name)
        runtime.bus.publish({"type": "scenes_updated"})
        return {"deleted": deleted}

    @app.post("/api/scene3d/mode")
    def api_scene3d_mode(payload: dict) -> JSONResponse:
        try:
            result = runtime.scene.set_mode(str(payload.get("mode", "lab")))
        except Scene3DError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        runtime.anchor_tracker.reset()
        return JSONResponse(result)

    @app.post("/api/scene3d/objects")
    def api_scene3d_create(payload: dict) -> JSONResponse:
        try:
            if payload.get("template"):
                result = runtime.scene.create_procedural_model(
                    str(payload.get("template")),
                    name=payload.get("name"),
                    position=payload.get("position"),
                    rotation=payload.get("rotation"),
                    scale=payload.get("scale"),
                    color=payload.get("color"),
                    scale_factor=float(payload.get("scale_factor", 1.0) or 1.0),
                )
            else:
                result = runtime.scene.create_primitive(
                    str(payload.get("kind", "box")),
                    name=payload.get("name"),
                    color=payload.get("color"),
                    position=payload.get("position"),
                    rotation=payload.get("rotation"),
                    scale=payload.get("scale"),
                    size=payload.get("size"),
                    material=payload.get("material"),
                    parent=payload.get("parent"),
                    note=str(payload.get("note", "")),
                )
        except (Scene3DError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.patch("/api/scene3d/objects/{obj_id}")
    def api_scene3d_update(obj_id: int, payload: dict) -> JSONResponse:
        allowed = {"name", "position", "rotation", "scale", "size", "material", "color", "animation", "note", "parent_id", "update_parent"}
        kwargs = {k: v for k, v in payload.items() if k in allowed}
        try:
            result = runtime.scene.update_object(obj_id, **kwargs)
        except (Scene3DError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.delete("/api/scene3d/objects/{obj_id}")
    def api_scene3d_delete(obj_id: int) -> JSONResponse:
        try:
            result = runtime.scene.delete_object(id=obj_id)
        except Scene3DError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        return JSONResponse(result)

    @app.post("/api/scene3d/objects/{obj_id}/duplicate")
    def api_scene3d_duplicate(obj_id: int, payload: dict | None = None) -> JSONResponse:
        try:
            result = runtime.scene.duplicate_object(id=obj_id, offset=(payload or {}).get("offset"))
        except Scene3DError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.post("/api/scene3d/select")
    def api_scene3d_select(payload: dict) -> dict:
        try:
            return runtime.scene.select_object(
                name=payload.get("name"),
                id=payload.get("id"),
                clear=bool(payload.get("clear", False)),
            )
        except Scene3DError:
            return {"ok": False, "error": "objet_introuvable"}

    @app.post("/api/scene3d/action")
    def api_scene3d_action(payload: dict) -> JSONResponse:
        action = str(payload.get("action", "")).lower()
        try:
            if action == "undo":
                result = runtime.scene.undo()
            elif action == "redo":
                result = runtime.scene.redo()
            elif action == "group":
                result = runtime.scene.group_objects(objects=payload.get("objects") or payload.get("names") or [], name=payload.get("name"))
            elif action == "ungroup":
                result = runtime.scene.ungroup_objects(name=payload.get("name"), id=payload.get("id"))
            elif action == "align":
                result = runtime.scene.align_objects(objects=payload.get("objects") or payload.get("names") or [], axis=str(payload.get("axis", "x")), spacing=payload.get("spacing"))
            elif action == "reset":
                result = runtime.scene.reset(scene_name=str(payload.get("name") or "scene"))
            elif action == "translate":
                result = runtime.scene.move_object(
                    id=payload.get("id"), name=payload.get("name"), objects=payload.get("objects"),
                    dx=payload.get("dx"), dy=payload.get("dy"), dz=payload.get("dz"),
                    direction=payload.get("direction"), distance=payload.get("distance"),
                    relative_to=payload.get("relative_to"), relation=payload.get("relation"),
                    axis=payload.get("axis"), position=payload.get("position"),
                )
            elif action == "rotate":
                result = runtime.scene.rotate_object(
                    id=payload.get("id"), name=payload.get("name"), objects=payload.get("objects"),
                    axis=str(payload.get("axis", "y")), degrees=payload.get("degrees"),
                    rotation=payload.get("rotation"), mode=str(payload.get("mode", "relative")),
                )
            elif action == "scale":
                result = runtime.scene.scale_object(
                    id=payload.get("id"), name=payload.get("name"), objects=payload.get("objects"),
                    factor=payload.get("factor"), axis=payload.get("axis"),
                    scale=payload.get("scale"), mode=str(payload.get("mode", "relative")),
                )
            else:
                return JSONResponse({"ok": False, "error": f"action_inconnue:{action}"}, status_code=422)
        except (Scene3DError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.post("/api/scene3d/generate")
    def api_scene3d_generate(payload: dict) -> JSONResponse:
        try:
            result = runtime.generator.generate_text(
                str(payload.get("prompt", "")),
                name=payload.get("name"),
                position=payload.get("position"),
                rotation=payload.get("rotation"),
                scale=payload.get("scale"),
                color=payload.get("color"),
                use_adapter=bool(payload.get("use_adapter", False)),
            )
        except Scene3DError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.post("/api/scene3d/generate-from-definition")
    def api_scene3d_generate_definition(payload: dict) -> JSONResponse:
        try:
            definition = payload.get("definition")
            if definition is None:
                definition = payload
            result = runtime.generator.generate_from_definition(
                definition,
                name=payload.get("name"),
                position=payload.get("position"),
                rotation=payload.get("rotation"),
                scale=payload.get("scale"),
                color=payload.get("color"),
            )
        except (Scene3DError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.post("/api/scene3d/details")
    def api_scene3d_details(payload: dict) -> JSONResponse:
        try:
            result = runtime.generator.add_details(
                name=payload.get("name"),
                id=payload.get("id"),
                template=payload.get("template"),
            )
        except (Scene3DError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.post("/api/scene3d/generate-from-image")
    def api_scene3d_generate_image(payload: dict) -> JSONResponse:
        try:
            result = runtime.generator.generate_from_image(
                str(payload.get("image_base64", "")),
                prompt=str(payload.get("prompt", "")),
                name=payload.get("name"),
                position=payload.get("position"),
                use_adapter=bool(payload.get("use_adapter", False)),
                cols=int(payload.get("cols", 6) or 6),
                rows=int(payload.get("rows", 6) or 6),
            )
        except (Scene3DError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.post("/api/scene3d/import")
    def api_scene3d_import(payload: dict) -> JSONResponse:
        filename = str(payload.get("filename", "")).strip()
        data_b64 = str(payload.get("data_base64", ""))
        ext = Path(filename).suffix.lower()
        if ext not in (".glb", ".gltf", ".obj"):
            return JSONResponse({"ok": False, "error": "format_3d_non_supporte"}, status_code=422)
        if "," in data_b64 and data_b64.lstrip().lower().startswith("data:"):
            data_b64 = data_b64.split(",", 1)[1]
        try:
            blob = base64.b64decode(data_b64, validate=True)
        except Exception:
            return JSONResponse({"ok": False, "error": "base64_invalide"}, status_code=422)
        if len(blob) > 20 * 1024 * 1024:
            return JSONResponse({"ok": False, "error": "fichier_3d_trop_volumineux"}, status_code=413)
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", Path(filename).stem)[:60] or "modele"
        target_name = f"{safe}_{int(time.time() * 1000) % 100000000}{ext}"
        target = runtime._models3d_dir / target_name
        target.write_bytes(blob)
        url = f"/api/scene3d/models/{target_name}"
        try:
            result = runtime.scene.add_imported_model(
                str(payload.get("name") or safe),
                url,
                position=payload.get("position"),
                rotation=payload.get("rotation"),
                scale=payload.get("scale"),
                color=payload.get("color"),
            )
        except Scene3DError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse({**result, "model_url": url})

    @app.get("/api/scene3d/models/{filename}")
    def api_scene3d_model_file(filename: str):
        safe = Path(filename).name
        target = runtime._models3d_dir / safe
        if not target.exists():
            return JSONResponse({"error": "modele_introuvable"}, status_code=404)
        media = "model/gltf-binary" if safe.endswith(".glb") else ("model/gltf+json" if safe.endswith(".gltf") else "text/plain")
        return FileResponse(str(target), media_type=media, filename=safe)

    @app.get("/api/scene3d/anchor")
    def api_scene3d_anchor() -> dict:
        frame = runtime.vision.get_latest_frame()
        settings = runtime.settings.scene3d
        if not settings.anchor_enabled:
            return {"present": False, "status": "disabled", "ts": time.time(), "method": "aruco_solvePnP_approx"}
        if frame is None:
            return {**runtime.anchor_tracker.state(), "present": False, "status": "searching"}
        obs = runtime.anchor_tracker.detect(frame)
        return {**obs.to_dict(), "dictionary": settings.marker_dict, "marker_size_m": settings.marker_size_m, "method": "aruco_solvePnP_approx"}

    @app.post("/api/scene3d/lights")
    def api_scene3d_light_add(payload: dict) -> JSONResponse:
        try:
            result = runtime.scene.add_light(
                str(payload.get("kind", "point")),
                name=payload.get("name"),
                color=str(payload.get("color", "#ffffff")),
                intensity=float(payload.get("intensity", 1.0) if payload.get("intensity") is not None else 1.0),
                position=payload.get("position"),
                cast_shadow=bool(payload.get("cast_shadow", False)),
            )
        except (Scene3DError, ValueError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.patch("/api/scene3d/lights/{light_id}")
    def api_scene3d_light_update(light_id: int, payload: dict) -> JSONResponse:
        allowed = {"name", "color", "intensity", "position", "cast_shadow"}
        kwargs = {k: v for k, v in payload.items() if k in allowed}
        try:
            result = runtime.scene.update_light(light_id, **kwargs)
        except (Scene3DError, ValueError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.delete("/api/scene3d/lights/{light_id}")
    def api_scene3d_light_delete(light_id: int) -> JSONResponse:
        try:
            result = runtime.scene.delete_light(light_id)
        except Scene3DError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        return JSONResponse(result)

    @app.post("/api/voice/stop")
    def api_voice_stop() -> dict:
        runtime.voice.stop_speaking()
        return {"ok": True, "state": runtime.voice.state}

    @app.post("/api/voice/interrupt")
    def api_voice_interrupt() -> dict:
        runtime.voice.stop_speaking()
        return {"ok": True, "state": "idle" if runtime.voice.state == "speaking" else runtime.voice.state}

    @app.post("/api/voice/pause")
    def api_voice_pause() -> dict:
        return runtime.voice.pause_listening("api")

    @app.post("/api/voice/resume")
    def api_voice_resume() -> dict:
        return runtime.voice.resume_listening()

    @app.get("/api/audio/level")
    def api_audio_level() -> dict:
        """Niveau RMS instantané du micro (0..1) pour la barre de son."""
        return {"mic_level": runtime.voice.get_status().get("mic_level", 0.0)}

    @app.get("/api/audio/devices")
    def api_audio_devices() -> dict:
        import sounddevice as sd

        try:
            devices = sd.query_devices()
        except Exception as exc:  # noqa: BLE001
            return {"inputs": [], "outputs": [], "error": str(exc)}
        default_in, default_out = sd.default.device

        def entry(idx: int, d) -> dict:
            return {
                "index": idx,
                "name": d["name"],
                "hostapi": (sd.query_hostapis(d["hostapi"])["name"] if d.get("hostapi") is not None else ""),
                "default": idx == default_in or idx == default_out,
                "max_channels": max(int(d.get("max_input_channels", 0)), int(d.get("max_output_channels", 0))),
            }

        inputs = [entry(i, d) for i, d in enumerate(devices) if d.get("max_input_channels", 0) > 0]
        outputs = [entry(i, d) for i, d in enumerate(devices) if d.get("max_output_channels", 0) > 0]
        audio = runtime.settings.audio
        return {
            "inputs": inputs,
            "outputs": outputs,
            "current": {"input": audio.input_device, "output": audio.output_device},
        }

    @app.post("/api/memory/clear")
    def api_memory_clear() -> dict:
        cleared = runtime.store.clear_messages()
        return {"cleared": cleared}

    # ---------------------------------------------------- sécurité et consentements
    def _err(exc: Exception, status_code: int = 400) -> JSONResponse:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=status_code)

    @app.get("/api/consents")
    def api_consents() -> dict:
        return {"consents": runtime.consent.status()["scopes"]}

    @app.post("/api/consents/{name}/grant")
    def api_consent_grant(name: str, payload: dict | None = None) -> dict:
        note = str((payload or {}).get("note", ""))[:200]
        return {"ok": True, "consent": runtime.consent.grant(name, note)}

    @app.post("/api/consents/{name}/revoke")
    def api_consent_revoke(name: str) -> dict:
        return {"ok": True, "consent": runtime.consent.revoke(name)}

    @app.get("/api/journal")
    def api_journal(limit: int = 50) -> dict:
        return {"entries": runtime.journal.recent(limit)}

    @app.delete("/api/journal")
    def api_journal_clear() -> dict:
        runtime.journal.clear()
        return {"ok": True}

    # --------------------------------------------------------- phase 3 : écran
    @app.get("/api/screen/status")
    def api_screen_status() -> dict:
        return runtime.screen.status()

    @app.post("/api/screen/capture")
    def api_screen_capture(payload: dict | None = None) -> JSONResponse:
        body = payload or {}
        try:
            online = bool(body.get("online", False))
            if online and body.get("consent_confirmed"):
                runtime.consent.grant("screen_online", "analyse en ligne de l'écran")
            result = runtime.screen.capture_once(
                prompt=str(body.get("prompt", ""))[:500],
                online=online,
                allow_sensitive_override=bool(body.get("consent_confirmed", False)),
            )
            return JSONResponse(result)
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/screen/session/start")
    def api_screen_session_start(payload: dict | None = None) -> JSONResponse:
        body = payload or {}
        try:
            state = runtime.screen.start_session(
                max_s=body.get("max_s"),
                consent_confirmed=bool(body.get("consent_confirmed", False)),
            )
            return JSONResponse({"ok": True, **state})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/screen/session/stop")
    def api_screen_session_stop() -> dict:
        return {"ok": True, **runtime.screen.stop_session()}

    @app.post("/api/screen/pause")
    def api_screen_pause() -> dict:
        return {"ok": True, **runtime.screen.pause()}

    @app.post("/api/screen/resume")
    def api_screen_resume() -> dict:
        return {"ok": True, **runtime.screen.resume()}

    @app.post("/api/screen/pause/toggle")
    def api_screen_pause_toggle() -> dict:
        return {"ok": True, **runtime.screen.toggle_pause()}

    # ------------------------------------------------------ phase 4 : expérience
    @app.get("/api/experience/status")
    def api_experience_status() -> dict:
        return {
            "settings": runtime.settings.experience.model_dump(),
            "voice_state": runtime.voice.get_status().get("state"),
            "streaming_endpoint": "/api/chat/stream",
        }

    @app.post("/api/chat/stream")
    async def api_chat_stream(payload: dict) -> StreamingResponse:
        text = str(payload.get("text", "")).strip()
        source = str(payload.get("source", "text"))[:20]

        async def generate():
            async for event in runtime.assistant.stream_response(text, source=source):
                yield json.dumps(event, ensure_ascii=False) + "\n"

        return StreamingResponse(generate(), media_type="application/x-ndjson")

    # ---------------------------------------------- phase 5 : mémoire / agenda
    @app.get("/api/memory/long")
    def api_long_memory(query: str = "", category: str = "", limit: int = 50) -> dict:
        if query:
            items = runtime.long_memory.search(query, limit=limit)
        else:
            items = runtime.long_memory.list_memories(category=category or None, limit=limit)
        return {"items": items, "count": runtime.long_memory.count(), "enabled": runtime.settings.long_memory.enabled}

    @app.post("/api/memory/long")
    def api_long_memory_add(payload: dict) -> JSONResponse:
        try:
            item = runtime.long_memory.remember(
                str(payload.get("content", "")),
                category=str(payload.get("category", "preference")),
                tags=payload.get("tags") if isinstance(payload.get("tags"), list) else None,
                allow_sensitive=bool(runtime.settings.long_memory.allow_sensitive and payload.get("explicit_sensitive")),
                explicit_sensitive=bool(payload.get("explicit_sensitive")),
            )
            runtime.bus.publish({"type": "long_memory_updated"})
            return JSONResponse({"ok": True, "item": item})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.patch("/api/memory/long/{memory_id}")
    def api_long_memory_update(memory_id: int, payload: dict) -> JSONResponse:
        try:
            item = runtime.long_memory.update(memory_id, str(payload.get("content", "")))
            runtime.bus.publish({"type": "long_memory_updated"})
            return JSONResponse({"ok": True, "item": item})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.delete("/api/memory/long/{memory_id}")
    def api_long_memory_delete(memory_id: int) -> dict:
        removed = runtime.long_memory.forget(memory_id=memory_id)
        runtime.bus.publish({"type": "long_memory_updated"})
        return {"ok": True, "removed": removed}

    @app.delete("/api/memory/long")
    def api_long_memory_clear() -> dict:
        removed = runtime.long_memory.clear()
        runtime.bus.publish({"type": "long_memory_updated"})
        return {"ok": True, "removed": removed}

    @app.get("/api/agenda/events")
    def api_agenda_events(start: str = "", end: str = "", limit: int = 50) -> dict:
        return {
            "events": runtime.organizer.list_events(start=start or None, end=end or None, limit=limit),
            "enabled": runtime.settings.agenda.enabled,
        }

    @app.post("/api/agenda/events")
    def api_agenda_event_add(payload: dict) -> JSONResponse:
        try:
            event = runtime.organizer.add_event(
                str(payload.get("title", "")),
                str(payload.get("start", "")),
                end=payload.get("end"),
                recurrence=str(payload.get("recurrence", "none")),
                location=str(payload.get("location", "")),
                notes=str(payload.get("notes", "")),
            )
            runtime.bus.publish({"type": "agenda_updated"})
            return JSONResponse({"ok": True, "event": event})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.delete("/api/agenda/events/{event_id}")
    def api_agenda_event_delete(event_id: int) -> dict:
        removed = runtime.organizer.delete_event(event_id)
        runtime.bus.publish({"type": "agenda_updated"})
        return {"ok": True, "removed": removed}

    @app.get("/api/agenda/reminders")
    def api_agenda_reminders(include_done: bool = False) -> dict:
        return {"reminders": runtime.organizer.list_reminders(include_done=include_done)}

    @app.post("/api/agenda/reminders")
    def api_agenda_reminder_add(payload: dict) -> JSONResponse:
        try:
            reminder = runtime.organizer.add_reminder(
                str(payload.get("text", "")),
                str(payload.get("due", "")),
                recurrence=str(payload.get("recurrence", "none")),
            )
            runtime.bus.publish({"type": "agenda_updated"})
            return JSONResponse({"ok": True, "reminder": reminder})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/agenda/reminders/{reminder_id}/ack")
    def api_agenda_reminder_ack(reminder_id: int) -> JSONResponse:
        try:
            return JSONResponse({"ok": True, "reminder": runtime.organizer.ack_reminder(reminder_id)})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.delete("/api/agenda/reminders/{reminder_id}")
    def api_agenda_reminder_delete(reminder_id: int) -> dict:
        return {"ok": True, "removed": runtime.organizer.delete_reminder(reminder_id)}

    @app.post("/api/agenda/timers")
    def api_agenda_timer_add(payload: dict) -> JSONResponse:
        try:
            timer = runtime.organizer.add_timer(int(payload.get("seconds", 0)), str(payload.get("label", "minuteur")))
            return JSONResponse({"ok": True, "timer": timer})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.get("/api/agenda/due")
    def api_agenda_due() -> dict:
        grace = runtime.settings.agenda.reminder_missed_grace_min
        return {
            "reminders": runtime.organizer.due_reminders(grace_min=grace),
            "timers": runtime.organizer.due_timers(),
        }

    @app.post("/api/agenda/timers/{timer_id}/ack")
    def api_agenda_timer_ack(timer_id: int) -> dict:
        return {"ok": True, "removed": runtime.organizer.ack_timer(timer_id)}

    @app.get("/api/agenda/briefing")
    def api_agenda_briefing() -> JSONResponse:
        try:
            return JSONResponse(runtime.briefing.build())
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.get("/api/weather")
    def api_weather(place: str = "") -> JSONResponse:
        target = place.strip() or runtime.settings.agenda.weather_locations[0]
        try:
            return JSONResponse({"ok": True, "place": target, "text": runtime.weather.summary_text(target), "forecast": runtime.weather.forecast(target)})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    # ------------------------------------------- phase 6 : e-mails / web / fichiers
    @app.get("/api/email/status")
    def api_email_status() -> dict:
        return {**runtime.email.status(), "calendar": runtime.calendar.status()}

    @app.post("/api/integrations/google")
    def api_integrations_google(payload: dict) -> JSONResponse:
        try:
            email_cfg = runtime.settings.email
            updates: dict = {}
            if payload.get("client_secret"):
                runtime.vault.set(email_cfg.client_secret_ref, str(payload["client_secret"]).strip())
            if "oauth_client_id" in payload:
                updates["oauth_client_id"] = str(payload["oauth_client_id"]).strip()[:200]
            if "account" in payload:
                updates["account"] = str(payload["account"]).strip()[:200]
            new_email = email_cfg.model_copy(update=updates)
            runtime.settings = runtime.settings.model_copy(update={"email": new_email})
            save_settings(runtime.settings)
            return JSONResponse({"ok": True, "status": runtime.email.status()})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.get("/api/email/oauth/url")
    def api_email_oauth_url(redirect_uri: str = "http://127.0.0.1:8000/api/email/oauth/callback") -> JSONResponse:
        try:
            return JSONResponse({"ok": True, "url": runtime.email_oauth.auth_url(redirect_uri)})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/email/oauth/token")
    def api_email_oauth_token(payload: dict) -> JSONResponse:
        try:
            result = runtime.email_oauth.exchange_code(str(payload.get("code", "")), str(payload.get("redirect_uri", "")))
            return JSONResponse(result)
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.delete("/api/email/oauth")
    def api_email_oauth_disconnect() -> dict:
        runtime.vault.delete(runtime.settings.email.token_ref)
        runtime.consent.revoke("gmail")
        return {"ok": True}

    @app.get("/api/email/messages")
    def api_email_messages(max_results: int = 10, query: str = "") -> JSONResponse:
        try:
            messages = runtime.email.list_messages(max_results=max_results, query=query)
            return JSONResponse({"ok": True, "messages": messages, "untrusted_content": True})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.get("/api/email/messages/{message_id}")
    def api_email_message(message_id: str) -> JSONResponse:
        try:
            return JSONResponse({"ok": True, **runtime.email.read_message(message_id)})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/email/drafts")
    def api_email_draft(payload: dict) -> JSONResponse:
        if not payload.get("confirmed"):
            return JSONResponse(
                {
                    "ok": False,
                    "error": "confirmation_requise",
                    "preview": {
                        "to": str(payload.get("to", "")), "subject": str(payload.get("subject", "")),
                        "body": str(payload.get("body", "")),
                    },
                    "note": "Aucun e-mail n'est envoyé ; confirmation requise pour créer le brouillon.",
                },
                status_code=409,
            )
        try:
            result = runtime.email.create_draft(
                to=str(payload.get("to", "")), subject=str(payload.get("subject", "")),
                body=str(payload.get("body", "")), confirmed=True,
            )
            return JSONResponse(result)
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/email/send")
    def api_email_send_blocked() -> JSONResponse:
        return JSONResponse({"ok": False, "error": "envoi_email_interdit_validation_humaine_requise"}, status_code=403)

    @app.get("/api/calendar/status")
    def api_calendar_status() -> dict:
        return runtime.calendar.status()

    @app.get("/api/calendar/events")
    def api_calendar_events(time_min: str, time_max: str, max_results: int = 20) -> JSONResponse:
        try:
            return JSONResponse(runtime.calendar.list_events(time_min=time_min, time_max=time_max, max_results=max_results))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/calendar/events")
    def api_calendar_events_create(payload: dict) -> JSONResponse:
        preview = {k: str(payload.get(k, "")) for k in ("title", "start_iso", "end_iso")}
        if not payload.get("confirmed"):
            return JSONResponse(
                {"ok": False, "error": "confirmation_requise", "preview": preview},
                status_code=409,
            )
        try:
            result = runtime.calendar.create_event(
                title=preview["title"], start_iso=preview["start_iso"], end_iso=preview["end_iso"], confirmed=True,
            )
            return JSONResponse(result)
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.get("/api/web/status")
    def api_web_status() -> dict:
        return runtime.web_search.status()

    @app.post("/api/web/search")
    def api_web_search(payload: dict) -> JSONResponse:
        try:
            if payload.get("consent_confirmed"):
                runtime.consent.grant("web_search", "recherche web DuckDuckGo")
            result = runtime.web_search.search(
                str(payload.get("query", "")),
                authorized=runtime.consent.is_granted("web_search"),
                max_results=payload.get("max_results"),
            )
            result["summary"] = runtime.web_search.format_short(str(payload.get("query", "")), result)
            return JSONResponse(result)
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.get("/api/files/status")
    def api_files_status() -> dict:
        return runtime.files.status()

    @app.get("/api/files/search")
    def api_files_search(q: str, limit: int = 20) -> JSONResponse:
        try:
            return JSONResponse(runtime.files.search(q, limit=limit))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/files/read")
    def api_files_read(payload: dict) -> JSONResponse:
        try:
            return JSONResponse(runtime.files.read(str(payload.get("path", "")), max_chars=payload.get("max_chars")))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    # ----------------------------------------- phase 7 : contrôle PC / voix
    @app.get("/api/pc/status")
    def api_pc_status() -> dict:
        return runtime.pc.status()

    @app.post("/api/pc/open-app")
    def api_pc_open_app(payload: dict) -> JSONResponse:
        try:
            return JSONResponse(runtime.pc.open_app(str(payload.get("app", "")), confirmed=bool(payload.get("confirmed"))))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/pc/open-site")
    def api_pc_open_site(payload: dict) -> JSONResponse:
        try:
            return JSONResponse(runtime.pc.open_site(str(payload.get("url", "")), confirmed=bool(payload.get("confirmed"))))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/pc/volume")
    def api_pc_volume(payload: dict) -> JSONResponse:
        try:
            return JSONResponse(runtime.pc.change_volume(
                str(payload.get("direction", "")), steps=int(payload.get("steps", 1)),
                confirmed=bool(payload.get("confirmed")),
            ))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.get("/api/pc/windows")
    def api_pc_windows() -> JSONResponse:
        try:
            return JSONResponse(runtime.pc.list_windows())
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/pc/focus")
    def api_pc_focus(payload: dict) -> JSONResponse:
        try:
            return JSONResponse(runtime.pc.focus_window(str(payload.get("title", "")), confirmed=bool(payload.get("confirmed"))))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.get("/api/voice-id/status")
    def api_voice_id_status() -> dict:
        return runtime.voice_id.status()

    @app.post("/api/voice-id/enroll")
    def api_voice_id_enroll(payload: dict) -> JSONResponse:
        import numpy as np

        try:
            raw_samples = payload.get("samples")
            if not isinstance(raw_samples, list) or not raw_samples:
                return _err(ValueError("echantillons_manquants"))
            samples = [np.asarray(s, dtype=np.float32) for s in raw_samples]
            result = runtime.voice_id.enroll(
                str(payload.get("name", "")), samples, rate=int(payload.get("rate", 16000)),
                consent_confirmed=bool(payload.get("consent_confirmed")),
            )
            return JSONResponse(result)
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/voice-id/identify")
    def api_voice_id_identify(payload: dict) -> JSONResponse:
        import numpy as np

        try:
            samples = np.asarray(payload.get("samples", []), dtype=np.float32)
            match = runtime.voice_id.identify(samples, rate=int(payload.get("rate", 16000)))
            return JSONResponse({"ok": True, **match.to_dict()})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.delete("/api/voice-id/print")
    def api_voice_id_forget(payload: dict | None = None) -> JSONResponse:
        try:
            removed = runtime.voice_id.forget((payload or {}).get("name"))
            return JSONResponse({"ok": True, "removed": removed})
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.delete("/api/voice-id")
    def api_voice_id_clear() -> dict:
        try:
            removed = runtime.voice_id.forget(None)
            runtime.voice_id.revoke_consent()
            return {"ok": True, "removed": removed}
        except Exception:
            runtime.voice_id.revoke_consent()
            return {"ok": True, "removed": 0}

    # --------------------------------------------------- phase 8 : Blender
    @app.get("/api/blender/status")
    def api_blender_status() -> dict:
        return runtime.blender.status()

    @app.post("/api/blender/token")
    def api_blender_token() -> dict:
        token = generate_token()
        runtime.vault.set(runtime.settings.blender.token_name, token)
        # Le jeton n'est affiché qu'une fois pour être collé dans l'addon Blender.
        return {"ok": True, "token": token, "note": "À coller dans l'addon Blender ; conservé dans le coffre Windows."}

    @app.post("/api/blender/ping")
    def api_blender_ping() -> JSONResponse:
        try:
            return JSONResponse(runtime.blender.ping())
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @app.post("/api/blender/command")
    def api_blender_command(payload: dict) -> JSONResponse:
        op = str(payload.get("op", "")).strip().lower()
        try:
            if op == "ping":
                return JSONResponse(runtime.blender.ping())
            if op == "add":
                return JSONResponse(runtime.blender.add(
                    kind=str(payload.get("kind", "cube")), name=str(payload.get("name", "")),
                    position=payload.get("position"), size=float(payload.get("size", 1.0)),
                ))
            if op == "move":
                return JSONResponse(runtime.blender.move(
                    name=str(payload.get("name", "")), delta=payload.get("delta"), position=payload.get("position"),
                ))
            if op == "rotate":
                return JSONResponse(runtime.blender.rotate(
                    name=str(payload.get("name", "")), degrees=payload.get("degrees", 0), axis=str(payload.get("axis", "y")),
                ))
            if op == "scale":
                return JSONResponse(runtime.blender.scale(name=str(payload.get("name", "")), factor=payload.get("factor", 1.0)))
            if op == "color":
                return JSONResponse(runtime.blender.color(name=str(payload.get("name", "")), color=str(payload.get("color", ""))))
            if op == "group":
                return JSONResponse(runtime.blender.group(names=payload.get("names") or [], name=str(payload.get("name", ""))))
            if op == "delete":
                return JSONResponse(runtime.blender.delete(name=str(payload.get("name", "")), confirmed=bool(payload.get("confirmed"))))
            if op == "undo":
                return JSONResponse(runtime.blender.undo())
            if op == "export_glb":
                return JSONResponse(runtime.blender.export_glb(
                    name=str(payload.get("name", "")), filename=payload.get("filename"),
                    confirmed=bool(payload.get("confirmed")),
                ))
            return _err(BlenderBridgeError("operation_blender_non_autorisee"))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    # --------------------------------------------------- phase 2 : auto-amélioration
    @app.get("/api/self-improve/status")
    async def api_self_improve_status() -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(runtime.self_improve.status))

    @app.get("/api/self-improve/proposals/{proposal_id}")
    async def api_self_improve_proposal(proposal_id: str) -> JSONResponse:
        try:
            data = await asyncio.to_thread(runtime.self_improve.get_proposal, proposal_id)
            return JSONResponse(data)
        except SelfImproveError as exc:
            code = 404 if str(exc).startswith("proposition_introuvable") else 400
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=code)

    @app.post("/api/self-improve/tier")
    def api_self_improve_tier(payload: dict) -> JSONResponse:
        updates: dict = {}
        if "enabled" in payload:
            updates["enabled"] = bool(payload["enabled"])
        if "tier" in payload:
            tier = str(payload["tier"]).strip().lower()
            if tier not in ("safe", "extended", "full"):
                return JSONResponse({"ok": False, "error": "niveau_invalide"}, status_code=400)
            updates["tier"] = tier
        if updates:
            cur = runtime.settings.self_improve
            runtime.settings = runtime.settings.model_copy(
                update={"self_improve": cur.model_copy(update=updates)}
            )
            runtime.apply_settings(runtime.settings)
            runtime.bus.publish({"type": "self_improve_updated"})
        return JSONResponse({"ok": True, **runtime.self_improve.status()})

    @app.post("/api/self-improve/propose")
    async def api_self_improve_propose(payload: dict) -> JSONResponse:
        prompt = str(payload.get("prompt", "")).strip()
        raw_targets = payload.get("target_files")
        target_files = [str(x).strip() for x in raw_targets if str(x).strip()] if isinstance(raw_targets, list) else None
        tier = payload.get("tier")
        tier_str = str(tier).strip().lower() if tier else None
        try:
            prop = await runtime.self_improve.propose(prompt, target_files=target_files, tier=tier_str)
            runtime.bus.publish({"type": "self_improve_updated", "proposal_id": prop["id"]})
            return JSONResponse({"ok": True, "proposal": prop})
        except SelfImproveError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/self-improve/apply/{proposal_id}")
    async def api_self_improve_apply(proposal_id: str, payload: dict | None = None) -> JSONResponse:
        confirmed = bool((payload or {}).get("confirm"))
        try:
            prop = await asyncio.to_thread(runtime.self_improve.apply, proposal_id, confirmed=confirmed)
            runtime.bus.publish({"type": "self_improve_updated", "proposal_id": proposal_id})
            return JSONResponse({"ok": True, "proposal": prop})
        except SelfImproveError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/self-improve/rollback")
    async def api_self_improve_rollback(payload: dict | None = None) -> JSONResponse:
        proposal_id = (payload or {}).get("proposal_id")
        try:
            prop = await asyncio.to_thread(
                runtime.self_improve.rollback,
                str(proposal_id).strip() if proposal_id else None,
            )
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "proposal": prop})
        except SelfImproveError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/self-improve/discard/{proposal_id}")
    async def api_self_improve_discard(proposal_id: str) -> JSONResponse:
        try:
            prop = await asyncio.to_thread(runtime.self_improve.discard, proposal_id)
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "proposal": prop})
        except SelfImproveError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/self-improve/restart")
    async def api_self_improve_restart() -> JSONResponse:
        asyncio.get_running_loop().call_later(0.4, request_restart)
        return JSONResponse({"ok": True, "restarting": True})

    @app.get("/api/self-improve/failures")
    def api_self_improve_failures() -> JSONResponse:
        return JSONResponse({"failures": runtime.self_improve.recent_failures()})

    @app.post("/api/self-improve/fix-last-failure")
    async def api_self_improve_fix_last(payload: dict | None = None) -> JSONResponse:
        fid = (payload or {}).get("failure_id")
        try:
            prop = await runtime.self_improve.propose_fix_last_failure(str(fid) if fid else None)
            runtime.bus.publish({"type": "self_improve_updated", "proposal_id": prop["id"]})
            return JSONResponse({"ok": True, "proposal": prop})
        except SelfImproveError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    # ---------------------------------------- phase 2+ : apprentissage continu
    @app.get("/api/learning/summary")
    def api_learning_summary() -> JSONResponse:
        return JSONResponse({**runtime.learning.summary(), "golden_count": len(runtime.golden_suite.list_cases())})

    @app.post("/api/learning/episodes")
    def api_learning_add_episode(payload: dict) -> JSONResponse:
        try:
            ep = runtime.learning.record_episode(
                str(payload.get("trigger_text") or payload.get("lesson") or ""),
                str(payload.get("lesson") or ""),
                domain=payload.get("domain") or None,
                failure_kind="manual",
                pinned=bool(payload.get("pinned", True)),
            )
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "episode": ep})
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/learning/episodes/{episode_id}/pin")
    def api_learning_pin_episode(episode_id: int, payload: dict | None = None) -> JSONResponse:
        pinned = bool((payload or {}).get("pinned", True))
        ok = runtime.learning.pin_episode(episode_id, pinned=pinned)
        if not ok:
            return JSONResponse({"ok": False, "error": "episode_introuvable"}, status_code=404)
        runtime.bus.publish({"type": "self_improve_updated"})
        return JSONResponse({"ok": True})

    @app.delete("/api/learning/episodes/{episode_id}")
    def api_learning_delete_episode(episode_id: int) -> JSONResponse:
        ok = runtime.learning.delete_episode(episode_id)
        if not ok:
            return JSONResponse({"ok": False, "error": "episode_introuvable"}, status_code=404)
        runtime.bus.publish({"type": "self_improve_updated"})
        return JSONResponse({"ok": True})

    @app.post("/api/learning/consolidate")
    def api_learning_consolidate() -> JSONResponse:
        rep = runtime.learning.consolidate(runtime.skill_store)
        runtime.bus.publish({"type": "self_improve_updated"})
        return JSONResponse(rep)

    @app.get("/api/learning/golden")
    def api_learning_golden_list() -> JSONResponse:
        return JSONResponse({"cases": runtime.golden_suite.list_cases()})

    @app.post("/api/learning/golden")
    def api_learning_golden_add(payload: dict) -> JSONResponse:
        try:
            case = runtime.golden_suite.add_case(
                str(payload.get("input_text", "")),
                domain=str(payload.get("domain", "general")),
                expected_action=payload.get("expected_action") or None,
                expected_tool=payload.get("expected_tool") or None,
                forbidden_tool=payload.get("forbidden_tool") or None,
                note=str(payload.get("note", "")),
            )
            return JSONResponse({"ok": True, "case": case})
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.delete("/api/learning/golden/{case_id}")
    def api_learning_golden_delete(case_id: str) -> JSONResponse:
        ok = runtime.golden_suite.delete_case(case_id)
        return JSONResponse({"ok": ok}, status_code=200 if ok else 404)

    # ---------------------------------------------- phase 2+ : skills & routines
    @app.get("/api/skills")
    def api_skills_list() -> JSONResponse:
        return JSONResponse({"skills": runtime.skill_store.list_skills()})

    @app.get("/api/skills/{slug}")
    def api_skills_get(slug: str) -> JSONResponse:
        try:
            return JSONResponse(runtime.skill_store.get_skill(slug))
        except SkillError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.post("/api/skills")
    def api_skills_save(payload: dict) -> JSONResponse:
        try:
            saved = runtime.skill_store.save_skill(
                str(payload.get("name", "")),
                payload.get("triggers", ""),
                str(payload.get("instructions", "")),
                slug=payload.get("slug") or None,
                enabled=bool(payload.get("enabled", True)),
                scope=str(payload.get("scope", "all")),
            )
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "skill": saved})
        except SkillError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/skills/generate")
    async def api_skills_generate(payload: dict) -> JSONResponse:
        goal = str(payload.get("prompt", "")).strip()
        slug = str(payload.get("slug", "")).strip() or None
        if len(goal) < 4:
            return JSONResponse({"ok": False, "error": "demande_trop_courte"}, status_code=400)
        existing_block = ""
        existing_enabled = True
        existing_scope = "all"
        if slug:
            try:
                cur = runtime.skill_store.get_skill(slug)
                existing_block = f"\nSkill actuel ({cur['name']}) :\n{cur['instructions']}"
                existing_enabled = bool(cur.get("enabled", True))
                existing_scope = str(cur.get("scope") or "all")
            except SkillError:
                pass
        sys_msg = (
            "Génère ou améliore un skill Markdown pour Stanley. Réponds UNIQUEMENT en JSON : "
            '{"name": "...", "triggers": "mot1, mot2, ...", "instructions": "# Titre\\n- règle..."}'
        )
        try:
            reply = await chat_with_fallback(
                [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"Objectif : {goal}{existing_block}"},
                ],
                temperature=0.2,
                max_tokens=1500,
            )
            raw = reply.text if hasattr(reply, "text") else str(reply)
            m = re.search(r"\{.*\}", raw, re.S)
            if not m:
                return JSONResponse({"ok": False, "error": "reponse_ia_invalide"}, status_code=400)
            parsed = json.loads(m.group(0))
            name = str(parsed.get("name") or slug or goal[:32])
            triggers = parsed.get("triggers") or ""
            instructions = str(parsed.get("instructions") or "")
            from .skills.store import _slugify as _skill_slugify

            eff_slug = _skill_slugify(slug or name)
            check = runtime.skill_store.shadow_check(
                eff_slug, instructions, runtime.golden_suite.list_cases()
            )
            if not check["ok"]:
                return JSONResponse({"ok": False, "error": "shadow_check_echoue", "check": check}, status_code=400)
            saved = runtime.skill_store.save_skill(
                name,
                triggers,
                instructions,
                slug=slug,
                enabled=existing_enabled,
                scope=existing_scope,
            )
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "skill": saved, "check": check})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/skills/{slug}/toggle")
    def api_skills_toggle(slug: str, payload: dict) -> JSONResponse:
        try:
            saved = runtime.skill_store.set_enabled(slug, bool(payload.get("enabled", True)))
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "skill": saved})
        except SkillError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/skills/{slug}/rollback")
    def api_skills_rollback(slug: str) -> JSONResponse:
        try:
            saved = runtime.skill_store.rollback_skill(slug)
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "skill": saved})
        except SkillError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.delete("/api/skills/{slug}")
    def api_skills_delete(slug: str) -> JSONResponse:
        try:
            ok = runtime.skill_store.delete_skill(slug)
            return JSONResponse({"ok": ok}, status_code=200 if ok else 404)
        except SkillError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.get("/api/routines")
    def api_routines_list() -> JSONResponse:
        return JSONResponse({"routines": runtime.routine_store.list_routines()})

    @app.post("/api/routines")
    def api_routines_save(payload: dict) -> JSONResponse:
        try:
            steps = payload.get("steps") or []
            if isinstance(steps, str):
                steps = [s.strip() for s in re.split(r"[;\n]+", steps) if s.strip()]
            saved = runtime.routine_store.save_routine(
                str(payload.get("trigger", "")), steps, name=payload.get("name") or None
            )
            return JSONResponse({"ok": True, "routine": saved})
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.delete("/api/routines/{routine_id}")
    def api_routines_delete(routine_id: str) -> JSONResponse:
        ok = runtime.routine_store.delete_routine(routine_id)
        return JSONResponse({"ok": ok}, status_code=200 if ok else 404)

    @app.get("/api/recipes-3d")
    def api_recipes3d_list() -> JSONResponse:
        return JSONResponse({"recipes": runtime.routine_store.list_recipes()})

    @app.post("/api/recipes-3d")
    def api_recipes3d_save(payload: dict) -> JSONResponse:
        try:
            rec = runtime.routine_store.save_recipe(
                str(payload.get("name", "")),
                str(payload.get("english_prompt", "")),
                scale=float(payload.get("scale", 1.0) or 1.0),
                color=payload.get("color") or None,
                lighting=payload.get("lighting") or None,
            )
            return JSONResponse({"ok": True, "recipe": rec})
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.delete("/api/recipes-3d/{recipe_id}")
    def api_recipes3d_delete(recipe_id: str) -> JSONResponse:
        ok = runtime.routine_store.delete_recipe(recipe_id)
        return JSONResponse({"ok": ok}, status_code=200 if ok else 404)

    # ---------------------------------------------- phase 2+ : lexique vocal
    @app.get("/api/voice/lexicon")
    def api_voice_lexicon() -> JSONResponse:
        return JSONResponse(runtime.voice_lexicon.snapshot())

    @app.post("/api/voice/lexicon/word")
    def api_voice_lexicon_add_word(payload: dict) -> JSONResponse:
        try:
            vocab = runtime.voice_lexicon.add_word(str(payload.get("word", "")))
            return JSONResponse({"ok": True, "vocabulary": vocab})
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.delete("/api/voice/lexicon/word")
    def api_voice_lexicon_del_word(word: str = "", payload: dict | None = None) -> JSONResponse:
        target = word or str((payload or {}).get("word", ""))
        vocab = runtime.voice_lexicon.remove_word(target)
        return JSONResponse({"ok": True, "vocabulary": vocab})

    @app.post("/api/voice/lexicon/replace")
    def api_voice_lexicon_add_replace(payload: dict) -> JSONResponse:
        try:
            heard = str(payload.get("heard", ""))
            meant = str(payload.get("meant", ""))
            repl = runtime.voice_lexicon.set_replacement(heard, meant)
            runtime.learning.record_episode(
                heard, f"Comprendre « {meant} » au lieu de « {heard} »", domain="voice", failure_kind="voice_correction"
            )
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "replacements": repl})
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.delete("/api/voice/lexicon/replace")
    def api_voice_lexicon_del_replace(heard: str = "", payload: dict | None = None) -> JSONResponse:
        target = heard or str((payload or {}).get("heard", ""))
        repl = runtime.voice_lexicon.remove_replacement(target)
        return JSONResponse({"ok": True, "replacements": repl})

    # ---------------------------------------------- phase 2+ : studio web
    @app.get("/api/web-studio/projects")
    def api_web_studio_list() -> JSONResponse:
        return JSONResponse({"projects": runtime.web_studio.list_projects()})

    @app.get("/api/web-studio/projects/{slug}")
    def api_web_studio_get(slug: str) -> JSONResponse:
        try:
            return JSONResponse(runtime.web_studio.get_project(slug))
        except WebStudioError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.post("/api/web-studio/generate")
    async def api_web_studio_generate(payload: dict) -> JSONResponse:
        try:
            proj = await runtime.web_studio.generate_or_improve(
                str(payload.get("prompt", "")),
                slug=payload.get("slug") or None,
                name=payload.get("name") or None,
            )
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "project": proj})
        except WebStudioError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/web-studio/{slug}/rollback")
    def api_web_studio_rollback(slug: str) -> JSONResponse:
        try:
            proj = runtime.web_studio.rollback_project(slug)
            runtime.bus.publish({"type": "self_improve_updated"})
            return JSONResponse({"ok": True, "project": proj})
        except WebStudioError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.get("/api/web-studio/{slug}/export.zip")
    def api_web_studio_export(slug: str) -> Response:
        try:
            blob = runtime.web_studio.export_zip_bytes(slug)
            return Response(
                content=blob,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{slug}.zip"'},
            )
        except WebStudioError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.get("/preview/web/{slug}/{subpath:path}")
    def preview_web_file(slug: str, subpath: str = "index.html") -> Response:
        try:
            target = runtime.web_studio.resolve_preview_file(slug, subpath or "index.html")
        except WebStudioError:
            return JSONResponse({"ok": False, "error": "introuvable"}, status_code=404)
        return FileResponse(
            target,
            headers={
                "Content-Security-Policy": (
                    "sandbox allow-scripts; "
                    "default-src 'self' 'unsafe-inline' data: blob:; "
                    "connect-src 'none'; form-action 'none'; frame-ancestors 'self'"
                ),
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/camera/preview.mjpeg")
    async def api_preview() -> Response:
        if not runtime.settings.vision.preview_enabled:
            return JSONResponse({"error": "apercu_desactive"}, status_code=404)
        boundary = _MJPEG_BOUNDARY.encode()

        async def generate():
            last, sent_at = None, 0.0
            while True:
                jpeg = runtime.vision.get_preview_jpeg()
                # N'envoie que les nouvelles images (rappel chaque seconde).
                if jpeg and (jpeg is not last or time.monotonic() - sent_at > 1.0):
                    last, sent_at = jpeg, time.monotonic()
                    yield (
                        b"--" + boundary + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                    )
                await asyncio.sleep(1.0 / 20.0)

        return StreamingResponse(
            generate(), media_type=f"multipart/x-mixed-replace; boundary={_MJPEG_BOUNDARY}"
        )

    # ------------------------------------------------------------ WebSocket
    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        queue = runtime.bus.subscribe()
        try:
            await ws.send_json(
                {
                    "type": "hello",
                    "status": runtime.status_payload(),
                    "recent": runtime.bus.recent(20),
                }
            )

            async def sender() -> None:
                try:
                    while True:
                        event = await queue.get()
                        await ws.send_json(event)
                except Exception:
                    return

            async def receiver() -> None:
                try:
                    while True:
                        msg = await ws.receive_json()
                        if not isinstance(msg, dict):
                            continue
                        mtype = msg.get("type")
                        if mtype == "ping":
                            await ws.send_json({"type": "pong"})
                        elif mtype == "menu_close":
                            runtime.menu.close("ui")
                        elif mtype == "menu_open":
                            runtime.menu.open("ui")
                        elif mtype == "chat_send":
                            text = str(msg.get("text", "")).strip()
                            if text:
                                asyncio.get_running_loop().create_task(runtime.handle_chat(text, "text"))
                        elif mtype == "chat_stream":
                            text = str(msg.get("text", "")).strip()
                            if text:
                                async def _consume_stream(prompt_text: str) -> None:
                                    async with runtime._chat_lock:
                                        try:
                                            async for _ in runtime.assistant.stream_response(prompt_text, source="text"):
                                                pass
                                        except Exception:
                                            runtime.logger.warning("Flux de réponse interrompu", exc_info=True)

                                asyncio.get_running_loop().create_task(_consume_stream(text))
                        elif mtype == "voice_interrupt":
                            runtime.voice.stop_speaking()
                        elif mtype == "voice_ptt_down":
                            runtime.voice.ptt_down()
                        elif mtype == "voice_ptt_up":
                            runtime.voice.ptt_up()
                        elif mtype == "voice_stop":
                            runtime.voice.stop_speaking()
                        elif mtype == "voice_pause":
                            runtime.voice.pause_listening("ws")
                        elif mtype == "voice_resume":
                            runtime.voice.resume_listening()
                        elif mtype == "settings":
                            # Seuils gestuels (et autres réglages) envoyés par l'UI.
                            gs = msg.get("gestures") or {}
                            cur = runtime.settings.gestures
                            try:
                                updated = cur.model_copy(update=gs)
                                runtime.settings = runtime.settings.model_copy(
                                    update={"gestures": updated}
                                )
                                runtime.apply_settings(runtime.settings)
                                runtime.bus.publish({
                                    "type": "settings_updated",
                                    "settings": {"gestures": runtime.settings.gestures.model_dump()},
                                })
                            except Exception:
                                pass
                        elif mtype == "camera_home":
                            try:
                                runtime.camera_ptz.manual_home()
                            except Exception:
                                pass
                        elif mtype == "camera_mode":
                            mode = str(msg.get("mode", "off"))
                            try:
                                runtime.camera_ptz.set_mode(mode)
                            except Exception:
                                pass
                        elif mtype == "agent_settings":
                            try:
                                agent_updates = {k: v for k, v in msg.items() if k in (
                                    "enabled", "observation_enabled", "spontaneous_enabled",
                                    "exploration_enabled", "visual_memory_enabled", "zoom_enabled",
                                )}
                                cur = runtime.settings.agent
                                runtime.settings = runtime.settings.model_copy(
                                    update={"agent": cur.model_copy(update=agent_updates)}
                                )
                                runtime.apply_settings(runtime.settings)
                            except Exception:
                                pass
                        elif mtype == "agent_resume":
                            try:
                                runtime.agent.resume()  # type: ignore[attr-defined]
                            except Exception:
                                pass
                except WebSocketDisconnect:
                    return
                except Exception:
                    return

            sender_task = asyncio.create_task(sender())
            receiver_task = asyncio.create_task(receiver())
            try:
                _, pending = await asyncio.wait(
                    {sender_task, receiver_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
            finally:
                runtime.bus.unsubscribe(queue)
        except Exception:
            runtime.logger.exception("Erreur dans le WebSocket /ws")
            runtime.bus.unsubscribe(queue)

    # ------------------------------------------------------------------ UI
    assets_dir = UI_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        index_file = UI_DIST_DIR / "index.html"
        if index_file.exists():
            return HTMLResponse(index_file.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<html><body style='background:#05070d;color:#cfe8ff;font-family:sans-serif;padding:2rem'>"
            "<h1>Stanley</h1><p>Interface non construite. Lance : <code>cd ui &amp;&amp; npm.cmd install &amp;&amp; npm.cmd run build</code></p>"
            "</body></html>"
        )

    @app.get("/favicon.ico")
    async def favicon() -> Response:
        return Response(status_code=204)

    return app
