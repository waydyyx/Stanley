"""Serveur local Stanley : API REST + WebSocket + flux MJPEG diagnostic + UI statique."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import __version__
from .audio.voice_service import VoiceService
from .brain.assistant import Assistant
from .bus import bus as default_bus
from .config import (
    DB_PATH,
    UI_DIST_DIR,
    Settings,
    load_env,
    load_settings,
    save_settings,
)
from .controller import MenuController
from .logging_setup import setup_logging
from .memory.store import MemoryStore
from .vision.pipeline import VisionPipeline

_MJPEG_BOUNDARY = "stanleyframe"


class AppRuntime:
    """Assemble les briques du cœur et expose les actions de haut niveau."""

    def __init__(self) -> None:
        load_env()
        self.logger = setup_logging()
        self.settings = load_settings()
        self.bus = default_bus
        self.started_at = time.time()
        self.menu = MenuController(self.bus)
        self.vision = VisionPipeline(self.settings_provider, self.bus, self.logger, on_gesture=self.menu.handle_event)
        self.store = MemoryStore(DB_PATH)
        self.assistant = Assistant(self.store, self.bus, self.menu, logger=self.logger)
        self.voice = VoiceService(self.settings_provider, self.bus, self.store, self.assistant, logger=self.logger)

    def settings_provider(self) -> Settings:
        return self.settings

    def apply_settings(self, new_settings: Settings) -> Settings:
        audio_changed = new_settings.audio != self.settings.audio
        save_settings(new_settings)
        self.settings = new_settings
        self.logger.info("Préférences enregistrées, redémarrage de la vision")
        self.vision.restart()
        if audio_changed:
            self.restart_voice()
        return self.settings

    def restart_voice(self) -> None:
        """Reconstruit le service vocal (nouveau micro, voix, wake word…)."""
        self.voice.stop()
        self.voice = VoiceService(self.settings_provider, self.bus, self.store, self.assistant, logger=self.logger)
        self.voice.start()

    async def handle_chat(self, text: str, source: str = "text") -> None:
        """Passe un texte à l'assistant, puis le fait parler si activé."""
        reply = await self.assistant.handle_text(text, source=source)
        if self.settings.audio.tts_enabled and self.settings.audio.voice_answers and reply.text:
            await self.voice.speak_reply(reply.text)

    def status_payload(self) -> dict:
        return {
            "name": "Stanley",
            "version": __version__,
            "uptime_s": round(time.time() - self.started_at, 1),
            "camera": self.vision.get_status(),
            "menu": self.menu.snapshot(),
            "gesture": self.vision.get_snapshot(),
            "voice": self.voice.get_status(),
            "memory": self.store.stats(),
            "settings": self.settings.model_dump(),
        }


def create_app(runtime: AppRuntime | None = None) -> FastAPI:
    runtime = runtime or AppRuntime()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime.bus.bind_loop(asyncio.get_running_loop())
        runtime.vision.start()
        runtime.voice.start()
        try:
            yield
        finally:
            runtime.voice.stop()
            runtime.vision.stop()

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
    async def api_settings(payload: dict) -> JSONResponse:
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
    async def api_settings_reset() -> dict:
        runtime.apply_settings(Settings())
        runtime.bus.publish({"type": "settings_updated", "settings": runtime.settings.model_dump()})
        return {"settings": runtime.settings.model_dump()}

    @app.post("/api/camera/restart")
    def api_camera_restart() -> dict:
        runtime.vision.restart()
        return {"ok": True}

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
    def api_notes(limit: int = 20) -> dict:
        return {"notes": runtime.store.list_notes(max(1, min(limit, 100)))}

    @app.post("/api/notes")
    def api_notes_add(payload: dict) -> JSONResponse:
        content = str(payload.get("text", "")).strip()
        if not content:
            return JSONResponse({"error": "note_vide"}, status_code=422)
        note_id = runtime.store.add_note(content)
        runtime.bus.publish({"type": "notes_updated"})
        return {"id": note_id, "text": content}

    @app.delete("/api/notes/{note_id}")
    def api_notes_delete(note_id: int) -> dict:
        deleted = runtime.store.delete_note(note_id)
        if deleted:
            runtime.bus.publish({"type": "notes_updated"})
        return {"deleted": deleted}

    @app.post("/api/voice/stop")
    def api_voice_stop() -> dict:
        runtime.voice.stop_speaking()
        return {"ok": True}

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

    @app.get("/api/camera/preview.mjpeg")
    async def api_preview() -> Response:
        if not runtime.settings.vision.preview_enabled:
            return JSONResponse({"error": "apercu_desactive"}, status_code=404)
        boundary = _MJPEG_BOUNDARY.encode()

        async def generate():
            while True:
                jpeg = runtime.vision.get_preview_jpeg()
                if jpeg:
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
                        elif mtype == "voice_ptt_down":
                            runtime.voice.ptt_down()
                        elif mtype == "voice_ptt_up":
                            runtime.voice.ptt_up()
                        elif mtype == "voice_stop":
                            runtime.voice.stop_speaking()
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
