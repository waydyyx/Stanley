"""Addon Blender Stanley : pont localhost authentifié, opérations limitées.

À installer dans Blender (Edit > Preferences > Add-ons > Install from Disk),
puis démarrer le serveur depuis Edit > Preferences > Add-ons > Stanley Bridge.
L'addon n'écoute que sur 127.0.0.1, exige le jeton Stanley et n'exécute jamais
de code Python reçu par le réseau. LAB reste l'éditeur principal de Stanley.
"""

bl_info = {
    "name": "Stanley Bridge",
    "author": "Stanley",
    "version": (1, 0, 0),
    "blender": (3, 6, 0),
    "location": "Preferences > Add-ons",
    "description": "Pont local authentifié pour Stanley (opérations limitées, sans code libre)",
    "category": "System",
}

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import bpy

_PORT = 8766
_TOKEN = ""
_QUEUE = queue.Queue()
_RESULTS = {}
_RESULTS_LOCK = threading.Lock()
_UNDO_STACK = []
_LAST_HTTP = {"time": 0.0, "status": None}


def _find_object(name):
    return bpy.data.objects.get(name)


def _apply_operation(payload):
    op = str(payload.get("op", "")).lower()
    if op == "ping":
        return {"ok": True, "blender_version": bpy.app.version_string}
    if op == "add":
        kind = str(payload.get("kind", "cube")).lower()
        ops = {
            "cube": bpy.ops.mesh.primitive_cube_add,
            "sphere": bpy.ops.mesh.primitive_uv_sphere_add,
            "cylinder": bpy.ops.mesh.primitive_cylinder_add,
            "cone": bpy.ops.mesh.primitive_cone_add,
            "torus": bpy.ops.mesh.primitive_torus_add,
            "plane": bpy.ops.mesh.primitive_plane_add,
        }
        fn = ops.get(kind)
        if fn is None:
            return {"ok": False, "error": "forme_invalide"}
        pos = payload.get("position") or [0, 0, 0]
        size = float(payload.get("size") or 1.0)
        fn(size=size, location=tuple(pos))
        obj = bpy.context.active_object
        obj.name = str(payload.get("name") or kind)[:64]
        return {"ok": True, "name": obj.name}
    if op in ("move", "rotate", "scale", "color"):
        obj = _find_object(str(payload.get("name") or ""))
        if obj is None:
            return {"ok": False, "error": "objet_introuvable"}
        if op == "move":
            if "delta" in payload:
                obj.location = tuple(obj.location[i] + float(payload["delta"][i]) for i in range(3))
            else:
                obj.location = tuple(float(v) for v in payload["position"])
        elif op == "rotate":
            import math
            axis = str(payload.get("axis", "y")).lower()
            deg = math.radians(float(payload.get("degrees", 0)))
            if axis == "x":
                obj.rotation_euler[0] += deg
            elif axis == "z":
                obj.rotation_euler[2] += deg
            else:
                obj.rotation_euler[1] += deg
        elif op == "scale":
            factor = float(payload.get("factor", 1.0))
            obj.scale = tuple(s * factor for s in obj.scale)
        else:
            raw = str(payload.get("color", "")).lstrip("#")
            if len(raw) == 6:
                rgb = tuple(int(raw[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
                mat = obj.active_material or bpy.data.materials.new("Stanley_" + obj.name)
                mat.use_nodes = True
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                if bsdf:
                    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
                if not obj.active_material:
                    obj.data.materials.append(mat)
        return {"ok": True, "name": obj.name}
    if op == "group":
        names = payload.get("names") or []
        objects = [_find_object(str(n)) for n in names]
        objects = [o for o in objects if o is not None]
        if not objects:
            return {"ok": False, "error": "objets_introuvables"}
        for o in bpy.context.selected_objects:
            o.select_set(False)
        for o in objects:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objects[0]
        bpy.ops.object.join()
        joined = bpy.context.active_object
        joined.name = str(payload.get("name") or "groupe")[:64]
        return {"ok": True, "name": joined.name}
    if op == "delete":
        obj = _find_object(str(payload.get("name") or ""))
        if obj is None:
            return {"ok": False, "error": "objet_introuvable"}
        bpy.data.objects.remove(obj, do_unlink=True)
        return {"ok": True}
    if op == "undo":
        bpy.ops.ed.undo()
        return {"ok": True}
    if op == "export_glb":
        path = str(payload.get("path") or "")
        if not path.lower().endswith(".glb"):
            return {"ok": False, "error": "extension_glb_requise"}
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB")
        return {"ok": True, "path": path}
    return {"ok": False, "error": "operation_non_autorisee"}


def _drain_queue():
    try:
        while True:
            req_id, payload = _QUEUE.get_nowait()
            try:
                result = _apply_operation(payload)
            except Exception as exc:
                result = {"ok": False, "error": type(exc).__name__}
            with _RESULTS_LOCK:
                _RESULTS[req_id] = result
    except queue.Empty:
        pass
    return 0.05


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/status":
            self._send(200, {"ok": True, "service": "stanley-blender-bridge"})
        else:
            self._send(404, {"ok": False, "error": "introuvable"})

    def do_POST(self):
        if self.path != "/command":
            self._send(404, {"ok": False, "error": "introuvable"})
            return
        if not _TOKEN or self.headers.get("X-Stanley-Token") != _TOKEN:
            self._send(401, {"ok": False, "error": "authentification_requise"})
            return
        try:
            length = min(int(self.headers.get("Content-Length", "0")), 65536)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send(400, {"ok": False, "error": "json_invalide"})
            return
        if not isinstance(payload, dict) or "op" not in payload:
            self._send(400, {"ok": False, "error": "requete_invalide"})
            return
        import time
        import uuid

        req_id = uuid.uuid4().hex
        _QUEUE.put((req_id, payload))
        deadline = time.time() + 4.0
        result = None
        while time.time() < deadline:
            with _RESULTS_LOCK:
                result = _RESULTS.pop(req_id, None)
            if result is not None:
                break
            time.sleep(0.02)
        if result is None:
            result = {"ok": False, "error": "blender_occupe"}
        self._send(200, result)


class STANLEY_PT_bridge(bpy.types.Panel):
    bl_label = "Stanley Bridge"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stanley"

    def draw(self, context):
        layout = self.layout
        layout.label(text="Port : %d" % _PORT)
        layout.label(text="Écoute : 127.0.0.1 uniquement")
        layout.label(text="Jeton requis dans Stanley")


class StanleyBridgeStart(bpy.types.Operator):
    bl_idname = "stanley.bridge_start"
    bl_label = "Démarrer le pont Stanley"

    def execute(self, context):
        start_server()
        return {"FINISHED"}


class StanleyBridgeStop(bpy.types.Operator):
    bl_idname = "stanley.bridge_stop"
    bl_label = "Arrêter le pont Stanley"

    def execute(self, context):
        stop_server()
        return {"FINISHED"}


_SERVER = None
_THREAD = None


def start_server():
    global _SERVER, _THREAD
    if _SERVER is not None:
        return
    _SERVER = HTTPServer(("127.0.0.1", _PORT), _Handler)
    _THREAD = threading.Thread(target=_SERVER.serve_forever, daemon=True)
    _THREAD.start()
    if not bpy.app.timers.is_registered(_drain_queue):
        bpy.app.timers.register(_drain_queue, persistent=True)


def stop_server():
    global _SERVER
    if _SERVER is not None:
        _SERVER.shutdown()
        _SERVER.server_close()
        _SERVER = None


def register():
    bpy.utils.register_class(STANLEY_PT_bridge)
    bpy.utils.register_class(StanleyBridgeStart)
    bpy.utils.register_class(StanleyBridgeStop)


def unregister():
    stop_server()
    bpy.utils.unregister_class(STANLEY_PT_bridge)
    bpy.utils.unregister_class(StanleyBridgeStart)
    bpy.utils.unregister_class(StanleyBridgeStop)
