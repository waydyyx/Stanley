"""Test guidé des gestes avec la vraie caméra — sans enregistrer d'image.

Ce script exécute le même pipeline que Stanley (capture → MediaPipe → features
→ machine d'états → contrôleur de menu), vous guide à la voix d'un bip, puis
écrit un rapport Markdown dans data/rapports/.

Usage : .venv\\Scripts\\python.exe scripts\\test_gestes.py [--essais 10] [--repos 5]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stanley.bus import EventBus  # noqa: E402
from stanley.config import DATA_DIR, load_env, load_settings  # noqa: E402
from stanley.controller import MenuController  # noqa: E402
from stanley.vision.capture import CameraCapture  # noqa: E402
from stanley.vision.features import extract_features  # noqa: E402
from stanley.vision.gestures import GestureEngine, GestureEvent  # noqa: E402
from stanley.vision.landmarks import HandLandmarkerWrapper  # noqa: E402

try:
    import winsound

    def bip(freq: int = 700, ms: int = 110) -> None:
        try:
            winsound.Beep(freq, ms)
        except Exception:
            pass
except ImportError:  # pragma: no cover
    def bip(freq: int = 700, ms: int = 110) -> None:
        pass

START_EVENTS = {"OPEN_PALM_START", "PINCH_START", "FIST_START"}


class Harness:
    def __init__(self) -> None:
        self.settings = load_settings()
        self.gs = self.settings.gestures
        self.cap = CameraCapture(self.settings.vision)
        self.lmk: HandLandmarkerWrapper | None = None
        self.engine = GestureEngine(self.gs)
        self.menu = MenuController(EventBus())
        self.bus = self.menu._bus
        self.t0 = time.perf_counter()
        self.raw_target: str | None = None
        self.raw_first_ts: int | None = None
        self.proc_ms: list[float] = []
        self.frame_times: list[float] = []

    def open(self) -> bool:
        if not self.cap.open():
            return False
        self.lmk = HandLandmarkerWrapper(self.settings.vision)
        return True

    def close(self) -> None:
        if self.lmk is not None:
            self.lmk.close()
        self.cap.close()

    def step(self) -> tuple[list[GestureEvent], int]:
        t_frame = time.perf_counter()
        frame = self.cap.read()
        ts = int((time.perf_counter() - self.t0) * 1000)
        if frame is None:
            time.sleep(0.005)
            return [], ts
        assert self.lmk is not None
        obs = self.lmk.detect(frame, ts)
        feats = None
        if obs is not None:
            feats = extract_features(
                obs.landmarks, obs.label, obs.score,
                flip_handedness_label=self.gs.flip_handedness_label,
            )
        events = self.engine.update(feats, ts)
        for ev in events:
            self.menu.handle_event(ev)
        snap = self.engine.snapshot
        if self.raw_target and self.raw_first_ts is None:
            raw = {"open": snap.open_raw, "pinch": snap.pinch_raw, "fist": snap.fist_raw}.get(self.raw_target, False)
            if raw:
                self.raw_first_ts = ts
        self.proc_ms.append((time.perf_counter() - t_frame) * 1000.0)
        self.frame_times.append(time.perf_counter())
        return events, ts

    def neutral(self, seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            self.step()

    def wait_event(self, wanted: str, timeout: float) -> tuple[bool, int | None]:
        """Attend un événement ; retourne (trouvé, latence de confirmation ms)."""
        start = time.perf_counter()
        while time.perf_counter() - start < timeout:
            events, _ = self.step()
            for ev in events:
                if ev.type == wanted:
                    latency = None
                    if self.raw_first_ts is not None:
                        latency = ev.ts - self.raw_first_ts
                    return True, latency
            if events and wanted != "HAND_LOST":
                pass
        return False, None

    def fps(self) -> float:
        if len(self.frame_times) < 2:
            return 0.0
        dur = self.frame_times[-1] - self.frame_times[0]
        return (len(self.frame_times) - 1) / dur if dur > 0 else 0.0


def pct(ok: int, total: int) -> float:
    return 100.0 * ok / total if total else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--essais", type=int, default=10)
    parser.add_argument("--repos", type=float, default=5.0)
    args = parser.parse_args(argv)
    load_env()
    h = Harness()
    print("=" * 64)
    print(" TEST GUIDE DES GESTES STANLEY — aucune image n'est enregistree")
    print("=" * 64)
    if not h.open():
        print("ECHEC : camera inaccessible.")
        return 1
    print(f"Camera : {h.cap.backend_name} {h.cap.actual_width}x{h.cap.actual_height}")
    print(f"Seuils : pincement entree<{h.gs.pinch_enter_ratio} sortie>{h.gs.pinch_exit_ratio} | main ouverte >= {h.gs.min_open_fingers} doigts | paume exigee={h.gs.require_palm_facing}")
    input("Place-toi a 50-80 cm de la camera, main visible dans le cadre. Appuie sur Entree pour commencer...")

    # ---- Phase 0 : repos (faux déclenchements) ----
    print("\n--- Phase 0 : REPOS ---")
    print("Ne montre AUCUNE main pendant le test (garde les mains hors cadre).")
    bip(500, 150)
    h.neutral(args.repos)
    false_starts = [
        e for e in h.bus.recent(200)
        if e.get("type") == "gesture_event" and e.get("event") in START_EVENTS
    ]
    false_count = len(false_starts)
    print(f"Faux declenchements : {false_count} en {args.repos:.0f} s")
    bip(900, 120)

    # ---- Phase 1 : main ouverte ----
    print("\n--- Phase 1 : MAIN OUVERTE (ouvre le menu) ---")
    print("A chaque bip : montre ta main OUVERTE, paume face camera, doigts ecartes, ~1 s, puis relache.")
    open_results: list[tuple[bool, int | None]] = []
    for i in range(1, args.essais + 1):
        input(f"Essai {i}/{args.essais} — appuie sur Entree, puis montre la main ouverte au bip...")
        h.raw_target, h.raw_first_ts = "open", None
        bip(760, 120)
        ok, lat = h.wait_event("OPEN_PALM_START", 5.0)
        open_results.append((ok, lat))
        print(f"   -> {'DETECTE' if ok else 'NON DETECTE'}" + (f" (confirmation {lat} ms)" if lat is not None else ""))
        bip(1180, 70) if ok else bip(330, 250)
        h.raw_target = None
        print("   Relache (main neutre)...")
        h.neutral(1.4)
    open_ok = sum(1 for ok, _ in open_results if ok)

    # ---- Phase 2 : pincement ----
    print("\n--- Phase 2 : PINCEMENT (selectionne) ---")
    print("Le menu est ouvert. A chaque bip : joins pouce et index (pincement), maintiens ~0,6 s, puis rouvre la main.")
    h.menu.open("test")
    sel_before = h.menu.selections
    pinch_results: list[tuple[bool, int | None]] = []
    for i in range(1, args.essais + 1):
        input(f"Essai {i}/{args.essais} — appuie sur Entree, puis pince au bip...")
        if not h.menu.menu_open:
            h.menu.open("test")
        h.raw_target, h.raw_first_ts = "pinch", None
        bip(760, 120)
        ok, lat = h.wait_event("PINCH_START", 5.0)
        pinch_results.append((ok, lat))
        print(f"   -> {'DETECTE' if ok else 'NON DETECTE'}" + (f" (confirmation {lat} ms)" if lat is not None else ""))
        bip(1180, 70) if ok else bip(330, 250)
        h.raw_target = None
        h.neutral(0.7)  # maintien
        h.raw_target, h.raw_first_ts = "open", None
        print("   Rouvre la main pour relacher le pincement...")
        end = time.perf_counter() + 1.6
        while time.perf_counter() < end:
            events, _ = h.step()
            if any(e.type == "PINCH_END" for e in events):
                break
        h.raw_target = None
        h.neutral(0.7)
    pinch_ok = sum(1 for ok, _ in pinch_results if ok)
    selections = h.menu.selections - sel_before
    print(f"Selections declenchees par pincement : {selections}")

    # ---- Phase 3 : fermeture poing puis main retirée ----
    print("\n--- Phase 3 : FERMETURE DU MENU ---")
    h.menu.open("test")
    input("Appuie sur Entree, puis fais un POING ferme au bip et maintiens ~0,7 s...")
    h.raw_target, h.raw_first_ts = "fist", None
    bip(760, 120)
    fist_ok, fist_lat = h.wait_event("FIST_START", 6.0)
    fist_closed = fist_ok and not h.menu.menu_open
    print(f"   Poing -> {'DETECTE' if fist_ok else 'NON DETECTE'} (fermeture menu : {'OUI' if fist_closed else 'NON'})")
    h.raw_target = None
    h.neutral(1.5)

    h.menu.open("test")
    input("Appuie sur Entree, montre brievement ta main puis RETIRE-LA completement du cadre...")
    bip(760, 120)
    lost_ok, _ = h.wait_event("HAND_LOST", 10.0)
    lost_closed = lost_ok and not h.menu.menu_open
    print(f"   Main retiree -> {'DETECTEE' if lost_ok else 'NON DETECTEE'} (fermeture menu : {'OUI' if lost_closed else 'NON'})")

    fps = h.fps()
    h.close()

    # ---- Analyse ----
    def lat_stats(results: list[tuple[bool, int | None]]) -> tuple[float | None, float | None, float | None]:
        lats = [lat for ok, lat in results if ok and lat is not None]
        if not lats:
            return None, None, None
        return float(statistics.median(lats)), float(min(lats)), float(max(lats))

    open_med, open_min, open_max = lat_stats(open_results)
    pinch_med, pinch_min, pinch_max = lat_stats(pinch_results)
    proc_sorted = sorted(h.proc_ms)
    proc_avg = statistics.mean(proc_sorted) if proc_sorted else 0.0
    proc_p95 = proc_sorted[int(len(proc_sorted) * 0.95)] if proc_sorted else 0.0
    false_per_min = false_count / (args.repos / 60.0) if args.repos > 0 else 0.0

    checks = {
        "Detection main ouverte >= 95 %": pct(open_ok, args.essais) >= 95.0,
        "Detection pincement >= 95 %": pct(pinch_ok, args.essais) >= 95.0,
        "Faux declenchements < 1/min": false_per_min < 1.0,
        "Cadence >= 24 analyses/s": fps >= 24.0,
        "Latence de traitement < 100 ms (p95)": proc_p95 < 100.0,
        "Fermeture par poing": fist_closed,
        "Fermeture par main retiree": lost_closed,
    }
    verdict = "CONFORME" if all(checks.values()) else "NON CONFORME"

    def fmt(v: float | None, unit: str = " ms") -> str:
        return "–" if v is None else f"{v:.0f}{unit}"

    lines = [
        "# Rapport de test des gestes — Stanley",
        "",
        f"- Date : {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}",
        f"- Camera : {h.cap.backend_name} {h.cap.actual_width}x{h.cap.actual_height}",
        f"- Seuils pincement : entree < {h.gs.pinch_enter_ratio} / sortie > {h.gs.pinch_exit_ratio}",
        f"- Main ouverte : >= {h.gs.min_open_fingers} doigts, paume exigee = {h.gs.require_palm_facing}",
        f"- Essais par geste : {args.essais} — repos : {args.repos:.0f} s",
        "",
        "## Resultats",
        "",
        "| Indicateur | Mesure | Seuil | Statut |",
        "|---|---|---|---|",
        f"| Detection main ouverte | {open_ok}/{args.essais} ({pct(open_ok, args.essais):.0f} %) | >= 95 % | {'OK' if checks['Detection main ouverte >= 95 %'] else 'ECHEC'} |",
        f"| Detection pincement | {pinch_ok}/{args.essais} ({pct(pinch_ok, args.essais):.0f} %) | >= 95 % | {'OK' if checks['Detection pincement >= 95 %'] else 'ECHEC'} |",
        f"| Faux declenchements (repos) | {false_count} en {args.repos:.0f} s ({false_per_min:.1f}/min) | < 1/min | {'OK' if checks['Faux declenchements < 1/min'] else 'ECHEC'} |",
        f"| Cadence d'analyse | {fps:.1f} images/s | >= 24/s | {'OK' if checks['Cadence >= 24 analyses/s'] else 'ECHEC'} |",
        f"| Latence de traitement (moy / p95) | {proc_avg:.1f} / {proc_p95:.1f} ms | p95 < 100 ms | {'OK' if checks['Latence de traitement < 100 ms (p95)'] else 'ECHEC'} |",
        f"| Confirmation main ouverte (med / min / max) | {fmt(open_med)} / {fmt(open_min)} / {fmt(open_max)} | 150-250 ms | info |",
        f"| Confirmation pincement (med / min / max) | {fmt(pinch_med)} / {fmt(pinch_min)} / {fmt(pinch_max)} | ~150 ms + approche | info |",
        f"| Selections par pincement | {selections} | = nb de pincements detectes | info |",
        f"| Fermeture par poing | {'OUI' if fist_closed else 'NON'} | obligatoire | {'OK' if checks['Fermeture par poing'] else 'ECHEC'} |",
        f"| Fermeture par main retiree | {'OUI' if lost_closed else 'NON'} | obligatoire | {'OK' if checks['Fermeture par main retiree'] else 'ECHEC'} |",
        "",
        f"## Verdict : {verdict}",
        "",
        "Note : la latence de confirmation inclut volontairement la duree de maintien",
        "(~150-250 ms) qui filtre les faux mouvements. La latence de traitement mesure",
        "le temps camera -> evenement (inférence + machine d'etats).",
        "",
    ]
    report_dir = DATA_DIR / "rapports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"rapport-gestes-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 64)
    print(f"VERDICT : {verdict}")
    for name, ok in checks.items():
        print(f"  [{'OK' if ok else 'ECHEC'}] {name}")
    print(f"Rapport ecrit : {report_path}")
    print("=" * 64)
    return 0 if verdict == "CONFORME" else 2


if __name__ == "__main__":
    raise SystemExit(main())
