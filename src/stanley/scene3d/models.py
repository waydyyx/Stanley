"""Modèles 3D détaillés et validation de définitions JSON.

Aucun code n'est exécuté depuis les définitions : seules des primitives et des
transformations finies sont acceptées. Les pièces restent des objets nommés du
groupe, modifiables individuellement (couleur, position, taille).
"""

from __future__ import annotations

import math
from typing import Any

MAX_MODEL_PARTS = 160
ALLOWED_KINDS = ("box", "sphere", "cylinder", "cone", "plane", "torus")


def _num(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _vec3(value: Any, default: list[float]) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return list(default)
    return [_num(v, default[i]) for i, v in enumerate(value)]


def part_bbox(part: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Boîte englobante approximative d'une pièce (rotation ignorée)."""
    pos = _vec3(part.get("position"), [0.0, 0.0, 0.0])
    size = _vec3(part.get("size"), [1.0, 1.0, 1.0])
    scale = _vec3(part.get("scale"), [1.0, 1.0, 1.0])
    half = [abs(size[i] * scale[i]) / 2.0 for i in range(3)]
    return [pos[i] - half[i] for i in range(3)], [pos[i] + half[i] for i in range(3)]


def _overlap(a: dict[str, Any], b: dict[str, Any]) -> tuple[list[float], float, float]:
    amin, amax = part_bbox(a)
    bmin, bmax = part_bbox(b)
    overlap = [max(0.0, min(amax[i], bmax[i]) - max(amin[i], bmin[i])) for i in range(3)]
    volume = overlap[0] * overlap[1] * overlap[2]
    va = max(1e-9, math.prod(max(1e-6, abs(_num(a.get("size", [1, 1, 1])[i], 1.0))) for i in range(3)))
    vb = max(1e-9, math.prod(max(1e-6, abs(_num(b.get("size", [1, 1, 1])[i], 1.0))) for i in range(3)))
    ratio = volume / max(1e-9, min(va, vb))
    return overlap, volume, ratio, va, vb


def _touches(a: dict[str, Any], b: dict[str, Any], tol: float = 0.12) -> bool:
    amin, amax = part_bbox(a)
    bmin, bmax = part_bbox(b)
    # Contact ou léger recouvrement sur les trois axes, tolérance de joint.
    return all(amin[i] <= bmax[i] + tol and bmin[i] <= amax[i] + tol for i in range(3))


def validate_model_definition(definition: Any, *, max_parts: int = MAX_MODEL_PARTS) -> dict[str, Any]:
    """Valide une définition JSON de modèle sans exécuter de code.

    Retourne un rapport détaillé. ``valid`` est faux pour une définition
    incohérente, trop volumineuse, avec pièces flottantes ou chevauchements
    majeurs. Les intersections mineures de joints sont signalées en avertissement.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if isinstance(definition, dict):
        parts = definition.get("parts")
    elif isinstance(definition, list):
        parts = definition
    else:
        parts = None
    if not isinstance(parts, list) or not parts:
        return {
            "valid": False,
            "errors": ["definition_sans_pieces"],
            "warnings": [],
            "part_count": 0,
            "floating": [],
            "intersections": [],
        }
    if len(parts) > max_parts:
        errors.append(f"trop_de_pieces:{len(parts)}>{max_parts}")
    clean: list[dict[str, Any]] = []
    names: set[str] = set()
    for idx, raw in enumerate(parts[: max_parts + 1]):
        if not isinstance(raw, dict):
            errors.append(f"piece_non_objet:{idx}")
            continue
        kind = str(raw.get("kind", "box")).strip().lower()
        if kind not in ALLOWED_KINDS:
            errors.append(f"forme_inconnue:{idx}:{kind}")
            continue
        name = str(raw.get("suffix") or raw.get("name") or f"piece_{idx}").strip()[:48]
        if not name:
            errors.append(f"piece_sans_nom:{idx}")
            continue
        if name in names:
            errors.append(f"nom_piece_duplique:{name}")
            continue
        names.add(name)
        pos = raw.get("position", [0, 0, 0])
        size = raw.get("size", [1, 1, 1])
        rot = raw.get("rotation", [0, 0, 0])
        scale = raw.get("scale", [1, 1, 1])
        for label, vec in (("position", pos), ("size", size), ("rotation", rot), ("scale", scale)):
            if not isinstance(vec, (list, tuple)) or len(vec) != 3:
                errors.append(f"{label}_invalide:{idx}")
            elif any(not math.isfinite(_num(v, float("nan"))) for v in vec):
                errors.append(f"{label}_non_fini:{idx}")
        if isinstance(size, (list, tuple)) and len(size) == 3 and any(abs(_num(v, 0)) <= 1e-6 for v in size):
            errors.append(f"taille_nulle:{idx}")
        if isinstance(scale, (list, tuple)) and len(scale) == 3 and any(_num(v, 0) <= 0 for v in scale):
            errors.append(f"echelle_invalide:{idx}")
        if isinstance(pos, (list, tuple)) and len(pos) == 3 and any(abs(_num(v, 0)) > 1000 for v in pos):
            errors.append(f"position_hors_limites:{idx}")
        clean.append(
            {
                "kind": kind,
                "suffix": name,
                "position": _vec3(pos, [0.0, 0.0, 0.0]),
                "rotation": _vec3(rot, [0.0, 0.0, 0.0]),
                "scale": _vec3(scale, [1.0, 1.0, 1.0]),
                "size": _vec3(size, [1.0, 1.0, 1.0]),
                "color": raw.get("color"),
                "material": raw.get("material") if isinstance(raw.get("material"), dict) else {},
                "parent": raw.get("parent"),
            }
        )
    floating: list[str] = []
    intersections: list[dict[str, Any]] = []
    if not errors:
        # Connectivité globale : chaque composante de pièces jointives doit
        # toucher le sol (l'ordre de déclaration des pièces est libre).
        parent = list(range(len(clean)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

        for i in range(len(clean)):
            for j in range(i + 1, len(clean)):
                if _touches(clean[i], clean[j]):
                    union(i, j)
        grounded: set[int] = set()
        for i, part in enumerate(clean):
            amin, _ = part_bbox(part)
            if amin[1] <= 0.15:
                grounded.add(find(i))
        for i, part in enumerate(clean):
            if find(i) not in grounded:
                floating.append(part["suffix"])
        for i in range(len(clean)):
            for j in range(i + 1, len(clean)):
                overlap, volume, ratio, va, vb = _overlap(clean[i], clean[j])
                if volume > 1e-9:
                    contained_detail = min(va, vb) <= 0.25 * max(va, vb)
                    if ratio > 0.65 and not contained_detail:
                        errors.append(f"intersection_majeure:{clean[i]['suffix']}:{clean[j]['suffix']}")
                    elif ratio > 0.25 and not contained_detail:
                        intersections.append(
                            {
                                "a": clean[i]["suffix"],
                                "b": clean[j]["suffix"],
                                "ratio": round(ratio, 3),
                                "depth": [round(v, 4) for v in overlap],
                            }
                        )
        if floating:
            errors.append("pieces_flottantes:" + ",".join(floating[:8]))
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "part_count": len(clean),
        "floating": floating,
        "intersections": intersections,
        "parts": clean,
    }


def _part(kind: str, suffix: str, position: list[float], size: list[float], color: str | None = None, **extra: Any) -> dict[str, Any]:
    item: dict[str, Any] = {"kind": kind, "suffix": suffix, "position": position, "size": size, "color": color}
    item.update(extra)
    return item


def _house(main_color: str | None) -> list[dict[str, Any]]:
    mur = main_color or "#e8dccb"
    toit = "#9f3f2a"
    bois = "#6b4423"
    vitre = "#9adcf5"
    cadre = "#f3ede2"
    pierre = "#9aa3ad"
    parts = [
        _part("box", "fondations", [0, 0.12, 0], [3.8, 0.24, 3.2], pierre),
        _part("box", "murs", [0, 1.48, 0], [3.3, 2.5, 2.7], mur),
        _part("box", "angle_gauche", [-1.62, 1.48, 0], [0.18, 2.5, 2.82], cadre),
        _part("box", "angle_droit", [1.62, 1.48, 0], [0.18, 2.5, 2.82], cadre),
        _part("box", "pignon_avant", [0, 3.05, 1.31], [2.4, 0.7, 0.18], mur),
        _part("box", "pignon_arriere", [0, 3.05, -1.31], [2.4, 0.7, 0.18], mur),
        # Chaque versant monte vers le centre; les anciens signes donnaient un toit en V.
        _part("box", "toit_pan_gauche", [-0.86, 3.42, 0], [2.05, 0.16, 3.05], toit, rotation=[0, 0, 35]),
        _part("box", "toit_pan_droit", [0.86, 3.42, 0], [2.05, 0.16, 3.05], toit, rotation=[0, 0, -35]),
        _part("box", "toit_faitage", [0, 3.76, 0], [0.22, 0.5, 3.12], "#7c2f20"),
        # Porte, cadre et poignée
        _part("box", "porte_cadre", [0, 1.22, 1.36], [1.0, 2.12, 0.1], cadre),
        _part("box", "porte", [0, 1.18, 1.42], [0.82, 1.96, 0.12], bois),
        _part("box", "porte_panneau_haut", [0, 1.62, 1.49], [0.58, 0.62, 0.04], "#7d5530"),
        _part("box", "porte_panneau_bas", [0, 0.78, 1.49], [0.58, 0.62, 0.04], "#7d5530"),
        _part("sphere", "porte_poignee", [0.29, 1.16, 1.52], [0.12, 0.12, 0.14], "#d9b24c", material={"metalness": 0.85, "roughness": 0.25}),
        # Fenêtres : cadre + vitre, avant et côté
        _part("box", "fenetre_cadre", [-1.05, 1.72, 1.38], [0.92, 0.92, 0.1], cadre),
        _part("box", "fenetre_vitre", [-1.05, 1.72, 1.44], [0.7, 0.7, 0.05], vitre, material={"opacity": 0.72, "roughness": 0.12, "metalness": 0.15}),
        _part("box", "fenetre_meneau_vertical", [-1.05, 1.72, 1.48], [0.06, 0.72, 0.05], cadre),
        _part("box", "fenetre_meneau_horizontal", [-1.05, 1.72, 1.48], [0.72, 0.06, 0.05], cadre),
        _part("box", "fenetre_droite_cadre", [1.05, 1.72, 1.38], [0.92, 0.92, 0.1], cadre),
        _part("box", "fenetre_droite_vitre", [1.05, 1.72, 1.44], [0.7, 0.7, 0.05], vitre, material={"opacity": 0.72, "roughness": 0.12, "metalness": 0.15}),
        _part("box", "fenetre_cote_cadre", [1.72, 1.72, 0.35], [0.1, 0.92, 0.92], cadre),
        _part("box", "fenetre_cote_vitre", [1.78, 1.72, 0.35], [0.05, 0.7, 0.7], vitre, material={"opacity": 0.72, "roughness": 0.12, "metalness": 0.15}),
        # Cheminée
        _part("box", "cheminee", [1.0, 3.55, -0.55], [0.48, 1.35, 0.48], "#8a5a44"),
        _part("box", "cheminee_bord", [1.0, 4.25, -0.55], [0.62, 0.12, 0.62], pierre),
        # Marches
        _part("box", "marche_1", [0, 0.14, 1.88], [1.35, 0.16, 0.55], pierre),
        _part("box", "marche_2", [0, 0.32, 1.66], [1.15, 0.16, 0.36], pierre),
        # Jardin
        _part("plane", "jardin", [0, 0.01, 0], [5.8, 0.02, 4.6], "#4f9a55", rotation=[-90, 0, 0]),
        _part("sphere", "buisson", [-1.95, 0.36, 1.75], [0.72, 0.72, 0.72], "#3c7f45"),
        _part("sphere", "buisson_fleurs", [-1.62, 0.5, 1.88], [0.28, 0.28, 0.28], "#e86a92"),
        _part("cylinder", "jardin_tronc", [1.92, 0.68, 1.62], [0.22, 1.36, 0.22], "#76502f"),
        _part("cylinder", "jardin_branche_gauche", [1.72, 1.18, 1.62], [0.12, 0.66, 0.12], "#76502f", rotation=[0, 0, -40]),
        _part("cylinder", "jardin_branche_droite", [2.12, 1.24, 1.62], [0.12, 0.72, 0.12], "#76502f", rotation=[0, 0, 40]),
        _part("sphere", "jardin_feuillage_bas", [1.92, 1.55, 1.62], [0.84, 0.84, 0.84], "#348a4e"),
        _part("sphere", "jardin_feuillage_gauche", [1.52, 1.8, 1.62], [0.64, 0.64, 0.64], "#3e9952"),
        _part("sphere", "jardin_feuillage_droit", [2.32, 1.82, 1.62], [0.64, 0.64, 0.64], "#3e9952"),
        _part("sphere", "jardin_feuillage_haut", [1.95, 2.14, 1.62], [0.65, 0.7, 0.65], "#348a4e"),
    ]
    return parts


def _person(main_color: str | None) -> list[dict[str, Any]]:
    peau = "#e0ac82"
    cheveux = "#3a2a20"
    haut = main_color or "#2e7dd1"
    pantalon = "#35465e"
    chaussures = "#2b2b2b"
    parts = [
        # Jambes, pieds, chaussures
        _part("box", "jambe_gauche", [-0.22, 0.78, 0], [0.3, 1.22, 0.32], pantalon),
        _part("box", "jambe_droite", [0.22, 0.78, 0], [0.3, 1.22, 0.32], pantalon),
        _part("box", "pied_gauche", [-0.22, 0.14, 0.08], [0.32, 0.2, 0.52], peau),
        _part("box", "pied_droit", [0.22, 0.14, 0.08], [0.32, 0.2, 0.52], peau),
        _part("box", "chaussure_gauche", [-0.22, 0.06, 0.12], [0.36, 0.12, 0.6], chaussures),
        _part("box", "chaussure_droite", [0.22, 0.06, 0.12], [0.36, 0.12, 0.6], chaussures),
        _part("box", "ceinture", [0, 1.42, 0], [0.66, 0.12, 0.38], "#5a3d2b"),
        # Torse et vêtements
        _part("box", "torse", [0, 1.92, 0], [0.78, 1.02, 0.44], haut),
        _part("box", "col", [0, 2.46, 0], [0.42, 0.12, 0.36], "#f3f4f6"),
        _part("box", "poche_poitrine", [0.2, 2.04, 0.235], [0.2, 0.18, 0.03], "#1f5fa6"),
        # Bras, manches, mains
        _part("box", "manche_gauche", [-0.55, 2.16, 0], [0.24, 0.5, 0.3], haut),
        _part("box", "manche_droite", [0.55, 2.16, 0], [0.24, 0.5, 0.3], haut),
        _part("box", "bras_gauche", [-0.55, 1.72, 0], [0.2, 0.56, 0.24], peau),
        _part("box", "bras_droit", [0.55, 1.72, 0], [0.2, 0.56, 0.24], peau),
        _part("sphere", "main_gauche", [-0.55, 1.36, 0.02], [0.24, 0.28, 0.2], peau),
        _part("sphere", "main_droite", [0.55, 1.36, 0.02], [0.24, 0.28, 0.2], peau),
        # Cou, tête et visage
        _part("cylinder", "cou", [0, 2.55, 0], [0.26, 0.22, 0.26], peau),
        _part("sphere", "tete", [0, 2.98, 0], [0.68, 0.78, 0.66], peau),
        _part("sphere", "cheveux", [0, 3.38, -0.04], [0.66, 0.22, 0.66], cheveux),
        _part("sphere", "oreille_gauche", [-0.34, 2.98, 0], [0.12, 0.18, 0.1], peau),
        _part("sphere", "oreille_droite", [0.34, 2.98, 0], [0.12, 0.18, 0.1], peau),
        _part("sphere", "oeil_gauche", [-0.13, 3.05, 0.31], [0.12, 0.1, 0.06], "#ffffff"),
        _part("sphere", "oeil_droit", [0.13, 3.05, 0.31], [0.12, 0.1, 0.06], "#ffffff"),
        _part("sphere", "iris_gauche", [-0.13, 3.05, 0.34], [0.065, 0.065, 0.04], "#2b4c7e"),
        _part("sphere", "iris_droit", [0.13, 3.05, 0.34], [0.065, 0.065, 0.04], "#2b4c7e"),
        _part("cone", "nez", [0, 2.95, 0.36], [0.11, 0.18, 0.14], peau, rotation=[90, 0, 0]),
        _part("box", "bouche", [0, 2.82, 0.325], [0.2, 0.045, 0.04], "#9f4f54"),
    ]
    return parts


def _tree(main_color: str | None) -> list[dict[str, Any]]:
    bark = "#76502f"
    bark_light = "#967044"
    leaves = main_color or "#287b3d"
    leaves_light = "#398f49"
    return [
        # Racines visibles et tronc en deux sections pour casser la silhouette droite.
        _part("cylinder", "racine_gauche", [-0.23, 0.13, 0], [0.16, 0.26, 0.16], bark, rotation=[0, 0, -48]),
        _part("cylinder", "racine_droite", [0.23, 0.13, 0], [0.16, 0.26, 0.16], bark, rotation=[0, 0, 48]),
        _part("cylinder", "racine_avant", [0, 0.13, 0.23], [0.16, 0.26, 0.16], bark, rotation=[48, 0, 0]),
        _part("cylinder", "racine_arriere", [0, 0.13, -0.23], [0.16, 0.26, 0.16], bark, rotation=[-48, 0, 0]),
        _part("cylinder", "tronc_bas", [0, 1.02, 0], [0.36, 2.04, 0.36], bark, material={"roughness": 0.92}),
        _part("cylinder", "tronc_haut", [0, 1.92, 0], [0.25, 1.12, 0.25], bark_light),
        # Branches qui sortent du tronc sous la couronne.
        _part("cylinder", "branche_gauche", [-0.28, 1.95, 0], [0.18, 0.86, 0.18], bark, rotation=[0, 0, -52]),
        _part("cylinder", "branche_droite", [0.28, 2.04, 0], [0.18, 0.92, 0.18], bark, rotation=[0, 0, 52]),
        _part("cylinder", "branche_avant", [0, 2.12, 0.28], [0.16, 0.76, 0.16], bark, rotation=[52, 0, 0]),
        _part("cylinder", "branche_arriere", [0, 2.12, -0.28], [0.16, 0.76, 0.16], bark, rotation=[-52, 0, 0]),
        # Trois niveaux de feuillage, plus quatre bouquets latéraux.
        _part("cone", "couronne_basse", [0, 2.68, 0], [2.25, 1.3, 2.25], leaves),
        _part("cone", "couronne_milieu", [0, 3.48, 0], [1.72, 1.0, 1.72], leaves_light),
        _part("cone", "couronne_haute", [0, 4.12, 0], [1.12, 0.82, 1.12], leaves),
        _part("sphere", "feuillage_gauche", [-0.96, 2.72, 0], [0.62, 0.62, 0.62], leaves_light),
        _part("sphere", "feuillage_droit", [0.96, 2.72, 0], [0.62, 0.62, 0.62], leaves_light),
        _part("sphere", "feuillage_avant", [0, 2.72, 0.96], [0.62, 0.62, 0.62], leaves_light),
        _part("sphere", "feuillage_arriere", [0, 2.72, -0.96], [0.62, 0.62, 0.62], leaves_light),
        # Deux marques de bois pour donner du relief au tronc.
        _part("sphere", "noeud_bas", [0.12, 0.72, 0.17], [0.09, 0.13, 0.05], "#493321"),
        _part("sphere", "noeud_haut", [-0.1, 1.3, 0.17], [0.07, 0.1, 0.05], "#493321"),
    ]


def _cliff() -> list[dict[str, Any]]:
    rock = "#706b60"
    light = "#918a7b"
    dark = "#4e514c"
    parts = [
        _part("box", "socle_roche", [0, 0.24, 0], [5.6, 0.48, 2.7], "#625e54"),
        _part("box", "paroi_basse", [0, 1.24, 0], [5.0, 1.52, 2.25], rock),
        _part("box", "paroi_mediane", [-0.28, 2.75, 0], [4.15, 1.5, 1.98], light),
        _part("box", "paroi_haute", [0.38, 4.18, 0], [3.05, 1.36, 1.72], "#7b776d"),
        _part("box", "strate_basse", [0, 1.91, 0.02], [4.7, 0.14, 2.3], "#474d49"),
        _part("box", "strate_mediane", [-0.26, 3.48, 0.03], [3.85, 0.14, 2.02], "#555950"),
        _part("box", "rebord_gauche", [-2.22, 2.06, 0.1], [0.65, 0.24, 2.3], "#827d70"),
        _part("box", "rebord_droit", [1.76, 3.62, 0.05], [0.8, 0.24, 2.0], "#a09989"),
        _part("sphere", "eboulis_gauche", [-2.62, 0.38, 0.24], [1.05, 0.76, 1.05], light),
        _part("sphere", "eboulis_centre", [2.45, 0.34, 0.42], [0.9, 0.68, 0.92], rock),
        _part("sphere", "eboulis_droit", [2.82, 0.3, -0.5], [0.72, 0.6, 0.75], "#827d70"),
        _part("box", "fissure_gauche", [-0.78, 2.74, 1.01], [0.12, 1.18, 0.06], dark, rotation=[0, 0, 12]),
        _part("box", "fissure_droite", [0.72, 3.96, 0.82], [0.1, 0.8, 0.06], dark, rotation=[0, 0, -18]),
        _part("cone", "rocher_pointu", [1.05, 4.0, -0.72], [1.15, 1.45, 1.0], "#817b6e", rotation=[0, 0, -8]),
    ]
    return parts


def _river() -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    centers = [0.0, 0.6, 1.05, 0.55, -0.4, -1.0, -0.45]
    river_z = (-8.1, -5.4, -2.7, 0.0, 2.7, 5.4, 8.1)
    for idx, (x, z) in enumerate(zip(centers, river_z, strict=True)):
        parts.append(_part(
            "box", f"eau_{idx + 1}", [x, 0.055, float(z)], [2.0, 0.1, 2.7], "#318eae",
            material={"opacity": 0.88, "metalness": 0.12, "roughness": 0.22, "emissive": "#0b3442", "emissive_intensity": 0.15},
        ))
        parts.append(_part("box", f"berge_gauche_{idx + 1}", [x - 1.28, 0.14, float(z)], [0.48, 0.28, 2.7], "#8c826d"))
        parts.append(_part("box", f"berge_droite_{idx + 1}", [x + 1.28, 0.14, float(z)], [0.48, 0.28, 2.7], "#776f60"))
    for idx, (x, z, size) in enumerate([
        (-1.5, -6.4, 0.52), (1.7, -4.1, 0.44), (2.1, -0.8, 0.58),
        (-0.9, 2.2, 0.48), (-2.0, 5.4, 0.55), (0.25, 7.5, 0.42),
    ]):
        parts.append(_part("sphere", f"galet_{idx + 1}", [x, 0.2, z], [size, size * 0.65, size * 0.9], "#b0a58e"))
    return parts


def _campfire() -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [
        _part("cylinder", "foyer", [0, 0.06, 0], [2.1, 0.12, 2.1], "#514e48"),
        _part("box", "buche_gauche", [-0.08, 0.2, -0.1], [1.5, 0.18, 0.2], "#68462e", rotation=[0, 45, 0]),
        _part("box", "buche_droite", [0.08, 0.21, 0.1], [1.5, 0.18, 0.2], "#805332", rotation=[0, -45, 0]),
        _part("cone", "flamme_principale", [0, 0.76, 0], [0.7, 1.28, 0.7], "#f06a22", material={"emissive": "#e94f14", "emissive_intensity": 1.8}),
        _part("cone", "flamme_jaune", [-0.08, 0.68, 0.02], [0.4, 0.92, 0.4], "#ffc247", material={"emissive": "#ff9b24", "emissive_intensity": 2.0}),
        _part("cone", "flamme_rouge", [0.2, 0.55, -0.1], [0.34, 0.7, 0.34], "#d94420", material={"emissive": "#cf3614", "emissive_intensity": 1.5}),
    ]
    for idx in range(8):
        angle = idx * math.tau / 8
        parts.append(_part(
            "sphere", f"pierre_{idx + 1}", [math.cos(angle) * 1.0, 0.22, math.sin(angle) * 1.0],
            [0.42, 0.34, 0.42], "#827d70",
        ))
    for idx, x in enumerate((-0.32, 0.28)):
        parts.append(_part(
            "sphere", f"braise_{idx + 1}", [x, 0.34, 0.16], [0.15, 0.12, 0.15], "#ffb03d",
            material={"emissive": "#ff6a1a", "emissive_intensity": 1.5},
        ))
    return parts


def _mountain(main_color: str | None = None) -> list[dict[str, Any]]:
    rock = main_color or "#6e6a62"
    rock_dark = "#53514b"
    rock_light = "#8a8478"
    grass = "#4e7a47"
    grass_dark = "#3e643a"
    snow = "#eef3f7"
    snow_mat = {"roughness": 0.88, "metalness": 0.02}
    rock_mat = {"roughness": 0.94, "metalness": 0.04}
    bark = "#68482c"
    pine = "#265c34"
    pine_light = "#317341"
    parts: list[dict[str, Any]] = [
        # Contreforts herbeux et socle rocheux large ancrés au sol (y = 0)
        _part("cylinder", "plateau_herbe", [0.0, 0.2, 0.0], [11.6, 0.4, 11.6], grass, material={"roughness": 0.95}),
        _part("cylinder", "socle_roche_ouest", [-2.6, 0.35, 0.8], [5.8, 0.7, 5.8], grass_dark, material={"roughness": 0.95}),
        _part("cylinder", "socle_roche_est", [2.7, 0.32, -0.5], [5.2, 0.64, 5.2], rock_dark, material=rock_mat),
        # Pic principal + calotte neigeuse
        _part("cone", "pic_principal", [0.0, 3.85, -0.3], [6.6, 7.1, 6.6], rock, material=rock_mat),
        _part("cone", "neige_pic_principal", [0.0, 6.25, -0.3], [2.4, 2.5, 2.4], snow, material=snow_mat),
        # Pic secondaire gauche + neige
        _part("cone", "pic_gauche", [-2.75, 2.75, -0.9], [4.5, 4.9, 4.5], rock_dark, material=rock_mat),
        _part("cone", "neige_pic_gauche", [-2.75, 4.45, -0.9], [1.65, 1.7, 1.65], snow, material=snow_mat),
        # Pic secondaire droit + neige
        _part("cone", "pic_droit", [2.55, 2.45, 0.75], [4.2, 4.3, 4.2], rock_light, material=rock_mat),
        _part("cone", "neige_pic_droit", [2.55, 3.95, 0.75], [1.5, 1.5, 1.5], snow, material=snow_mat),
        # Éperon rocheux avant et crête arrière pour casser la symétrie
        _part("cone", "eperon_avant", [-0.65, 1.9, 2.1], [3.4, 3.2, 3.4], rock_light, material=rock_mat),
        _part("cone", "crete_arriere", [0.95, 2.25, -2.5], [3.6, 3.9, 3.6], rock_dark, material=rock_mat),
        # Éboulis et rochers au pied
        _part("sphere", "rocher_1", [-3.8, 0.42, 2.3], [1.1, 0.84, 0.95], rock_light, material=rock_mat),
        _part("sphere", "rocher_2", [-1.9, 0.36, 3.6], [0.9, 0.72, 0.85], rock, material=rock_mat),
        _part("sphere", "rocher_3", [1.8, 0.4, 3.1], [1.0, 0.8, 0.9], rock_dark, material=rock_mat),
        _part("sphere", "rocher_4", [3.9, 0.35, 1.9], [0.85, 0.7, 0.78], rock_light, material=rock_mat),
        _part("sphere", "rocher_5", [0.3, 0.34, 4.1], [0.75, 0.68, 0.72], rock, material=rock_mat),
        _part("sphere", "rocher_6", [-4.3, 0.36, -1.6], [0.95, 0.72, 0.9], rock_dark, material=rock_mat),
    ]
    # Sapins de piémont pour l'échelle et le relief
    pines = [
        (-4.2, 1.2, 1.0),
        (-3.1, 3.0, 0.85),
        (-1.1, 4.2, 0.95),
        (1.2, 4.0, 0.8),
        (3.4, 2.9, 0.92),
        (4.3, 0.6, 1.05),
    ]
    for idx, (x, z, s) in enumerate(pines, start=1):
        base_y = 0.4
        trunk_h = 0.75 * s
        parts.append(_part("cylinder", f"sapin_tronc_{idx}", [x, base_y + trunk_h / 2, z], [0.16 * s, trunk_h, 0.16 * s], bark))
        parts.append(_part("cone", f"sapin_bas_{idx}", [x, base_y + trunk_h + 0.45 * s, z], [1.0 * s, 1.1 * s, 1.0 * s], pine))
        parts.append(_part("cone", f"sapin_haut_{idx}", [x, base_y + trunk_h + 1.0 * s, z], [0.72 * s, 0.9 * s, 0.72 * s], pine_light))
    return parts


def build_detailed_template(template: str, main_color: str | None = None) -> list[dict[str, Any]] | None:
    tpl = template.strip().lower()
    if tpl in ("maison", "house"):
        return _house(main_color)
    if tpl in ("bonhomme", "personne", "humain", "person", "human"):
        return _person(main_color)
    if tpl in ("arbre", "tree", "sapin", "plante", "vegetal", "végétal"):
        return _tree(main_color)
    if tpl in ("montagne", "montagnes", "mountain", "mountains", "massif", "colline", "volcan"):
        return _mountain(main_color)
    if tpl in ("falaise", "cliff", "paroi_rocheuse"):
        return _cliff()
    if tpl in ("riviere", "rivière", "river", "ruisseau", "stream"):
        return _river()
    if tpl in ("feu_de_camp", "campfire", "foyer"):
        return _campfire()
    return None


def build_extra_details(template: str, existing_suffixes: set[str]) -> list[dict[str, Any]]:
    """Détails ajoutables à un modèle existant sans le recréer."""
    tpl = template.strip().lower()
    extras: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    if tpl in ("maison", "house"):
        candidates = [
            _part("box", "auvent_porte", [0, 2.48, 1.52], [1.3, 0.1, 0.55], "#e7d9c5", rotation=[10, 0, 0]),
            _part("box", "boite_aux_lettres", [0.95, 1.02, 1.5], [0.32, 0.36, 0.18], "#b33a3a"),
            _part("cylinder", "lampadaire", [-1.45, 1.28, 1.48], [0.1, 0.5, 0.1], "#2f3640"),
            _part("sphere", "lampe_jardin", [-1.45, 1.58, 1.48], [0.24, 0.24, 0.24], "#ffe08a", material={"emissive": "#ffe08a", "emissive_intensity": 1.1}),
            _part("box", "cloture_basse", [0, 0.32, 2.02], [3.2, 0.58, 0.08], "#f4f0e8"),
            _part("box", "portail", [0, 0.46, 2.15], [1.05, 0.8, 0.08], "#41576b"),
        ]
    elif tpl in ("bonhomme", "personne", "humain", "person", "human"):
        candidates = [
            _part("box", "veste", [0, 1.9, -0.24], [0.84, 1.04, 0.14], "#7b3f9d"),
            _part("box", "echarpe", [0, 2.48, 0.12], [0.5, 0.14, 0.32], "#d9485f"),
            _part("box", "montre", [-0.58, 1.55, 0.12], [0.12, 0.09, 0.08], "#222831"),
            _part("sphere", "bouton_1", [0, 2.17, 0.235], [0.07, 0.07, 0.04], "#f8fafc"),
            _part("sphere", "bouton_2", [0, 1.99, 0.235], [0.07, 0.07, 0.04], "#f8fafc"),
        ]
    elif tpl in ("arbre", "tree", "sapin", "plante", "vegetal", "végétal"):
        candidates = [
            _part("sphere", "detail_feuille_gauche", [-1.12, 2.45, 0.48], [0.36, 0.36, 0.36], "#4b9e50"),
            _part("sphere", "detail_feuille_droit", [1.12, 2.45, -0.48], [0.36, 0.36, 0.36], "#4b9e50"),
            _part("cylinder", "detail_branche_avant", [0, 2.18, 0.33], [0.1, 0.52, 0.1], "#76502f", rotation=[48, 0, 0]),
        ]
    elif tpl in ("montagne", "montagnes", "mountain", "mountains", "massif", "colline", "volcan"):
        candidates = [
            _part("cone", "detail_piton_est", [3.7, 1.85, -1.5], [2.4, 3.1, 2.4], "#66625a", material={"roughness": 0.94}),
            _part("cone", "detail_neige_est", [3.7, 2.95, -1.5], [0.95, 1.0, 0.95], "#eef3f7", material={"roughness": 0.88}),
            _part("box", "detail_torrent_1", [0.4, 0.42, 3.3], [0.75, 0.12, 2.3], "#3a97b8", rotation=[0, 14, 0], material={"opacity": 0.85, "roughness": 0.2}),
            _part("box", "detail_torrent_2", [0.95, 0.4, 4.9], [0.85, 0.12, 1.8], "#3a97b8", rotation=[0, -18, 0], material={"opacity": 0.85, "roughness": 0.2}),
            _part("sphere", "detail_bloc_mousse", [-2.4, 0.42, 2.55], [0.85, 0.6, 0.8], "#5d734f", material={"roughness": 0.95}),
            _part("cylinder", "detail_sapin_tronc_7", [-4.6, 0.78, 2.6], [0.16, 0.76, 0.16], "#68482c"),
            _part("cone", "detail_sapin_7", [-4.6, 1.55, 2.6], [1.05, 1.25, 1.05], "#265c34"),
            _part("cylinder", "detail_sapin_tronc_8", [4.5, 0.75, 2.1], [0.15, 0.7, 0.15], "#68482c"),
            _part("cone", "detail_sapin_8", [4.5, 1.48, 2.1], [0.95, 1.15, 0.95], "#317341"),
        ]
    for item in candidates:
        if item["suffix"] not in existing_suffixes and item["suffix"] not in {e["suffix"] for e in extras}:
            extras.append(item)
    return extras
