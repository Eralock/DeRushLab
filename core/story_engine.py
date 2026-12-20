"""Moteur de fil rouge scénaristique et d'assemblage narratif (Story Engine).

Charge ``transcript_index.json`` (et optionnellement ``audio_analysis.json``),
découpe la transcription en fenêtres glissantes pour supporter des rushes de 6h+,
sélectionne les plans via LLM (ou mode déterministe de secours) avec garde-fou
strict anti-hallucination sur les ``segment_id`` et timecodes sources, puis
produit ``story_skeleton.json`` et met à jour ``project_state.json``.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from core.audio_extract import AUDIO_ANALYSIS_FILENAME
from core.ingest import atomic_write_json, load_project_state, update_project_state
from core.transcriber import TRANSCRIPT_INDEX_FILENAME
from core.visual_analyzer import VISUAL_INDEX_FILENAME

STORY_SKELETON_FILENAME = "story_skeleton.json"


class StoryEngineError(RuntimeError):
    """Erreur levée lors de la structuration narrative."""


def _normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\s]+", " ", without_accents)


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _normalize_text(text).split() if len(tok) >= 3}


def load_story_arc_preset(templates_path: str | Path, arc_id: str) -> dict[str, Any]:
    """Charge un modèle d'arc narratif depuis ``templates/story_arcs.json``."""
    path = Path(templates_path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de templates introuvable : {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    arcs = data.get("arcs", [])
    for arc in arcs:
        if arc.get("id") == arc_id:
            return arc
    available = [str(a.get("id")) for a in arcs]
    raise StoryEngineError(
        f"Arc narratif '{arc_id}' introuvable dans {path}. Disponibles : {', '.join(available)}"
    )


def normalize_story_arc(
    story_arc: dict[str, Any],
    *,
    default_target_duration_sec: float = 180.0,
) -> dict[str, Any]:
    """Normalise un preset ``story_arcs.json`` ou un fil rouge personnalisé."""
    if "etapes" in story_arc:
        raw_steps = story_arc.get("etapes") or []
        if not raw_steps:
            raise StoryEngineError("Le fil rouge personnalisé doit contenir au moins une étape.")

        if "duree_cible_sec" in story_arc:
            target_sec = float(story_arc["duree_cible_sec"])
        elif "duree_cible_minutes" in story_arc:
            target_sec = float(story_arc["duree_cible_minutes"]) * 60.0
        else:
            target_sec = float(default_target_duration_sec)

        etapes = []
        for idx, step in enumerate(raw_steps, start=1):
            etapes.append(
                {
                    "ordre": int(step.get("ordre", idx)),
                    "nom_etape": str(step.get("nom_etape", f"Étape {idx}")),
                    "objectif_narratif": str(step.get("objectif_narratif", "")),
                    "criteres_selection": list(step.get("criteres_selection", [])),
                    "part_duree_pct": float(step.get("part_duree_pct", 100.0 / len(raw_steps))),
                }
            )
        etapes.sort(key=lambda item: item["ordre"])
        return {
            "arc_id": str(story_arc.get("arc_id", "custom")),
            "titre_projet": str(story_arc.get("titre_projet", "Projet Vidéo")),
            "duree_cible_sec": round(target_sec, 3),
            "etapes": etapes,
        }

    beats = story_arc.get("beats") or []
    if not beats:
        raise StoryEngineError("Le modèle d'arc narratif ne contient aucun beat.")

    total_weight = sum(float(b.get("weight", 0.0)) for b in beats) or float(len(beats))
    etapes = []
    for idx, beat in enumerate(beats, start=1):
        weight = float(beat.get("weight", 1.0))
        pct = round((weight / total_weight) * 100.0, 2)
        etapes.append(
            {
                "ordre": idx,
                "nom_etape": str(beat.get("label") or beat.get("role") or f"Étape {idx}"),
                "objectif_narratif": str(beat.get("description") or story_arc.get("description") or ""),
                "criteres_selection": [str(beat.get("role", "")), str(beat.get("label", ""))],
                "part_duree_pct": pct,
            }
        )

    return {
        "arc_id": str(story_arc.get("id", "preset")),
        "titre_projet": str(story_arc.get("name", "Projet Vidéo")),
        "duree_cible_sec": round(float(default_target_duration_sec), 3),
        "etapes": etapes,
    }


def create_segment_batches(
    segments: list[dict[str, Any]],
    *,
    max_segments_per_batch: int = 120,
    overlap_segments: int = 10,
) -> list[list[dict[str, Any]]]:
    """Découpe les segments en fenêtres glissantes avec chevauchement."""
    if not segments:
        return []
    batch_size = max(1, int(max_segments_per_batch))
    overlap = max(0, min(int(overlap_segments), batch_size - 1)) if batch_size > 1 else 0
    step = max(1, batch_size - overlap)

    batches: list[list[dict[str, Any]]] = []
    start = 0
    total = len(segments)
    while start < total:
        end = min(total, start + batch_size)
        batches.append(segments[start:end])
        if end >= total:
            break
        start += step
    return batches


def _score_batch_deterministically(
    batch: list[dict[str, Any]],
    etapes: list[dict[str, Any]],
    *,
    total_duration_sec: float,
    min_clip_sec: float,
    max_clip_sec: float,
    silences: list[dict[str, float]] | None = None,
    priority_keywords: list[str] | None = None,
    visual_scenes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Sélectionne et score des candidats de manière déterministe (sans LLM)."""
    candidates: list[dict[str, Any]] = []
    num_etapes = max(1, len(etapes))
    duration_ref = max(1.0, total_duration_sec)
    silence_ranges = [(float(s["start_sec"]), float(s["end_sec"])) for s in (silences or [])]
    normalized_priority = [
        _normalize_text(kw).strip() for kw in (priority_keywords or []) if _normalize_text(kw).strip()
    ]

    for seg in batch:
        seg_id = int(seg["segment_id"])
        start_sec = float(seg["start_sec"])
        end_sec = float(seg["end_sec"])
        seg_dur = max(0.0, end_sec - start_sec)
        text = str(seg.get("text", "")).strip()
        if not text:
            continue

        seg_tokens = _tokenize(text)
        rel_pos = min(1.0, max(0.0, start_sec / duration_ref))

        # Pénalité si le segment chevauche fortement une zone de silence détectée
        silence_overlap = 0.0
        for s_start, s_end in silence_ranges:
            overlap = max(0.0, min(end_sec, s_end) - max(start_sec, s_start))
            silence_overlap += overlap
        silence_ratio = min(1.0, silence_overlap / max(0.001, seg_dur))

        # Score de durée (préfère les clips dans [min_clip_sec, max_clip_sec])
        if min_clip_sec <= seg_dur <= max_clip_sec:
            dur_score = 1.0
        elif seg_dur < min_clip_sec:
            dur_score = max(0.2, seg_dur / max(0.1, min_clip_sec))
        else:
            dur_score = max(0.3, max_clip_sec / seg_dur)

        best_etape: dict[str, Any] | None = None
        best_score = -1.0

        for idx, etape in enumerate(etapes):
            criteria_text = " ".join(
                [etape["nom_etape"], etape["objectif_narratif"], *etape["criteres_selection"]]
            )
            criteria_tokens = _tokenize(criteria_text)
            overlap_count = len(seg_tokens & criteria_tokens)
            keyword_score = min(1.0, overlap_count / max(1, min(4, len(criteria_tokens))))

            expected_pos = (idx + 0.5) / num_etapes
            position_score = max(0.0, 1.0 - abs(rel_pos - expected_pos) * 1.4)

            richness_score = min(1.0, len(seg_tokens) / 12.0)
            score = (
                0.45 * keyword_score
                + 0.25 * position_score
                + 0.20 * dur_score
                + 0.10 * richness_score
            ) * (1.0 - 0.6 * silence_ratio)

            if score > best_score:
                best_score = score
                best_etape = etape

        if best_etape is not None:
            norm_seg_text = _normalize_text(text)
            matched_kw = [kw for kw in normalized_priority if kw in norm_seg_text]
            if matched_kw:
                best_score = min(1.0, best_score + 0.35)

            # Fusion avec l'analyse visuelle si disponible
            vis_score = None
            if visual_scenes:
                overlapping = [
                    float(vs.get("visual_score", 0.7))
                    for vs in visual_scenes
                    if float(vs["end_sec"]) > start_sec and float(vs["start_sec"]) < end_sec
                ]
                if overlapping:
                    vis_score = sum(overlapping) / len(overlapping)
                    best_score = min(1.0, 0.82 * best_score + 0.18 * vis_score)

            excerpt = text[:140] + ("..." if len(text) > 140 else "")
            note = (
                f"Moment clé ({', '.join(matched_kw)}) — '{best_etape['nom_etape']}'"
                if matched_kw
                else f"Sélection auto pour '{best_etape['nom_etape']}'"
            )
            candidates.append(
                {
                    "etape_ordre": best_etape["ordre"],
                    "segment_ids": [seg_id],
                    "score": round(best_score, 3),
                    "visual_score": round(vis_score, 3) if vis_score is not None else None,
                    "resume": excerpt,
                    "note_montage": note,
                    "matched_keywords": matched_kw,
                }
            )
    return candidates


def _build_broll_candidates(
    visual_scenes: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    etapes: list[dict[str, Any]],
    *,
    total_duration_sec: float,
) -> list[dict[str, Any]]:
    """Crée des candidats B-roll à partir des plans visuels muets de bonne qualité."""
    if not visual_scenes or not etapes:
        return []
    duration_ref = max(1.0, total_duration_sec)
    num_etapes = len(etapes)
    broll: list[dict[str, Any]] = []

    for scene in visual_scenes:
        s_start = float(scene["start_sec"])
        s_end = float(scene["end_sec"])
        vis_score = float(scene.get("visual_score", 0.0))
        if vis_score < 0.45 or (s_end - s_start) < 1.0:
            continue

        has_speech = any(
            float(seg["end_sec"]) > s_start and float(seg["start_sec"]) < s_end
            for seg in segments
        )
        if has_speech:
            continue

        rel_pos = min(0.999, max(0.0, s_start / duration_ref))
        etape = etapes[min(num_etapes - 1, int(rel_pos * num_etapes))]
        broll.append(
            {
                "etape_ordre": etape["ordre"],
                "segment_ids": [],
                "visual_scene_id": int(scene["scene_id"]),
                "is_broll": True,
                "score": round(min(0.85, vis_score * 0.8), 3),
                "visual_score": round(vis_score, 3),
                "resume": f"Plan visuel / B-roll #{scene['scene_id']} (netteté {scene.get('sharpness', 0)}, mouvement {scene.get('motion', 0)})",
                "note_montage": f"[B-ROLL] Plan visuel muet pour '{etape['nom_etape']}'",
                "matched_keywords": [],
            }
        )
    return broll


LLM_PROVIDERS: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Google Gemini (Gratuit — recommandé)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-2.5-flash",
        "default_models": [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.5-pro",
        ],
        "api_key_env": "GEMINI_API_KEY",
        "key_url": "https://aistudio.google.com/apikey",
    },
    "groq": {
        "label": "Groq (Gratuit — ultra rapide)",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "default_models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
        ],
        "api_key_env": "GROQ_API_KEY",
        "key_url": "https://console.groq.com/keys",
    },
    "openai": {
        "label": "OpenAI (Optionnel / payant)",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "default_models": [
            "gpt-4o-mini",
            "gpt-4o",
        ],
        "api_key_env": "OPENAI_API_KEY",
        "key_url": "https://platform.openai.com/api-keys",
    },
    "local": {
        "label": "IA Locale (Sans clé — llama-server)",
        "base_url": "http://127.0.0.1:8088/v1",
        "default_model": "qwen-2.5-7b",
        "default_models": [
            "llama-3.2-3b",
            "qwen-2.5-7b",
            "llama-3.1-8b",
            "qwen-2.5-14b",
        ],
        "api_key_env": "",
        "key_url": "",
    },
}


def _resolve_batch_delay_sec(llm_cfg: dict[str, Any]) -> float:
    """Retourne le délai (en secondes) entre deux lots API pour éviter les HTTP 429."""
    if llm_cfg.get("batch_delay_sec") is not None:
        return max(0.0, float(llm_cfg["batch_delay_sec"]))
    provider_key = str(llm_cfg.get("provider") or "gemini").strip().lower()
    if provider_key == "gemini":
        return 2.5
    if provider_key == "groq":
        return 0.5
    return 0.0

_EXCLUDED_MODEL_TOKENS: tuple[str, ...] = (
    "embedding",
    "imagen",
    "veo",
    "tts",
    "audio",
    "whisper",
    "dall-e",
    "guard",
    "safeguard",
    "live",
    "moderation",
    "realtime",
    "transcribe",
    "sora",
    "computer-use",
    "robotics",
    "aqa",
    "bison",
    "gecko",
    "image",
    "vision-only",
    "orpheus",
    "canopy",
    "playai",
    "arabic",
    "prompt-guard",
)


def _rank_narrative_model(provider_key: str, model_id: str, default_model: str) -> tuple[int, int, str]:
    """Score de tri : modèle par défaut / meilleur & plus récent d'abord, plus léger ensuite."""
    low = model_id.lower()
    if low == default_model.lower():
        return (0, 0, low)
    if provider_key == "gemini":
        # Parse dynamiquement la version (ex. 3.8, 3.5, 2.5) et trie du plus récent au plus ancien
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
        ver = float(m.group(1)) if m else 0.0
        tier = 3
        if "flash-lite" in low:
            tier = 2
        elif "flash" in low:
            tier = 0
        elif "pro" in low:
            tier = 1
        # Ordre négatif sur ver pour que 3.8 > 3.5 > 2.5
        return (1, int(-ver * 100) + tier, low)
    if provider_key == "groq":
        if "70b" in low or "120b" in low:
            return (1, 0, low)
        if "32b" in low or "mixtral" in low:
            return (1, 1, low)
        if "8b" in low or "instant" in low:
            return (2, 0, low)
        return (3, 0, low)
    # openai
    if low.startswith("gpt-4o") and "mini" not in low:
        return (1, 0, low)
    if "gpt-4.1" in low or "gpt-5" in low:
        return (1, 1, low)
    if "mini" in low:
        return (2, 0, low)
    return (3, 0, low)


def _filter_narrative_models(provider_key: str, raw_models: list[str], default_model: str, max_items: int = 6) -> list[str]:
    """Filtre une liste brute de modèles API pour ne garder que les meilleurs modèles texte narratifs."""
    filtered: list[str] = []
    seen: set[str] = set()
    for raw_id in raw_models:
        model_id = raw_id[7:] if raw_id.startswith("models/") else raw_id
        model_id = model_id.strip()
        if not model_id or model_id in seen:
            continue
        low = model_id.lower()
        if any(tok in low for tok in _EXCLUDED_MODEL_TOKENS):
            continue
        if provider_key == "gemini":
            if not low.startswith("gemini-"):
                continue
            if not any(tag in low for tag in ("flash", "pro")):
                continue
            # Ne garde que les meilleurs modèles Gemini stables (exclut preview/exp/tuning/thinking/latest/001/002)
            if any(
                bad in low
                for bad in ("tuning", "exp", "preview", "thinking", "-latest", "-001", "-002", "customtools")
            ):
                continue
        elif provider_key == "openai":
            if not any(low.startswith(p) for p in ("gpt-4", "gpt-5", "o3", "o4")):
                continue
        seen.add(model_id)
        filtered.append(model_id)

    filtered.sort(key=lambda mid: _rank_narrative_model(provider_key, mid, default_model))
    cap = min(max_items, 3) if provider_key == "gemini" else max_items
    return filtered[:cap]


def list_available_models(
    provider: str,
    api_key: str,
    base_url: str | None = None,
    timeout_sec: int = 10,
    max_items: int = 6,
) -> list[str]:
    """Interroge ``GET {base_url}/models`` et retourne les meilleurs modèles texte accessibles (max 6).

    En cas de clé vide, de liste vide après filtrage ou d'erreur réseau/HTTP, retourne ``default_models``.
    """
    provider_key = str(provider or "gemini").strip().lower()
    preset = LLM_PROVIDERS.get(provider_key, LLM_PROVIDERS["openai"])
    default_model = str(preset.get("default_model") or "")
    fallback = list(preset.get("default_models") or [default_model])
    clean_key = str(api_key or "").strip()
    if not clean_key:
        return fallback

    resolved_base = str(base_url or preset["base_url"]).rstrip("/")
    req = urllib.request.Request(
        f"{resolved_base}/models",
        headers={
            "Authorization": f"Bearer {clean_key}",
            "Accept": "application/json",
            "User-Agent": "DeRushLab/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_items = [str(item.get("id") or "") for item in (payload.get("data") or [])]
        models = _filter_narrative_models(provider_key, raw_items, default_model, max_items=max_items)
        return models or fallback
    except Exception:
        return fallback


def _resolve_llm_settings(llm_cfg: dict[str, Any]) -> tuple[str, str, str]:
    """Retourne ``(base_url, model, api_key)`` en appliquant le preset du fournisseur."""
    provider_key = str(llm_cfg.get("provider") or "gemini").strip().lower()
    preset = LLM_PROVIDERS.get(provider_key, LLM_PROVIDERS["openai"])
    base_url = str(llm_cfg.get("base_url") or preset["base_url"]).rstrip("/")
    model = str(llm_cfg.get("model") or preset["default_model"]).strip()
    api_key_env = str(llm_cfg.get("api_key_env") or preset["api_key_env"])
    api_key = str(llm_cfg.get("api_key") or "").strip() or os.environ.get(api_key_env, "").strip()
    return base_url, model, api_key


def _call_openai_compatible_llm(
    payload: dict[str, Any],
    llm_cfg: dict[str, Any],
    api_key: str,
) -> list[dict[str, Any]]:
    """Appelle une API OpenAI-compatible (Gemini, Groq, OpenAI) pour scorer un lot de segments."""
    base_url, model, _ = _resolve_llm_settings(llm_cfg)
    temperature = float(llm_cfg.get("temperature", 0.2))
    timeout_sec = int(llm_cfg.get("timeout_sec", 120))
    max_retries = max(1, int(llm_cfg.get("max_retries", 3)))

    # Allège les segments pour diviser par ~3 la taille du prompt et éviter les timeouts
    compact_payload = dict(payload)
    if isinstance(payload.get("segments"), list):
        compact_payload["segments"] = [
            {
                "segment_id": s.get("segment_id"),
                "start_sec": s.get("start_sec"),
                "end_sec": s.get("end_sec"),
                "text": s.get("text", ""),
            }
            for s in payload["segments"]
        ]

    system_prompt = (
        "Tu es un chef monteur vidéo expert en narration (YouTube, documentaire, gaming, vlog). "
        "À partir des étapes du fil rouge (ordre, nom_etape, objectif_narratif, criteres_selection), "
        "des mots-clés prioritaires et d'un lot de segments transcrits, sélectionne UNIQUEMENT les "
        "passages qui font réellement avancer l'histoire, créent de la tension, de l'émotion, de "
        "l'humour ou une révélation.\n"
        "RÈGLES STRICTES :\n"
        "1. REJETTE les passages plats, vides, répétitifs, les déplacements sans enjeu ou les temps morts.\n"
        "2. Privilégie des séquences continues cohérentes (segment_ids consécutifs) avec un vrai sens narratif.\n"
        "3. Respecte l'ordre et la logique de progression des étapes : ne colle pas deux scènes sans rapport.\n"
        "4. Si un lot ne contient rien de pertinent, retourne {\"selections\": []}.\n"
        "5. Retourne UNIQUEMENT un JSON {\"selections\": [...]} où chaque objet contient : "
        "etape_ordre (int), segment_ids (liste d'int existants et consécutifs du lot), "
        "score (float 0..1), resume (str concis décrivant l'action réelle), "
        "note_montage (str expliquant pourquoi ce passage sert l'étape). "
        "N'invente JAMAIS de segment_id."
    )
    body = json.dumps(
        {
            "model": model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(compact_payload, ensure_ascii=False)},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "DeRushLab/1.0",
        },
        method="POST",
    )

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            content = raw["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            selections = parsed.get("selections", [])
            return selections if isinstance(selections, list) else []
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code in (401, 403):
                raise StoryEngineError(
                    f"Clé API refusée ou invalide (HTTP {exc.code}) pour {model}. Vérifiez votre clé."
                ) from exc
            if exc.code == 429:
                raise StoryEngineError(
                    f"Quota API dépassé (HTTP 429) pour {model}. Réessayez plus tard ou changez de modèle/fournisseur."
                ) from exc
            if exc.code in (503, 504):
                if attempt + 1 < max_retries:
                    last_exc = exc
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise StoryEngineError(
                    f"Serveur temporairement surchargé (HTTP {exc.code}) pour {model}. "
                    "Réessayez dans quelques secondes ou passez sur Groq (gratuit, très rapide et stable)."
                ) from exc
            raise StoryEngineError(f"Échec API LLM HTTP {exc.code} ({model}) : {detail or exc.reason}") from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(2.0)
                continue
            raise StoryEngineError(
                f"Délai d'attente dépassé ({timeout_sec}s) avec {model}. "
                "Essayez « gemini-2.5-flash-lite » ou Groq (« llama-3.3-70b-versatile »), beaucoup plus rapides."
            ) from exc
        except (KeyError, json.JSONDecodeError) as exc:
            raise StoryEngineError(f"Réponse invalide du modèle LLM ({model}) : {exc}") from exc

    raise StoryEngineError(f"Échec de l'appel LLM ({model}) : {last_exc}")


def _split_contiguous_ids(valid_ids: list[int]) -> list[list[int]]:
    """Découpe une liste d'IDs triés en sous-suites consécutives."""
    if not valid_ids:
        return []
    groups: list[list[int]] = [[valid_ids[0]]]
    for sid in valid_ids[1:]:
        if sid == groups[-1][-1] + 1:
            groups[-1].append(sid)
        else:
            groups.append([sid])
    return groups


def _validate_and_materialize_candidates(
    raw_candidates: list[dict[str, Any]],
    seg_by_id: dict[int, dict[str, Any]],
    etape_by_ordre: dict[int, dict[str, Any]],
    scene_by_id: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Garde-fou anti-hallucination : valide les segment_ids / visual_scene_id et timecodes exacts."""
    materialized: list[dict[str, Any]] = []

    for cand in raw_candidates:
        ordre = int(cand.get("etape_ordre", -1))
        if ordre not in etape_by_ordre:
            continue
        etape = etape_by_ordre[ordre]

        if cand.get("is_broll") and scene_by_id:
            v_id = int(cand.get("visual_scene_id", -1))
            if v_id not in scene_by_id:
                continue
            scene = scene_by_id[v_id]
            scene_plan: dict[str, Any] = {
                "etape_ordre": ordre,
                "nom_etape": etape["nom_etape"],
                "segment_ids": [],
                "visual_scene_id": v_id,
                "is_broll": True,
                "start_sec": float(scene["start_sec"]),
                "end_sec": float(scene["end_sec"]),
                "start_tc": str(scene["start_tc"]),
                "end_tc": str(scene["end_tc"]),
                "duree_sec": float(scene["duree_sec"]),
                "score": round(min(1.0, max(0.0, float(cand.get("score", 0.5)))), 3),
                "visual_score": cand.get("visual_score"),
                "resume": str(cand.get("resume") or "").strip(),
                "note_montage": str(cand.get("note_montage") or "").strip(),
                "matched_keywords": [],
            }
            for meta_key in ("source_project_id", "source_name", "media_path", "_source_order"):
                if meta_key in scene:
                    scene_plan[meta_key] = scene[meta_key]
            materialized.append(scene_plan)
            continue

        raw_ids = cand.get("segment_ids") or []
        valid_ids = sorted({int(sid) for sid in raw_ids if int(sid) in seg_by_id})
        if not valid_ids:
            continue

        for contiguous_group in _split_contiguous_ids(valid_ids):
            # Ne jamais fusionner deux segments issus de rushs différents
            subgroups: list[list[int]] = []
            for sid in contiguous_group:
                src_key = seg_by_id[sid].get("source_project_id")
                if not subgroups or seg_by_id[subgroups[-1][-1]].get("source_project_id") != src_key:
                    subgroups.append([sid])
                else:
                    subgroups[-1].append(sid)

            for group in subgroups:
                first_seg = seg_by_id[group[0]]
                last_seg = seg_by_id[group[-1]]
                start_sec = float(first_seg["start_sec"])
                end_sec = float(last_seg["end_sec"])
                if end_sec <= start_sec:
                    continue

                seg_plan: dict[str, Any] = {
                    "etape_ordre": ordre,
                    "nom_etape": etape["nom_etape"],
                    "segment_ids": group,
                    "is_broll": False,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "start_tc": str(first_seg["start_tc"]),
                    "end_tc": str(last_seg["end_tc"]),
                    "duree_sec": round(end_sec - start_sec, 3),
                    "score": round(min(1.0, max(0.0, float(cand.get("score", 0.5)))), 3),
                    "visual_score": cand.get("visual_score"),
                    "resume": str(cand.get("resume") or first_seg.get("text", "")).strip(),
                    "note_montage": str(cand.get("note_montage") or "").strip(),
                    "matched_keywords": list(cand.get("matched_keywords") or []),
                }
                for meta_key in ("source_project_id", "source_name", "media_path", "_source_order"):
                    if meta_key in first_seg:
                        seg_plan[meta_key] = first_seg[meta_key]
                materialized.append(seg_plan)
    return materialized


def _assemble_timeline(
    candidates: list[dict[str, Any]],
    etapes: list[dict[str, Any]],
    target_duration_sec: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Sélectionne les meilleurs plans sans doublons et génère les alertes."""
    total_pct = sum(float(e["part_duree_pct"]) for e in etapes) or 100.0
    used_segment_ids: set[int] = set()
    selected_plans: list[dict[str, Any]] = []
    alertes: list[str] = []

    for etape in etapes:
        ordre = etape["ordre"]
        budget_sec = target_duration_sec * (float(etape["part_duree_pct"]) / total_pct)

        stage_candidates = [c for c in candidates if c["etape_ordre"] == ordre]
        stage_candidates.sort(key=lambda item: (-item["score"], item["start_sec"]))

        stage_duration = 0.0
        stage_plans: list[dict[str, Any]] = []

        for cand in stage_candidates:
            if any(sid in used_segment_ids for sid in cand["segment_ids"]):
                continue
            if stage_plans and stage_duration + cand["duree_sec"] > budget_sec * 1.25:
                continue

            stage_plans.append(cand)
            stage_duration += cand["duree_sec"]
            used_segment_ids.update(cand["segment_ids"])

            if stage_duration >= budget_sec:
                break

        stage_plans.sort(key=lambda item: item["start_sec"])
        selected_plans.extend(stage_plans)

        if not stage_plans:
            alertes.append(
                f"Étape '{etape['nom_etape']}' (ordre {ordre}) absente : aucun segment pertinent trouvé."
            )
        elif budget_sec > 0 and stage_duration < budget_sec * 0.5:
            alertes.append(
                f"Étape '{etape['nom_etape']}' (ordre {ordre}) sous-représentée "
                f"({round(stage_duration, 1)}s sélectionnées / {round(budget_sec, 1)}s cibles)."
            )

    selected_plans.sort(key=lambda item: (item["etape_ordre"], int(item.get("_source_order", 0)), item["start_sec"]))
    for idx, plan in enumerate(selected_plans, start=1):
        plan.pop("_source_order", None)
        plan["plan_index"] = idx

    return selected_plans, alertes


def _format_yt_timecode(seconds: float) -> str:
    total_secs = max(0, int(seconds))
    hours, rem = divmod(total_secs, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hours}:{mins:02d}:{secs:02d}" if hours > 0 else f"{mins:02d}:{secs:02d}"


def generate_youtube_chapters(skeleton: dict[str, Any]) -> dict[str, Any]:
    """Génère un bloc chapitres horodatés + résumé prêt pour YouTube depuis ``story_skeleton``."""
    titre = str(skeleton.get("titre_projet") or "Vidéo").strip()
    plans = skeleton.get("plans") or []
    chapters: list[dict[str, str]] = []
    seen_labels: set[str] = set()
    rec_cursor_sec = 0.0

    for plan in plans:
        label = str(plan.get("nom_etape") or f"Chapitre {plan.get('plan_index', 1)}").strip()
        if label not in seen_labels:
            seen_labels.add(label)
            tc = "00:00" if not chapters else _format_yt_timecode(rec_cursor_sec)
            chapters.append({"timecode": tc, "label": label})
        rec_cursor_sec += float(plan.get("duree_sec", 0.0))

    if not chapters:
        chapters = [{"timecode": "00:00", "label": titre}]

    highlights = [
        str(p.get("resume", "")).strip()
        for p in plans[:3]
        if str(p.get("resume", "")).strip()
    ]
    summary = " ".join(highlights)[:360] if highlights else f"Montage structuré : {titre}."
    chapters_lines = "\n".join(f"{c['timecode']} {c['label']}" for c in chapters)
    formatted_text = (
        f"Titre suggéré : {titre}\n\n"
        f"Résumé :\n{summary}\n\n"
        f"Chapitres :\n{chapters_lines}\n"
    )
    return {
        "suggested_title": titre,
        "summary": summary,
        "chapters": chapters,
        "formatted_text": formatted_text,
    }


def build_story_skeleton(
    project_dir: str | Path,
    config: dict[str, Any],
    *,
    story_arc: dict[str, Any] | None = None,
    arc_id: str | None = None,
    priority_keywords: list[str] | None = None,
    include_broll: bool = True,
    llm_client: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Construit ``story_skeleton.json`` depuis ``transcript_index.json`` et met à jour l'état."""
    project_path = Path(project_dir)
    index_path = project_path / TRANSCRIPT_INDEX_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Index de transcription introuvable : {index_path}")

    with index_path.open("r", encoding="utf-8") as handle:
        transcript_data = json.load(handle)

    segments = transcript_data.get("segments") or []
    if not segments:
        raise StoryEngineError(f"Aucun segment dans {index_path}.")

    silences: list[dict[str, float]] = []
    audio_analysis_path = project_path / AUDIO_ANALYSIS_FILENAME
    if audio_analysis_path.is_file():
        with audio_analysis_path.open("r", encoding="utf-8") as handle:
            silences = json.load(handle).get("silences") or []

    visual_scenes: list[dict[str, Any]] = []
    visual_index_path = project_path / VISUAL_INDEX_FILENAME
    if visual_index_path.is_file():
        with visual_index_path.open("r", encoding="utf-8") as handle:
            visual_scenes = json.load(handle).get("scenes") or []

    se_cfg = config.get("story_engine", {})
    default_target_sec = float(se_cfg.get("target_duration_sec", 180.0))
    if story_arc is None:
        templates_path = Path(se_cfg.get("templates_path", "templates/story_arcs.json"))
        if not templates_path.is_absolute() and not templates_path.is_file():
            candidate = project_path.parent.parent / templates_path
            if candidate.is_file():
                templates_path = candidate
        chosen_arc_id = arc_id or str(se_cfg.get("default_arc", "documentary_classic"))
        story_arc = load_story_arc_preset(templates_path, chosen_arc_id)

    normalized_arc = normalize_story_arc(
        story_arc, default_target_duration_sec=default_target_sec
    )
    etapes = normalized_arc["etapes"]

    max_per_batch = int(se_cfg.get("max_segments_per_batch", 120))
    overlap = int(se_cfg.get("batch_overlap_segments", 10))
    min_clip_sec = float(se_cfg.get("min_clip_duration_sec", 2.0))
    max_clip_sec = float(se_cfg.get("max_clip_duration_sec", 20.0))

    batches = create_segment_batches(
        segments,
        max_segments_per_batch=max_per_batch,
        overlap_segments=overlap,
    )

    llm_cfg = config.get("llm", {})
    _, _, api_key = _resolve_llm_settings(llm_cfg)
    total_duration_sec = max((float(s["end_sec"]) for s in segments), default=0.0)

    raw_candidates: list[dict[str, Any]] = []
    mode = "deterministic"

    kw_list = [k.strip() for k in (priority_keywords or []) if k.strip()]

    if llm_client is not None:
        mode = "llm"
        total_b = max(1, len(batches))
        for batch_idx, batch in enumerate(batches, start=1):
            if progress_callback:
                pct = int(((batch_idx - 1) / total_b) * 95)
                progress_callback(pct, f"lot {batch_idx}/{total_b}")
            payload = {
                "batch_index": batch_idx,
                "total_batches": len(batches),
                "etapes": etapes,
                "priority_keywords": kw_list,
                "segments": batch,
            }
            raw_candidates.extend(llm_client(payload))
            if progress_callback:
                pct = int((batch_idx / total_b) * 95)
                progress_callback(pct, f"lot {batch_idx}/{total_b}")
    elif api_key:
        mode = "llm"
        total_b = max(1, len(batches))
        batch_delay = _resolve_batch_delay_sec(llm_cfg)
        for batch_idx, batch in enumerate(batches, start=1):
            if progress_callback:
                pct = int(((batch_idx - 1) / total_b) * 95)
                progress_callback(pct, f"lot {batch_idx}/{total_b}")
            payload = {
                "batch_index": batch_idx,
                "total_batches": len(batches),
                "etapes": etapes,
                "priority_keywords": kw_list,
                "segments": batch,
            }
            raw_candidates.extend(_call_openai_compatible_llm(payload, llm_cfg, api_key))
            if progress_callback:
                pct = int((batch_idx / total_b) * 95)
                progress_callback(pct, f"lot {batch_idx}/{total_b}")
            if batch_delay > 0.0 and batch_idx < total_b:
                time.sleep(batch_delay)
    else:
        total_b = max(1, len(batches))
        for batch_idx, batch in enumerate(batches, start=1):
            if progress_callback:
                pct = int((batch_idx / total_b) * 95)
                progress_callback(pct, f"lot {batch_idx}/{total_b}")
            raw_candidates.extend(
                _score_batch_deterministically(
                    batch,
                    etapes,
                    total_duration_sec=total_duration_sec,
                    min_clip_sec=min_clip_sec,
                    max_clip_sec=max_clip_sec,
                    silences=silences,
                    priority_keywords=kw_list,
                    visual_scenes=visual_scenes,
                )
            )

    if include_broll and visual_scenes:
        raw_candidates.extend(
            _build_broll_candidates(
                visual_scenes,
                segments,
                etapes,
                total_duration_sec=total_duration_sec,
            )
        )

    seg_by_id = {int(s["segment_id"]): s for s in segments}
    etape_by_ordre = {int(e["ordre"]): e for e in etapes}
    scene_by_id = {int(vs["scene_id"]): vs for vs in visual_scenes}
    valid_candidates = _validate_and_materialize_candidates(
        raw_candidates, seg_by_id, etape_by_ordre, scene_by_id=scene_by_id
    )

    plans, alertes = _assemble_timeline(
        valid_candidates, etapes, normalized_arc["duree_cible_sec"]
    )
    selected_duration = round(sum(float(p["duree_sec"]) for p in plans), 3)
    state = load_project_state(project_path)

    skeleton = {
        "project_id": state.get("project_id", project_path.name),
        "titre_projet": normalized_arc["titre_projet"],
        "arc_id": normalized_arc["arc_id"],
        "mode": mode,
        "priority_keywords": kw_list,
        "batch_count": len(batches),
        "duree_cible_sec": normalized_arc["duree_cible_sec"],
        "duree_selectionnee_sec": selected_duration,
        "plan_count": len(plans),
        "etapes": etapes,
        "plans": plans,
        "alertes": alertes,
    }
    skeleton["youtube"] = generate_youtube_chapters(skeleton)

    skeleton_path = project_path / STORY_SKELETON_FILENAME
    atomic_write_json(skeleton_path, skeleton)

    update_project_state(
        project_path,
        steps_patch={"story_structured": True},
        section_updates={
            "story_engine": {
                "story_skeleton_path": str(skeleton_path.resolve()),
                "arc_id": normalized_arc["arc_id"],
                "mode": mode,
                "plan_count": len(plans),
                "duree_selectionnee_sec": selected_duration,
                "alertes_count": len(alertes),
            }
        },
    )
    return skeleton


def build_multi_project_story_skeleton(
    project_dirs: list[str | Path],
    config: dict[str, Any],
    *,
    output_project_dir: str | Path | None = None,
    story_arc: dict[str, Any] | None = None,
    arc_id: str | None = None,
    priority_keywords: list[str] | None = None,
    include_broll: bool = True,
    llm_client: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Construit un ``story_skeleton.json`` unique couvrant l'ensemble des rushs fournis."""
    dirs = [Path(p) for p in project_dirs if p]
    if not dirs:
        raise StoryEngineError("Aucun dossier de projet fourni pour le squelette multi-rushs.")
    if len(dirs) == 1:
        return build_story_skeleton(
            dirs[0],
            config,
            story_arc=story_arc,
            arc_id=arc_id,
            priority_keywords=priority_keywords,
            include_broll=include_broll,
            llm_client=llm_client,
            progress_callback=progress_callback,
        )

    out_project_path = Path(output_project_dir) if output_project_dir else dirs[-1]

    combined_segments: list[dict[str, Any]] = []
    combined_visual_scenes: list[dict[str, Any]] = []
    source_projects_meta: list[dict[str, Any]] = []
    next_seg_id = 1
    next_scene_id = 1
    max_rush_duration = 0.0

    for src_order, p_dir in enumerate(dirs):
        index_path = p_dir / TRANSCRIPT_INDEX_FILENAME
        if not index_path.is_file():
            raise FileNotFoundError(f"Index de transcription introuvable : {index_path}")

        with index_path.open("r", encoding="utf-8") as handle:
            t_data = json.load(handle)

        p_state = load_project_state(p_dir)
        pid = str(p_state.get("project_id") or p_dir.name)
        media_path = str(p_state.get("source", {}).get("media_path") or "")
        source_name = Path(media_path).name if media_path else pid

        p_segments = t_data.get("segments") or []
        for seg in p_segments:
            remapped = dict(seg)
            remapped["orig_segment_id"] = int(seg["segment_id"])
            remapped["segment_id"] = next_seg_id
            remapped["source_project_id"] = pid
            remapped["source_name"] = source_name
            remapped["media_path"] = media_path
            remapped["_source_order"] = src_order
            next_seg_id += 1
            combined_segments.append(remapped)
            max_rush_duration = max(max_rush_duration, float(remapped.get("end_sec", 0.0)))

        vis_path = p_dir / VISUAL_INDEX_FILENAME
        if vis_path.is_file():
            with vis_path.open("r", encoding="utf-8") as handle:
                v_scenes = json.load(handle).get("scenes") or []
            for scene in v_scenes:
                v_remapped = dict(scene)
                v_remapped["orig_scene_id"] = int(scene["scene_id"])
                v_remapped["scene_id"] = next_scene_id
                v_remapped["source_project_id"] = pid
                v_remapped["source_name"] = source_name
                v_remapped["media_path"] = media_path
                v_remapped["_source_order"] = src_order
                next_scene_id += 1
                combined_visual_scenes.append(v_remapped)

        source_projects_meta.append(
            {
                "project_id": pid,
                "project_dir": str(p_dir.resolve()),
                "media_path": media_path,
                "source_name": source_name,
                "segment_count": len(p_segments),
            }
        )

    if not combined_segments:
        raise StoryEngineError("Aucun segment de transcription trouvé dans les rushs sélectionnés.")

    se_cfg = config.get("story_engine", {})
    default_target_sec = float(se_cfg.get("target_duration_sec", 180.0))
    if story_arc is None:
        templates_path = Path(se_cfg.get("templates_path", "templates/story_arcs.json"))
        if not templates_path.is_absolute() and not templates_path.is_file():
            candidate = out_project_path.parent.parent / templates_path
            if candidate.is_file():
                templates_path = candidate
        chosen_arc_id = arc_id or str(se_cfg.get("default_arc", "documentary_classic"))
        story_arc = load_story_arc_preset(templates_path, chosen_arc_id)

    normalized_arc = normalize_story_arc(
        story_arc, default_target_duration_sec=default_target_sec
    )
    etapes = normalized_arc["etapes"]

    max_per_batch = int(se_cfg.get("max_segments_per_batch", 120))
    overlap = int(se_cfg.get("batch_overlap_segments", 10))
    min_clip_sec = float(se_cfg.get("min_clip_duration_sec", 2.0))
    max_clip_sec = float(se_cfg.get("max_clip_duration_sec", 20.0))

    batches = create_segment_batches(
        combined_segments,
        max_segments_per_batch=max_per_batch,
        overlap_segments=overlap,
    )

    llm_cfg = config.get("llm", {})
    _, _, api_key = _resolve_llm_settings(llm_cfg)
    kw_list = [k.strip() for k in (priority_keywords or []) if k.strip()]

    raw_candidates: list[dict[str, Any]] = []
    mode = "deterministic"

    if llm_client is not None:
        mode = "llm"
        total_b = max(1, len(batches))
        for batch_idx, batch in enumerate(batches, start=1):
            if progress_callback:
                pct = int(((batch_idx - 1) / total_b) * 95)
                progress_callback(pct, f"lot {batch_idx}/{total_b}")
            payload = {
                "batch_index": batch_idx,
                "total_batches": len(batches),
                "etapes": etapes,
                "priority_keywords": kw_list,
                "segments": batch,
            }
            raw_candidates.extend(llm_client(payload))
            if progress_callback:
                pct = int((batch_idx / total_b) * 95)
                progress_callback(pct, f"lot {batch_idx}/{total_b}")
    elif api_key:
        mode = "llm"
        total_b = max(1, len(batches))
        batch_delay = _resolve_batch_delay_sec(llm_cfg)
        for batch_idx, batch in enumerate(batches, start=1):
            if progress_callback:
                pct = int(((batch_idx - 1) / total_b) * 95)
                progress_callback(pct, f"lot {batch_idx}/{total_b}")
            payload = {
                "batch_index": batch_idx,
                "total_batches": len(batches),
                "etapes": etapes,
                "priority_keywords": kw_list,
                "segments": batch,
            }
            raw_candidates.extend(_call_openai_compatible_llm(payload, llm_cfg, api_key))
            if progress_callback:
                pct = int((batch_idx / total_b) * 95)
                progress_callback(pct, f"lot {batch_idx}/{total_b}")
            if batch_delay > 0.0 and batch_idx < total_b:
                time.sleep(batch_delay)
    else:
        # Score déterministe par rush pour préserver les ratios début/milieu/fin de chaque vidéo
        total_src = max(1, len(source_projects_meta))
        for src_idx, src_meta in enumerate(source_projects_meta, start=1):
            if progress_callback:
                pct = int(((src_idx - 1) / total_src) * 95)
                progress_callback(pct, f"rush {src_idx}/{total_src}")
            pid = src_meta["project_id"]
            p_segs = [s for s in combined_segments if s.get("source_project_id") == pid]
            if not p_segs:
                continue
            p_dur = max((float(s["end_sec"]) for s in p_segs), default=0.0)
            p_vis = [v for v in combined_visual_scenes if v.get("source_project_id") == pid]
            for batch in create_segment_batches(
                p_segs,
                max_segments_per_batch=max_per_batch,
                overlap_segments=overlap,
            ):
                raw_candidates.extend(
                    _score_batch_deterministically(
                        batch,
                        etapes,
                        total_duration_sec=p_dur or max_rush_duration,
                        min_clip_sec=min_clip_sec,
                        max_clip_sec=max_clip_sec,
                        silences=[],
                        priority_keywords=kw_list,
                        visual_scenes=p_vis,
                    )
                )

    if include_broll and combined_visual_scenes:
        for src_meta in source_projects_meta:
            pid = src_meta["project_id"]
            p_segs = [s for s in combined_segments if s.get("source_project_id") == pid]
            p_vis = [v for v in combined_visual_scenes if v.get("source_project_id") == pid]
            if not p_vis:
                continue
            p_dur = max((float(s["end_sec"]) for s in p_segs), default=0.0) or max_rush_duration
            raw_candidates.extend(
                _build_broll_candidates(
                    p_vis,
                    p_segs,
                    etapes,
                    total_duration_sec=p_dur,
                )
            )

    seg_by_id = {int(s["segment_id"]): s for s in combined_segments}
    etape_by_ordre = {int(e["ordre"]): e for e in etapes}
    scene_by_id = {int(vs["scene_id"]): vs for vs in combined_visual_scenes}
    valid_candidates = _validate_and_materialize_candidates(
        raw_candidates, seg_by_id, etape_by_ordre, scene_by_id=scene_by_id
    )

    plans, alertes = _assemble_timeline(
        valid_candidates, etapes, normalized_arc["duree_cible_sec"]
    )
    selected_duration = round(sum(float(p["duree_sec"]) for p in plans), 3)
    state = load_project_state(out_project_path)

    skeleton = {
        "project_id": state.get("project_id", out_project_path.name),
        "titre_projet": normalized_arc["titre_projet"],
        "arc_id": normalized_arc["arc_id"],
        "mode": mode,
        "priority_keywords": kw_list,
        "batch_count": len(batches),
        "source_projects": source_projects_meta,
        "duree_cible_sec": normalized_arc["duree_cible_sec"],
        "duree_selectionnee_sec": selected_duration,
        "plan_count": len(plans),
        "etapes": etapes,
        "plans": plans,
        "alertes": alertes,
    }
    skeleton["youtube"] = generate_youtube_chapters(skeleton)

    skeleton_path = out_project_path / STORY_SKELETON_FILENAME
    atomic_write_json(skeleton_path, skeleton)

    update_project_state(
        out_project_path,
        steps_patch={"story_structured": True},
        section_updates={
            "story_engine": {
                "story_skeleton_path": str(skeleton_path.resolve()),
                "arc_id": normalized_arc["arc_id"],
                "mode": mode,
                "plan_count": len(plans),
                "source_projects_count": len(source_projects_meta),
                "duree_selectionnee_sec": selected_duration,
                "alertes_count": len(alertes),
            }
        },
    )
    return skeleton


_FILLER_ONLY_WORDS: frozenset[str] = frozenset(
    {
        "euh",
        "eu",
        "hum",
        "hmm",
        "hm",
        "uh",
        "um",
        "er",
        "bah",
        "ben",
        "hein",
        "bof",
        "voila",
        "quoi",
        "bon",
        "alors",
        "enfin",
        "genre",
        "donc",
    }
)


def _is_pure_hesitation(text: str) -> bool:
    """Retourne True si le segment ne contient que des hésitations / tics de langage."""
    words = _normalize_text(text).split()
    if not words:
        return True
    if len(words) <= 3 and all(w in _FILLER_ONLY_WORDS for w in words):
        return True
    return False


def _is_false_start_or_repeat(
    earlier_text: str,
    later_text: str,
    *,
    min_prefix_words: int = 2,
    similarity_threshold: float = 0.62,
) -> bool:
    """Détecte si ``earlier_text`` est un faux départ ou une répétition de ``later_text``."""
    e_norm = _normalize_text(earlier_text)
    l_norm = _normalize_text(later_text)
    if not e_norm or not l_norm:
        return False

    e_words = e_norm.split()
    l_words = l_norm.split()

    # 1. Inclusion directe (segment tronqué repris intégralement)
    if len(e_words) >= 2 and l_norm.startswith(e_norm):
        return True

    # 2. Préfixe commun fort (ex. "donc aujourd hui on va" -> "donc aujourd hui on va voir comment")
    common_prefix = 0
    for ew, lw in zip(e_words, l_words):
        if ew == lw:
            common_prefix += 1
        else:
            break
    if common_prefix >= min_prefix_words and (common_prefix / max(1, len(e_words))) >= 0.6:
        return True

    # 3. Similarité globale de séquence (reprise quasi identique avec reformulation légère)
    seq_ratio = difflib.SequenceMatcher(None, e_norm, l_norm).ratio()
    if seq_ratio >= similarity_threshold:
        return True

    # 4. Recouvrement lexical élevé si la prise suivante est au moins aussi longue
    e_set = set(e_words) - _FILLER_ONLY_WORDS
    l_set = set(l_words) - _FILLER_ONLY_WORDS
    if len(e_set) >= 3 and len(l_set) >= len(e_set):
        overlap = len(e_set & l_set) / max(1, len(e_set))
        if overlap >= 0.78:
            return True

    return False


def filter_repeated_and_hesitation_segments(
    segments: list[dict[str, Any]],
    *,
    lookahead: int = 3,
    max_gap_sec: float = 20.0,
    similarity_threshold: float = 0.62,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filtre les hésitations pures, faux départs et répétitions consécutives.

    Lorsqu'une phrase est répétée, conserve la formulation la plus tardive/complète.
    Retourne ``(kept_segments, removed_report)``.
    """
    n = len(segments)
    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []

    for i, seg in enumerate(segments):
        seg_text = str(seg.get("text", "")).strip()
        seg_id = int(seg.get("segment_id", i + 1))

        if _is_pure_hesitation(seg_text):
            removed.append(
                {
                    "segment_id": seg_id,
                    "reason": "hesitation",
                    "replaced_by_segment_id": None,
                    "text": seg_text,
                }
            )
            continue

        seg_end = float(seg.get("end_sec", 0.0))
        replaced_by: int | None = None

        for j in range(i + 1, min(n, i + 1 + lookahead)):
            later = segments[j]
            later_start = float(later.get("start_sec", 0.0))
            if later_start - seg_end > max_gap_sec:
                break
            later_text = str(later.get("text", "")).strip()
            if _is_pure_hesitation(later_text):
                continue
            if _is_false_start_or_repeat(
                seg_text,
                later_text,
                similarity_threshold=similarity_threshold,
            ):
                replaced_by = int(later.get("segment_id", j + 1))
                break

        if replaced_by is not None:
            removed.append(
                {
                    "segment_id": seg_id,
                    "reason": "repetition_or_false_start",
                    "replaced_by_segment_id": replaced_by,
                    "text": seg_text,
                }
            )
        else:
            kept.append(seg)

    return kept, removed


def _compute_silence_overlap(
    start_sec: float, end_sec: float, silences: list[dict[str, float]]
) -> float:
    """Retourne la fraction [0..1] du segment ``[start_sec, end_sec]`` couverte par des silences."""
    seg_dur = max(0.001, end_sec - start_sec)
    overlap_total = 0.0
    for sil in silences:
        ov = min(end_sec, float(sil.get("end_sec", 0.0))) - max(
            start_sec, float(sil.get("start_sec", 0.0))
        )
        if ov > 0.0:
            overlap_total += ov
    return min(1.0, overlap_total / seg_dur)


def build_clean_derush(
    project_dir: str | Path,
    config: dict[str, Any],
    *,
    derush_profile: str = "speech_clean",
    min_silence_gap_sec: float = 0.8,
    lookahead_segments: int = 3,
    max_repeat_gap_sec: float = 20.0,
    similarity_threshold: float = 0.62,
    custom_segment_filter: Callable[[list[dict[str, Any]], dict[str, Any]], list[dict[str, Any]]] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Génère un dérush propre universel (silences + hésitations + répétitions/faux départs).

    Produit un ``story_skeleton.json`` directement exportable en JSON / MD / EDL / XML.
    Extensible via ``derush_profile`` et ``custom_segment_filter`` (ex. futur profil ``gaming_action``).
    """
    project_path = Path(project_dir)
    index_path = project_path / TRANSCRIPT_INDEX_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Index de transcription introuvable : {index_path}")

    with index_path.open("r", encoding="utf-8") as handle:
        transcript_data = json.load(handle)

    segments = list(transcript_data.get("segments") or [])
    if not segments:
        raise StoryEngineError(f"Aucun segment dans {index_path}.")

    if progress_callback:
        progress_callback(15, "analyse des silences")

    silences: list[dict[str, float]] = []
    audio_analysis_path = project_path / AUDIO_ANALYSIS_FILENAME
    if audio_analysis_path.is_file():
        with audio_analysis_path.open("r", encoding="utf-8") as handle:
            silences = json.load(handle).get("silences") or []

    # 1. Filtre les segments quasi intégralement couverts par un silence
    active_segments: list[dict[str, Any]] = []
    removed_silence_count = 0
    for seg in segments:
        s_start = float(seg.get("start_sec", 0.0))
        s_end = float(seg.get("end_sec", 0.0))
        if s_end <= s_start:
            continue
        if silences and _compute_silence_overlap(s_start, s_end, silences) >= 0.85:
            removed_silence_count += 1
            continue
        active_segments.append(seg)

    if progress_callback:
        progress_callback(45, "détection des répétitions")

    # 2. Détecte et supprime hésitations, faux départs et répétitions
    kept_segments, removed_report = filter_repeated_and_hesitation_segments(
        active_segments,
        lookahead=lookahead_segments,
        max_gap_sec=max_repeat_gap_sec,
        similarity_threshold=similarity_threshold,
    )

    # 3. Hook d'extension (ex. futur profil gaming_action avec critères visuels/audio)
    if custom_segment_filter is not None:
        kept_segments = list(
            custom_segment_filter(
                kept_segments,
                {
                    "project_dir": str(project_path),
                    "profile": derush_profile,
                    "config": config,
                },
            )
        )

    if progress_callback:
        progress_callback(75, "assemblage de la timeline")

    # 4. Fusionne les segments gardés consécutifs séparés par moins de min_silence_gap_sec
    merged_groups: list[list[dict[str, Any]]] = []
    for seg in kept_segments:
        if not merged_groups:
            merged_groups.append([seg])
            continue
        prev = merged_groups[-1][-1]
        gap = float(seg["start_sec"]) - float(prev["end_sec"])
        same_id_seq = int(seg["segment_id"]) == int(prev["segment_id"]) + 1
        if same_id_seq and gap <= min_silence_gap_sec:
            merged_groups[-1].append(seg)
        else:
            merged_groups.append([seg])

    state = load_project_state(project_path)
    media_path = str(state.get("source", {}).get("media_path") or "")
    plans: list[dict[str, Any]] = []
    for idx, group in enumerate(merged_groups, start=1):
        first_seg = group[0]
        last_seg = group[-1]
        start_sec = float(first_seg["start_sec"])
        end_sec = float(last_seg["end_sec"])
        combined_text = " ".join(str(s.get("text", "")).strip() for s in group).strip()
        excerpt = combined_text[:160] + ("..." if len(combined_text) > 160 else "")
        plan_item: dict[str, Any] = {
            "plan_index": idx,
            "etape_ordre": 1,
            "nom_etape": "Dérush Propre",
            "segment_ids": [int(s["segment_id"]) for s in group],
            "is_broll": False,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "start_tc": str(first_seg["start_tc"]),
            "end_tc": str(last_seg["end_tc"]),
            "duree_sec": round(end_sec - start_sec, 3),
            "score": 1.0,
            "visual_score": None,
            "resume": excerpt,
            "note_montage": "Prise propre conservée (silences & répétitions retirés)",
            "matched_keywords": [],
        }
        if media_path:
            plan_item["media_path"] = media_path
        plans.append(plan_item)

    selected_duration = round(sum(float(p["duree_sec"]) for p in plans), 3)
    original_duration = max((float(s.get("end_sec", 0.0)) for s in segments), default=0.0)
    alertes: list[str] = []
    if not plans:
        alertes.append("Aucun segment conservé après filtrage des silences et répétitions.")

    skeleton: dict[str, Any] = {
        "project_id": state.get("project_id", project_path.name),
        "titre_projet": f"{state.get('project_id', project_path.name)} — Dérush Propre",
        "arc_id": derush_profile,
        "mode": derush_profile,
        "derush_profile": derush_profile,
        "removed_silences_count": removed_silence_count,
        "removed_repeats_count": sum(
            1 for r in removed_report if r["reason"] == "repetition_or_false_start"
        ),
        "removed_hesitations_count": sum(
            1 for r in removed_report if r["reason"] == "hesitation"
        ),
        "removed_segments": removed_report,
        "duree_cible_sec": round(original_duration, 3),
        "duree_selectionnee_sec": selected_duration,
        "plan_count": len(plans),
        "etapes": [
            {
                "ordre": 1,
                "nom_etape": "Dérush Propre",
                "objectif_narratif": "Conserver uniquement les prises propres sans silences ni répétitions.",
                "criteres_selection": [],
                "part_duree_pct": 100.0,
            }
        ],
        "plans": plans,
        "alertes": alertes,
    }
    skeleton["youtube"] = generate_youtube_chapters(skeleton)

    skeleton_path = project_path / STORY_SKELETON_FILENAME
    atomic_write_json(skeleton_path, skeleton)

    update_project_state(
        project_path,
        steps_patch={"story_structured": True},
        section_updates={
            "story_engine": {
                "story_skeleton_path": str(skeleton_path.resolve()),
                "arc_id": derush_profile,
                "mode": derush_profile,
                "plan_count": len(plans),
                "duree_selectionnee_sec": selected_duration,
                "removed_repeats_count": skeleton["removed_repeats_count"],
                "removed_hesitations_count": skeleton["removed_hesitations_count"],
                "alertes_count": len(alertes),
            }
        },
    )
    if progress_callback:
        progress_callback(100, "terminé")
    return skeleton
