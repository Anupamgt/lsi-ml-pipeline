"""Stage A VLM prompt builder and JSON response parsing.

Prompts include colour legend, scale bar (metres), continuous centre values,
and **class names/labels** for the 15 categorical stack bands (see
``outputs_vlm/stack_notes.md``). Answers must be JSON only.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

SUSCEPTIBILITY_CLASSES: tuple[str, ...] = (
    "very_low",
    "low",
    "moderate",
    "high",
    "very_high",
)

# Continuous / derived stack bands used as numeric centre values when present.
CONTINUOUS_CENTRE_BANDS: tuple[str, ...] = (
    "elevation_m",
    "slope_final_deg",
    "slope_dem_deg",
    "rainfall_mm",
    "gravity_mgal",
    "hillshade",
)

# The 15 integer class-code bands — never treat codes as physical units.
CATEGORICAL_STACK_BANDS: tuple[str, ...] = (
    "earthquake_class",
    "slope_class",
    "altitude_class",
    "drainage_dist_class",
    "tri_class",
    "geomorphology_class",
    "geology_class",
    "soil_class",
    "faults_dist_class",
    "sti_class",
    "twi_class",
    "spi_class",
    "roads_dist_class",
    "lulc_class",
    "ndvi_class",
)

# stack band name → ``factor`` key in data/fr_class_table_17factor.csv
BAND_TO_FR_FACTOR: dict[str, str] = {
    "earthquake_class": "earthquake",
    "slope_class": "slope",
    "altitude_class": "altitude",
    "drainage_dist_class": "drainage_dist",
    "tri_class": "tri",
    "geomorphology_class": "geomorphology",
    "geology_class": "geology",
    "soil_class": "soil",
    "faults_dist_class": "faults_dist",
    "sti_class": "sti",
    "twi_class": "twi",
    "spi_class": "spi",
    "roads_dist_class": "roads_dist",
    "lulc_class": "lulc",
    "ndvi_class": "ndvi",
}

# Fixed composite-tile colour legend (must match Stage A tile renderer).
DEFAULT_COLOUR_LEGEND: str = """\
Composite tile colour legend:
- Base: hillshade greyscale (dark = shadow, light = illuminated).
- Slope overlay (semi-transparent): blue (gentle) → cyan → yellow → orange → red (steep).
- Optional LSI-zone overlay (when present): Very Low=green, Low=lime, Moderate=yellow, High=orange, Very High=red."""

SATELLITE_LEGEND_LINE = (
    "Satellite tile: Sentinel-2 true-colour RGB (dry-season median)."
)
NO_SATELLITE_NOTE = "No satellite image is included for this tile."

MIZORAM_CONTEXT: str = (
    "Study area: Aizawl, Mizoram, India (Indo-Burman ranges). "
    "Compare this tile to typical Aizawl terrain using the centre values and "
    "study-area percentiles; do not assume every tile is steep or wet."
)

REASON_MAX_WORDS = 60

# ``score``: legacy 0-100 score. ``probability``: evidence-first answer with a
# calibrated probability, mapped to ``score = 100 * p_landslide`` on parse.
RESPONSE_FORMATS: tuple[str, ...] = ("score", "probability")

STAGE_A_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "class": {"type": "string", "enum": list(SUSCEPTIBILITY_CLASSES)},
        "score": {"type": "number", "minimum": 0, "maximum": 100},
        "key_factors": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["class", "score", "key_factors", "reason"],
    "additionalProperties": False,
}

_SONKER_RE = re.compile(r"\s*\(?\bSonker\b[^)]*\)?", re.IGNORECASE)
_SRC_BRACKET_RE = re.compile(r"\s*\[src[^\]]*\]", re.IGNORECASE)

# class 1..5 glosses for ordinal factors (never expose source-paper jargon).
_ORDINAL_5_GLOSS: dict[str, tuple[str, str, str, str, str]] = {
    "tri": (
        "very smooth",
        "smooth",
        "moderate roughness",
        "rough",
        "very rough",
    ),
    "sti": (
        "very low transport",
        "low transport",
        "moderate transport",
        "high transport",
        "very high transport",
    ),
    "twi": (
        "very dry",
        "dry",
        "moderate wetness",
        "wet",
        "very wet",
    ),
    "spi": (
        "very low stream power",
        "low stream power",
        "moderate stream power",
        "high stream power",
        "very high stream power",
    ),
    "faults_dist": (
        "nearest 20%",
        "near (20-40%)",
        "mid-distance (40-60%)",
        "far (60-80%)",
        "farthest 20%",
    ),
}


@dataclass(frozen=True)
class VLMPrediction:
    """Validated Stage A JSON answer."""

    class_: str  # susceptibility class (``class`` in JSON)
    score: float
    key_factors: list[str]
    reason: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "class": self.class_,
            "score": self.score,
            "key_factors": list(self.key_factors),
            "reason": self.reason,
        }


@dataclass
class PromptBuildResult:
    """Prompt text plus hashes useful for cache keys."""

    text: str
    include_numbers: bool = True
    include_lsi_legend: bool = False
    scale_bar_m: float | None = None
    centre_summary: dict[str, Any] = field(default_factory=dict)


def strip_sonker(text: str) -> str:
    """Remove Sonker jargon so it never appears in prompt text."""
    cleaned = _SONKER_RE.sub("", text or "")
    cleaned = _SRC_BRACKET_RE.sub("", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" -;,")


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _fmt_src_range(src_min: float | None, src_max: float | None) -> str:
    if src_min is None or src_max is None:
        return ""

    def _g(v: float) -> str:
        if abs(v) >= 100:
            return f"{v:.0f}"
        return f"{v:.4g}"

    return f" [{_g(src_min)} to {_g(src_max)}]"


def plain_language_class_label(
    factor: str,
    code: int,
    *,
    n_classes: int,
    codes: Sequence[int],
    src_min: float | None,
    src_max: float | None,
    raw_label: str,
) -> str:
    """Map an FR class row to a plain-language ordinal / named label (no Sonker)."""
    cleaned = strip_sonker(raw_label)
    src = _fmt_src_range(src_min, src_max)
    glosses = _ORDINAL_5_GLOSS.get(factor)
    if glosses is not None and n_classes == 5 and 1 <= code <= 5:
        return f"{glosses[code - 1]} (class {code} of {n_classes}){src}"

    if factor == "earthquake":
        ordered = list(codes)
        rank = ordered.index(code) + 1 if code in ordered else code
        words = {1: "low", 2: "moderate", 3: "high"}
        word = words.get(rank, f"class {code}")
        return f"magnitude {word} (class {rank} of {len(ordered)})"

    if cleaned.lower().startswith("class ") and factor in {"geomorphology", "soil"}:
        ordered = list(codes)
        rank = ordered.index(code) + 1 if code in ordered else code
        return f"class {rank} of {len(ordered)}{src}"

    if cleaned:
        return f"{cleaned}{src}" if src and src.strip() not in cleaned else cleaned
    return f"class {code} of {n_classes}{src}"


def load_class_label_maps(
    fr_table_path: str | Path | None = None,
) -> dict[str, dict[int, str]]:
    """Load factor → {class_code: plain-language label} from the FR class table.

    Returns maps keyed by **stack band name** (e.g. ``lulc_class``), not FR factor.
    Labels never contain ``Sonker`` and never include Frequency Ratio values.
    """
    path = Path(fr_table_path) if fr_table_path else Path("data/fr_class_table_17factor.csv")
    if not path.is_file():
        logger.warning("FR class table missing at %s; categorical labels will be generic", path)
        return {}

    import csv

    raw_rows: dict[str, list[tuple[int, str, float | None, float | None]]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            factor = (row.get("factor") or "").strip()
            label = (row.get("label") or "").strip()
            try:
                code = int(float(row["class"]))
            except (KeyError, TypeError, ValueError):
                continue
            if not factor or not label:
                continue
            src_min = _parse_optional_float(row.get("src_min"))
            src_max = _parse_optional_float(row.get("src_max"))
            raw_rows.setdefault(factor, []).append((code, label, src_min, src_max))

    factor_maps: dict[str, dict[int, str]] = {}
    for factor, rows in raw_rows.items():
        codes = sorted({r[0] for r in rows})
        n_classes = len(codes)
        mapped: dict[int, str] = {}
        for code, label, src_min, src_max in rows:
            mapped[code] = plain_language_class_label(
                factor,
                code,
                n_classes=n_classes,
                codes=codes,
                src_min=src_min,
                src_max=src_max,
                raw_label=label,
            )
        factor_maps[factor] = mapped

    band_maps: dict[str, dict[int, str]] = {}
    for band, factor in BAND_TO_FR_FACTOR.items():
        if factor in factor_maps:
            band_maps[band] = dict(factor_maps[factor])
    return band_maps


def _as_int_code(value: Any) -> int | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return int(round(f))


def label_for_class_band(
    band: str,
    code: Any,
    label_maps: Mapping[str, Mapping[int, str]] | None = None,
) -> str:
    """Return a human-readable class label; never invent physical units from the code."""
    maps = label_maps or {}
    icode = _as_int_code(code)
    if icode is None:
        return "unknown / nodata"
    band_map = maps.get(band) or {}
    if icode in band_map:
        return band_map[icode]
    # Fallback: explicit class-code wording (not a physical measurement).
    return f"class code {icode} (label unavailable)"


def load_stack_band_stats(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load per-band stats from ``aizawl_stack_stats.json``, keyed by band name."""
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for band in payload.get("bands") or []:
        name = band.get("name")
        if name:
            out[str(name)] = dict(band)
    return out


def estimate_percentile(value: float, band_stats: Mapping[str, Any]) -> float | None:
    """Interpolate a percentile from stored p10/p25/p50/p75/p90 knots."""
    knots: list[tuple[float, float]] = []
    for pct, key in ((10.0, "p10"), (25.0, "p25"), (50.0, "p50"), (75.0, "p75"), (90.0, "p90")):
        raw = band_stats.get(key)
        if raw is None:
            continue
        try:
            knots.append((float(raw), pct))
        except (TypeError, ValueError):
            continue
    if len(knots) < 2:
        return None
    knots.sort(key=lambda kv: kv[0])
    if value <= knots[0][0]:
        return knots[0][1]
    if value >= knots[-1][0]:
        return knots[-1][1]
    for i in range(1, len(knots)):
        x0, p0 = knots[i - 1]
        x1, p1 = knots[i]
        if value <= x1:
            if x1 == x0:
                return p1
            t = (value - x0) / (x1 - x0)
            return p0 + t * (p1 - p0)
    return knots[-1][1]


def _ordinal_pct(p: float) -> str:
    n = int(round(p))
    n = min(99, max(1, n))
    if 10 <= n % 100 <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def format_centre_values(
    centre_values: Mapping[str, Any] | None,
    *,
    label_maps: Mapping[str, Mapping[int, str]] | None = None,
    include_continuous: bool = True,
    include_categorical: bool = True,
    stack_stats: Mapping[str, Mapping[str, Any]] | str | Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Format tile-centre stack samples for the prompt.

    Continuous bands are shown with units and study-area percentiles when
    stack stats are available. Categorical bands are shown as **class labels**,
    never as raw integers treated like metres/indices.
    """
    centre = dict(centre_values or {})
    summary: dict[str, Any] = {}
    lines: list[str] = []
    if isinstance(stack_stats, (str, Path)):
        stats_by_band = load_stack_band_stats(stack_stats)
    elif stack_stats:
        stats_by_band = {str(k): dict(v) for k, v in stack_stats.items()}
    else:
        stats_by_band = {}

    if include_continuous:
        cont_lines: list[str] = []
        for band in CONTINUOUS_CENTRE_BANDS:
            if band not in centre:
                continue
            raw = centre[band]
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if val != val:  # NaN
                continue
            unit = {
                "elevation_m": "m",
                "slope_final_deg": "deg",
                "slope_dem_deg": "deg",
                "rainfall_mm": "mm",
                "gravity_mgal": "mGal",
                "hillshade": "",
            }.get(band, "")
            unit_s = f" {unit}" if unit else ""
            extra = ""
            st = stats_by_band.get(band) or {}
            pct = estimate_percentile(val, st) if st else None
            mean = st.get("mean")
            bits: list[str] = []
            if pct is not None:
                bits.append(f"study-area ~{_ordinal_pct(pct)} percentile")
            if mean is not None:
                try:
                    bits.append(f"mean {float(mean):.4g}{unit_s}")
                except (TypeError, ValueError):
                    pass
            if bits:
                extra = " (" + "; ".join(bits) + ")"
            cont_lines.append(f"- {band}: {val:.4g}{unit_s}{extra}")
            summary[band] = val
        if cont_lines:
            lines.append("Continuous values at tile centre:")
            lines.extend(cont_lines)

    if include_categorical:
        cat_lines: list[str] = []
        for band in CATEGORICAL_STACK_BANDS:
            if band not in centre:
                continue
            code = centre[band]
            label = label_for_class_band(band, code, label_maps)
            icode = _as_int_code(code)
            cat_lines.append(f"- {band}: {label}")
            summary[band] = {"code": icode, "label": label}
        if cat_lines:
            lines.append(
                "Categorical class labels at tile centre "
                "(integer codes are class IDs, not physical units):"
            )
            lines.extend(cat_lines)

    if not lines:
        return "(no centre stack values supplied)", summary
    return "\n".join(lines), summary


def build_colour_legend(
    *,
    include_lsi_overlay: bool = False,
    include_satellite: bool = False,
) -> str:
    """Return the colour legend text for the images actually attached."""
    text = DEFAULT_COLOUR_LEGEND
    if include_satellite:
        text += "\n" + SATELLITE_LEGEND_LINE
    else:
        text += "\n" + NO_SATELLITE_NOTE
    if not include_lsi_overlay:
        text += "\nNote: this tile does **not** include the LSI-zone overlay."
    else:
        text += "\nNote: LSI-zone overlay is present (treat as prior FR map, not ground truth)."
    return text


def build_prompt(
    *,
    scale_bar_m: float,
    centre_values: Mapping[str, Any] | None = None,
    label_maps: Mapping[str, Mapping[int, str]] | None = None,
    include_numbers: bool = True,
    include_lsi_legend: bool = False,
    colour_legend: str | None = None,
    regional_context: str | None = None,
    fr_table_path: str | Path | None = None,
    extra_instructions: str | None = None,
    stack_stats: Mapping[str, Mapping[str, Any]] | str | Path | None = None,
    include_satellite: bool = False,
    response_format: str = "score",
) -> PromptBuildResult:
    """Build the Stage A zero-shot susceptibility prompt.

    Parameters
    ----------
    scale_bar_m:
        Ground length represented by the tile scale bar / tile width (metres).
    centre_values:
        Mapping of stack band name → value at the tile centre pixel.
    include_numbers:
        Ablation flag: when False, omit centre stack values (image-only).
    include_lsi_legend:
        Whether the composite tile includes the LSI-zone overlay.
    """
    maps = label_maps
    if maps is None and include_numbers:
        maps = load_class_label_maps(fr_table_path)

    legend = colour_legend or build_colour_legend(
        include_lsi_overlay=include_lsi_legend,
        include_satellite=include_satellite,
    )
    context = regional_context or MIZORAM_CONTEXT

    parts: list[str] = [
        "You are assessing landslide susceptibility from map tiles for a site in "
        "Aizawl, Mizoram, India.",
        "",
        legend.strip(),
        "",
        f"Scale: the tile spans approximately {scale_bar_m:.0f} m across "
        f"(scale bar / window width in metres).",
        "",
        context.strip(),
    ]

    centre_summary: dict[str, Any] = {}
    if include_numbers:
        centre_block, centre_summary = format_centre_values(
            centre_values, label_maps=maps, stack_stats=stack_stats
        )
        parts.extend(["", "Site measurements:", centre_block])
    else:
        parts.extend(
            [
                "",
                "Site measurements: omitted for this ablation (judge from the imagery only).",
            ]
        )

    if response_format not in RESPONSE_FORMATS:
        raise ValueError(
            f"response_format must be one of {RESPONSE_FORMATS}, got {response_format!r}"
        )
    if response_format == "probability":
        parts.extend(
            [
                "",
                "Task: estimate the probability that a landslide has occurred within "
                "about 500 m of the tile centre.",
                "First describe what you actually see in the images and the site "
                "measurements for THIS tile, then decide.",
                "Reply with **JSON only** (no markdown fences, no extra text), keys in "
                "exactly this order:",
                '{"observations": ["..."], "class": "very_low|low|moderate|high|very_high", '
                '"p_landslide": 0.00-1.00, "key_factors": ["..."], "reason": "<=60 words"}',
                "- observations: 2-4 concrete, tile-specific observations (terrain, "
                "vegetation, scars, drainage, relative values vs the study area).",
                "- class: ordinal susceptibility class.",
                "- p_landslide: calibrated probability with two decimals. Tiles differ: "
                "use the full 0-1 range and avoid defaulting to round values such as "
                "0.50 or 0.85 unless the evidence is genuinely balanced.",
                "- key_factors: short list of the main drivers you used.",
                f"- reason: plain English, at most {REASON_MAX_WORDS} words.",
            ]
        )
    else:
        parts.extend(
            [
                "",
                "Task: estimate landslide susceptibility for the tile centre.",
                "Reply with **JSON only** (no markdown fences, no extra text) using exactly:",
                '{"class": "very_low|low|moderate|high|very_high", '
                '"score": 0-100, "key_factors": ["..."], "reason": "<=60 words"}',
                "- class: ordinal susceptibility class.",
                "- score: integer or float from 0 (safe) to 100 (most susceptible).",
                "- key_factors: short list of the main drivers you used.",
                f"- reason: plain English, at most {REASON_MAX_WORDS} words.",
            ]
        )
    if extra_instructions:
        parts.extend(["", extra_instructions.strip()])

    text = "\n".join(parts).strip() + "\n"
    return PromptBuildResult(
        text=text,
        include_numbers=include_numbers,
        include_lsi_legend=include_lsi_legend,
        scale_bar_m=float(scale_bar_m),
        centre_summary=centre_summary,
    )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort JSON object extraction from a model reply."""
    if not text or not text.strip():
        return None
    stripped = text.strip()
    # Strip common markdown fences
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        stripped = fence.group(1)
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Find first {...} block
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(stripped[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


def validate_prediction(obj: Mapping[str, Any]) -> VLMPrediction:
    """Validate a parsed JSON object; raise ValueError on failure."""
    if "class" not in obj:
        raise ValueError("missing required field 'class'")
    class_raw = str(obj["class"]).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "verylow": "very_low",
        "veryhigh": "very_high",
    }
    class_ = aliases.get(class_raw, class_raw)
    if class_ not in SUSCEPTIBILITY_CLASSES:
        raise ValueError(
            f"invalid class {obj['class']!r}; expected one of {SUSCEPTIBILITY_CLASSES}"
        )

    if "score" in obj:
        try:
            score = float(obj["score"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"score must be numeric, got {obj['score']!r}") from exc
        if score < 0 or score > 100:
            raise ValueError(f"score out of range [0, 100]: {score}")
    elif "p_landslide" in obj:
        try:
            p = float(obj["p_landslide"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"p_landslide must be numeric, got {obj['p_landslide']!r}"
            ) from exc
        if p < 0 or p > 1:
            raise ValueError(f"p_landslide out of range [0, 1]: {p}")
        score = 100.0 * p
    else:
        raise ValueError("missing required field 'score' (or 'p_landslide')")

    factors_raw = obj.get("key_factors", [])
    if factors_raw is None:
        factors_raw = []
    if isinstance(factors_raw, str):
        key_factors = [factors_raw.strip()] if factors_raw.strip() else []
    elif isinstance(factors_raw, (list, tuple)):
        key_factors = [str(x).strip() for x in factors_raw if str(x).strip()]
    else:
        raise ValueError("key_factors must be a list of strings")

    reason = str(obj.get("reason", "") or "").strip()
    if _word_count(reason) > REASON_MAX_WORDS:
        # Soft-trim for validation success, but log — callers may still reject.
        logger.warning(
            "reason exceeds %d words (%d); truncating for validation",
            REASON_MAX_WORDS,
            _word_count(reason),
        )
        words = re.findall(r"\S+", reason)
        reason = " ".join(words[:REASON_MAX_WORDS])

    return VLMPrediction(
        class_=class_,
        score=score,
        key_factors=key_factors,
        reason=reason,
    )


def parse_vlm_response(text: str) -> VLMPrediction | None:
    """Parse and validate a VLM reply. Returns None and logs on failure."""
    try:
        obj = _extract_json_object(text)
        if obj is None:
            logger.error("VLM response parse failure: no JSON object in reply: %r", text[:500])
            return None
        return validate_prediction(obj)
    except (ValueError, TypeError, KeyError) as exc:
        logger.error("VLM response validation failure: %s | raw=%r", exc, text[:500])
        return None


def prediction_to_json(pred: VLMPrediction) -> str:
    return json.dumps(pred.to_json_dict(), ensure_ascii=False)


def prompt_build_result_meta(result: PromptBuildResult) -> dict[str, Any]:
    """Serializable metadata for cache / eval logs."""
    return {
        "include_numbers": result.include_numbers,
        "include_lsi_legend": result.include_lsi_legend,
        "scale_bar_m": result.scale_bar_m,
        "centre_summary": result.centre_summary,
    }
