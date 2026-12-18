"""Unified DecisionBackend interface: PhysicsBackend (D), CodexCLIBackend (E), and ReplayBackend."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple


class Action(str, Enum):
    TARGET = "TARGET"
    POINT_TARGET = "POINT_TARGET"
    BACKGROUND = "BACKGROUND"
    ARTIFACT = "ARTIFACT"
    ABSTAIN = "ABSTAIN"
    QUERY = "QUERY"


VALID_REASON_CODES = {
    "MATERIAL_DIFFERENCE",
    "SPATIAL_COHERENCE",
    "DETECTOR_AGREEMENT",
    "GAIN_EXPLAINED",
    "EDGE_EXPLAINED",
    "BACKGROUND_REPEAT",
    "IMPULSE_SIGNATURE",
    "STRIPE_SIGNATURE",
    "CONFLICTING_EVIDENCE",
    "INSUFFICIENT_EVIDENCE",
    "PROBE_CONFIRMED",
}

VALID_QUERIES = {
    "QUERY_SPECTRAL",
    "QUERY_CONTEXT",
    "QUERY_ARTIFACT",
    "PROBE_BACKGROUND",
}


@dataclass
class RegionDecision:
    region_id: str
    action: Action
    reason_codes: List[str]
    evidence_refs: List[str] = field(default_factory=list)
    queries: List[str] = field(default_factory=list)
    confidence: float = 1.0
    rejected_reason: Optional[str] = None


class DecisionBackend(Protocol):
    backend_id: str

    def decide_batch(
        self,
        descriptors: List[Dict[str, Any]],
        iteration: int,
        stage: str = "INITIAL",
        probe_results: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[List[RegionDecision], Dict[str, Any]]:
        ...


def build_evidence_packet(
    descriptors: List[Dict[str, Any]],
    iteration: int,
    stage: str,
    probe_results: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Construct anonymous, leak-free, content-addressed evidence packet for Agent reasoning."""
    regions_out: List[Dict[str, Any]] = []
    for d in descriptors:
        rid = d["region_id"]
        sp = d["spectral"]
        spa = d["spatial"]
        art = d["artifact"]
        det = d["detector"]
        meta = d["metadata"]

        ev_list = [
            {
                "id": f"{rid}.E01",
                "code": "PRIMARY_TAIL_Q",
                "available": True,
                "value": round(float(det["q_primary"]), 6),
            },
            {
                "id": f"{rid}.E02",
                "code": "GRX0_TAIL_Q",
                "available": True,
                "value": round(float(det["q_grx0"]), 6),
            },
            {
                "id": f"{rid}.E03",
                "code": "CRD0_TAIL_Q",
                "available": det["q_crd0"] is not None,
                "value": round(float(det["q_crd0"]), 6) if det["q_crd0"] is not None else None,
            },
            {
                "id": f"{rid}.E04",
                "code": "MATERIAL_RESIDUAL_E_MAT",
                "available": sp["n_available_rings"] > 0,
                "value": round(float(sp["median_e_mat"]), 4),
            },
            {
                "id": f"{rid}.E05",
                "code": "MATERIAL_RESIDUAL_ETA",
                "available": sp["n_available_rings"] > 0,
                "value": round(float(sp["median_eta"]), 4),
            },
            {
                "id": f"{rid}.E06",
                "code": "ROBUST_DIFF_RMS",
                "available": sp["n_available_rings"] > 0,
                "value": round(float(sp["median_d_rms"]), 4),
            },
            {
                "id": f"{rid}.E07",
                "code": "BRIGHTNESS_PERCENTILE",
                "available": True,
                "value": round(float(sp["brightness_percentile"]), 4),
            },
            {
                "id": f"{rid}.E08",
                "code": "SPECTRAL_BLOCK_SUPPORT_OF_8",
                "available": True,
                "value": int(sp["spectral_block_support"]),
            },
            {
                "id": f"{rid}.E09",
                "code": "IMPULSE_3BAND_CONCENTRATION",
                "available": True,
                "value": round(float(sp["concentration_3band"]), 4),
            },
            {
                "id": f"{rid}.E10",
                "code": "SPATIAL_CORE_AREA_AND_COHERENCE",
                "available": True,
                "value": {
                    "area_core": int(spa["area_core"]),
                    "area_support": int(spa["area_support"]),
                    "spatial_cosine": round(float(spa["spatial_cosine"]), 4),
                    "scale_support": int(d["scale_support"]),
                },
            },
            {
                "id": f"{rid}.E11",
                "code": "EDGE_AND_REPEAT_EXPLANATION",
                "available": True,
                "value": {
                    "edge_explanation": round(float(spa["edge_explanation"]), 4),
                    "n_repeated_background": int(spa["n_repeated_background"]),
                    "touches_border": bool(spa["touches_border"]),
                },
            },
            {
                "id": f"{rid}.E12",
                "code": "STRIPE_ARTIFACT_METRICS",
                "available": True,
                "value": {
                    "stripe_energy_ratio": round(float(art["stripe_energy_ratio"]), 4),
                    "line_bias_z": round(float(art["line_bias_z"]), 3),
                    "line_coverage": round(float(art["line_coverage"]), 4),
                },
            },
            {
                "id": f"{rid}.E13",
                "code": "CONTINUUM_DEPTH",
                "available": bool(meta["continuum_available"]),
                "value": None,
                "reason": meta["continuum_unavailable_reason"],
            },
        ]

        if probe_results and rid in probe_results:
            ev_list.append(
                {
                    "id": f"{rid}.E14",
                    "code": "COUNTERFACTUAL_BACKGROUND_PROBE",
                    "available": True,
                    "value": probe_results[rid],
                }
            )

        regions_out.append(
            {
                "id": rid,
                "area_core": int(spa["area_core"]),
                "area_support": int(spa["area_support"]),
                "scale_support": int(d["scale_support"]),
                "evidence": ev_list,
            }
        )

    radiometry = {
        "wavelengths_available": bool(descriptors[0]["metadata"]["wavelength_nm_available"])
        if descriptors
        else False,
        "has_negative": bool(descriptors[0]["metadata"]["has_negative"]) if descriptors else False,
        "spectral_axis": descriptors[0]["metadata"]["spectral_axis"]
        if descriptors
        else "relative_band_order",
    }

    packet = {
        "schema_version": "psr-evidence-v1",
        "iteration": int(iteration),
        "stage": stage,
        "radiometry": radiometry,
        "regions": regions_out,
    }
    canonical = json.dumps(packet, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return packet, sha


class PhysicsBackend:
    """Deterministic Physics Controller (Ablation D) — zero external dependencies, 100% reproducible."""

    backend_id = "physics-deterministic-v1"

    def decide_batch(
        self,
        descriptors: List[Dict[str, Any]],
        iteration: int,
        stage: str = "INITIAL",
        probe_results: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[List[RegionDecision], Dict[str, Any]]:
        decisions: List[RegionDecision] = []

        for d in descriptors:
            rid = d["region_id"]
            sp = d["spectral"]
            spa = d["spatial"]
            art = d["artifact"]
            det = d["detector"]

            area_core = int(spa["area_core"])
            area_supp = int(spa["area_support"])
            scale_sup = int(d["scale_support"])
            q_g0 = float(det["q_grx0"])
            q_c0 = float(det["q_crd0"]) if det["q_crd0"] is not None else 1.0
            e_mat = float(sp["median_e_mat"])
            eta = float(sp["median_eta"])
            d_rms = float(sp["median_d_rms"])
            bright_pct = float(sp["brightness_percentile"])
            blk_sup = int(sp["spectral_block_support"])
            conc3 = float(sp["concentration_3band"])
            rough_d2 = float(sp["roughness_d2"])
            n_mat_rings = int(sp["n_strong_material_rings"])
            n_gain_rings = int(sp["n_gain_only_rings"])
            sp_cos = float(spa["spatial_cosine"])
            edge_exp = float(spa["edge_explanation"])
            n_rep = int(spa["n_repeated_background"])
            stripe_e = float(art["stripe_energy_ratio"])
            line_z = float(art["line_bias_z"])
            line_cov = float(art["line_coverage"])

            # Frozen boolean physics predicates
            impulse = (area_core <= 2) and (conc3 >= 0.65) and (rough_d2 >= 2.0)
            stripe = (stripe_e >= 0.35) and (line_z >= 4.0) and (line_cov >= 0.40)
            is_artifact = impulse or stripe

            strong_material = (n_mat_rings >= 2) or (e_mat >= 2.5 and eta >= 0.30)
            strong_contrast = (d_rms >= 2.8) and (
                max(spa["multiscale_score_contrast"], default=0.0) >= 3.0
            )
            coherent = (area_core >= 3) and (sp_cos >= 0.72) and (scale_sup >= 2)
            cross_supported = (q_g0 <= 0.025) and (q_c0 <= 0.025)

            # Background / false-alarm predicates:
            # 1) Gain/brightness-only scaling OR large coherent repeated/edge background structure
            # 2) Disagreement with local CRD (GRX global outlier that local CRD says is normal!)
            gain_explained = (n_gain_rings >= 2 or eta <= 0.20) and (bright_pct >= 0.90)
            edge_or_repeat = (edge_exp >= 0.55) or (n_rep >= 4)
            crd_rejects = (det["q_crd0"] is not None) and (q_c0 >= 0.08) and (q_g0 <= 0.02)
            large_bg_blob = (area_supp >= 25) and (q_c0 >= 0.04 or edge_or_repeat)

            is_background = (
                (gain_explained and edge_or_repeat and not strong_material)
                or (crd_rejects and not strong_material)
                or (large_bg_blob and (not cross_supported))
            )

            is_target = (
                strong_material
                and strong_contrast
                and coherent
                and (cross_supported or blk_sup >= 6)
                and (not crd_rejects)
            )
            is_point_target = (
                (area_core <= 2)
                and strong_material
                and (q_c0 <= 0.008)
                and (blk_sup >= 5)
                and (not is_artifact)
            )

            refs: List[str] = [f"{rid}.E01", f"{rid}.E04", f"{rid}.E05", f"{rid}.E10"]
            if det["q_crd0"] is not None:
                refs.append(f"{rid}.E03")

            if is_artifact and (is_target or is_point_target):
                decisions.append(
                    RegionDecision(rid, Action.ABSTAIN, ["CONFLICTING_EVIDENCE"], refs, confidence=0.5)
                )
            elif is_background and (is_target or is_point_target):
                decisions.append(
                    RegionDecision(rid, Action.ABSTAIN, ["CONFLICTING_EVIDENCE"], refs, confidence=0.5)
                )
            elif is_artifact:
                rc = ["STRIPE_SIGNATURE"] if stripe else ["IMPULSE_SIGNATURE"]
                decisions.append(RegionDecision(rid, Action.ARTIFACT, rc, refs + [f"{rid}.E12"]))
            elif is_background:
                rc = []
                if gain_explained:
                    rc.append("GAIN_EXPLAINED")
                if edge_exp >= 0.55:
                    rc.append("EDGE_EXPLAINED")
                if n_rep >= 4 or large_bg_blob:
                    rc.append("BACKGROUND_REPEAT")
                if not rc:
                    rc = ["EDGE_EXPLAINED"]
                decisions.append(RegionDecision(rid, Action.BACKGROUND, rc, refs + [f"{rid}.E11"]))
            elif is_target:
                rc = ["MATERIAL_DIFFERENCE", "SPATIAL_COHERENCE"]
                if cross_supported:
                    rc.append("DETECTOR_AGREEMENT")
                decisions.append(RegionDecision(rid, Action.TARGET, rc, refs))
            elif is_point_target:
                decisions.append(
                    RegionDecision(
                        rid, Action.POINT_TARGET, ["MATERIAL_DIFFERENCE", "DETECTOR_AGREEMENT"], refs
                    )
                )
            else:
                decisions.append(
                    RegionDecision(rid, Action.ABSTAIN, ["INSUFFICIENT_EVIDENCE"], refs, confidence=0.5)
                )

        return decisions, {"backend": self.backend_id, "cache_hit": True, "api_calls": 0}


def validate_agent_decisions(
    raw_obj: Dict[str, Any],
    packet: Dict[str, Any],
    packet_sha: str,
    stage: str,
) -> Tuple[List[RegionDecision], List[str]]:
    """Strict anti-hallucination validator enforcing schema, evidence refs, and safety rules."""
    errors: List[str] = []
    if not isinstance(raw_obj, dict):
        return [], ["Response is not a JSON object"]

    if raw_obj.get("packet_sha256") != packet_sha:
        errors.append(
            f"packet_sha256 mismatch: got {raw_obj.get('packet_sha256')}, expected {packet_sha}"
        )

    region_map = {r["id"]: r for r in packet["regions"]}
    ev_index = {}
    for r in packet["regions"]:
        for e in r["evidence"]:
            ev_index[e["id"]] = (r["id"], e)

    raw_decs = raw_obj.get("decisions", [])
    if not isinstance(raw_decs, list):
        return [], ["decisions field is not a list"]

    seen = set()
    validated: List[RegionDecision] = []
    for item in raw_decs:
        if not isinstance(item, dict):
            continue
        rid = item.get("region_id")
        if rid not in region_map or rid in seen:
            errors.append(f"Invalid or duplicate region_id: {rid}")
            continue
        seen.add(rid)

        act_str = item.get("action", "ABSTAIN")
        try:
            act = Action(act_str)
        except ValueError:
            errors.append(f"{rid}: invalid action {act_str} -> ABSTAIN")
            act = Action.ABSTAIN

        if stage == "REVIEW" and act == Action.QUERY:
            errors.append(f"{rid}: QUERY disallowed in REVIEW stage -> ABSTAIN")
            act = Action.ABSTAIN

        # Validate evidence_refs exist, are available, and belong to rid
        refs_raw = item.get("evidence_refs", [])
        clean_refs: List[str] = []
        hallucinated_ref = False
        for ref in refs_raw if isinstance(refs_raw, list) else []:
            if ref in ev_index and ev_index[ref][0] == rid and ev_index[ref][1].get("available"):
                clean_refs.append(ref)
            else:
                hallucinated_ref = True
                errors.append(f"{rid}: invalid/unavailable evidence_ref {ref}")

        if hallucinated_ref and act not in (Action.ABSTAIN, Action.QUERY):
            act = Action.ABSTAIN

        rc_raw = item.get("reason_codes", [])
        clean_rc = [c for c in (rc_raw if isinstance(rc_raw, list) else []) if c in VALID_REASON_CODES]
        if not clean_rc:
            clean_rc = ["INSUFFICIENT_EVIDENCE"]

        q_raw = item.get("queries", [])
        clean_q = [q for q in (q_raw if isinstance(q_raw, list) else []) if q in VALID_QUERIES][:2]
        if act != Action.QUERY:
            clean_q = []
        elif not clean_q:
            act = Action.ABSTAIN

        validated.append(
            RegionDecision(
                region_id=rid,
                action=act,
                reason_codes=clean_rc,
                evidence_refs=clean_refs,
                queries=clean_q,
                rejected_reason="HALLUCINATED_REF" if hallucinated_ref else None,
            )
        )

    # Fill any omitted regions safely with ABSTAIN
    for rid in region_map:
        if rid not in seen:
            errors.append(f"Missing decision for {rid} -> ABSTAIN")
            validated.append(
                RegionDecision(rid, Action.ABSTAIN, ["INSUFFICIENT_EVIDENCE"], [])
            )

    return validated, errors


class CodexCLIBackend:
    """Real LLM Reasoning Backend (Decision Engine E) via local Codex CLI + SHA-256 strict cache."""

    def __init__(
        self,
        cache_dir: Path,
        model: str = "gpt-6.2-sol",
        reasoning_effort: str = "medium",
        mode: str = "record",  # "record" | "replay_strict"
        codex_exe: Optional[str] = None,
        timeout_s: int = 300,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.mode = mode
        self.codex_exe = codex_exe or os.environ.get("CODEX_EXE") or shutil.which("codex") or "codex"
        self.timeout_s = timeout_s
        self.backend_id = f"codex-cli:{model}:{reasoning_effort}"

    def _system_prompt(self) -> str:
        return (
            "You are PSR-Agent, a rigorous hyperspectral anomaly detection physics-reasoning module. "
            "You receive an anonymous, GT-free JSON evidence packet describing candidate regions extracted "
            "from a hyperspectral anomaly score map. Your goal is to prevent Proposition-1 false-alarm "
            "amplification by accurately distinguishing:\n"
            "- TARGET: coherent anomaly with genuine spectral material residual (high E_MAT & ETA) and cross-detector or broad-band support.\n"
            "- POINT_TARGET: compact 1-2px anomaly with broad-band material residual and strong CRD support (not narrow-band impulse).\n"
            "- BACKGROUND: rare normal background or bright structure/edge (low ETA gain-only scaling, high edge/repeat explanation, or rejected by local CRD despite global GRX high score).\n"
            "- ARTIFACT: narrow-band impulse spike (high 3-band concentration) or full-line directional striping.\n"
            "- ABSTAIN: conflicting or insufficient evidence.\n"
            "- QUERY (ONLY in INITIAL stage): request deterministic follow-up (PROBE_BACKGROUND / QUERY_SPECTRAL / QUERY_CONTEXT / QUERY_ARTIFACT) when uncertain.\n\n"
            "STRICT ANTI-HALLUCINATION RULES:\n"
            "1. Return ONLY valid JSON matching the exact schema with NO markdown fences and NO extra text.\n"
            "2. Copy packet_sha256 verbatim.\n"
            "3. Every evidence_ref MUST exist in that region's evidence list AND have available=true. NEVER cite unavailable fields like CONTINUUM_DEPTH when available=false.\n"
            "4. NEVER invent wavelengths (nm) or semantic object names (airplane/ship/etc.).\n"
            "5. Output exactly one decision per region in the packet.\n"
            "Schema:\n"
            '{"packet_sha256":"<64-hex>","stage":"INITIAL|REVIEW","decisions":[{"region_id":"R001",'
            '"action":"TARGET|POINT_TARGET|BACKGROUND|ARTIFACT|ABSTAIN|QUERY",'
            '"reason_codes":["MATERIAL_DIFFERENCE|SPATIAL_COHERENCE|DETECTOR_AGREEMENT|GAIN_EXPLAINED|EDGE_EXPLAINED|BACKGROUND_REPEAT|IMPULSE_SIGNATURE|STRIPE_SIGNATURE|CONFLICTING_EVIDENCE|INSUFFICIENT_EVIDENCE|PROBE_CONFIRMED"],'
            '"evidence_refs":["R001.E01"],"queries":[]}]}'
        )

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / "psr-v1" / key[:2] / key

    def decide_batch(
        self,
        descriptors: List[Dict[str, Any]],
        iteration: int,
        stage: str = "INITIAL",
        probe_results: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[List[RegionDecision], Dict[str, Any]]:
        packet, packet_sha = build_evidence_packet(descriptors, iteration, stage, probe_results)
        sys_prompt = self._system_prompt()

        cache_payload = {
            "protocol_version": "psr-agent-v1",
            "backend": self.backend_id,
            "system_prompt_sha256": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
            "packet_sha256": packet_sha,
            "evidence_packet": packet,
        }
        cache_key = hashlib.sha256(
            json.dumps(cache_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cdir = self._cache_path(cache_key)
        val_file = cdir / "validated_response.json"

        if val_file.exists():
            cached = json.loads(val_file.read_text(encoding="utf-8"))
            decs = [
                RegionDecision(
                    region_id=x["region_id"],
                    action=Action(x["action"]),
                    reason_codes=x["reason_codes"],
                    evidence_refs=x["evidence_refs"],
                    queries=x.get("queries", []),
                    rejected_reason=x.get("rejected_reason"),
                )
                for x in cached["decisions"]
            ]
            return decs, {
                "backend": self.backend_id,
                "cache_hit": True,
                "cache_key": cache_key,
                "api_calls": 0,
                "validation_errors": cached.get("validation_errors", []),
            }

        if self.mode == "replay_strict":
            raise FileNotFoundError(
                f"Strict replay cache miss for key={cache_key} (stage={stage}, iter={iteration})"
            )

        # Invoke Codex CLI in isolated empty temp directory (zero workspace / GT exposure)
        full_prompt = (
            f"{sys_prompt}\n\n"
            f"packet_sha256: {packet_sha}\n"
            f"EVIDENCE_PACKET_JSON:\n{json.dumps(packet, ensure_ascii=True)}"
        )

        with tempfile.TemporaryDirectory(prefix="psr_agent_iso_") as tmpdir:
            out_path = Path(tmpdir) / "response.txt"
            cmd = [
                self.codex_exe,
                "exec",
                "-m",
                self.model,
                "-c",
                f'model_reasoning_effort="{self.reasoning_effort}"',
                "-s",
                "read-only",
                "--skip-git-repo-check",
                "-C",
                tmpdir,
                "-o",
                str(out_path),
                "-",
            ]
            proc = subprocess.run(
                cmd,
                input=full_prompt,
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=self.timeout_s,
            )
            raw_text = out_path.read_text(encoding="utf-8").strip() if out_path.exists() else ""

        # Strip optional markdown code fences if model included them
        cleaned = raw_text
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        # Extract JSON object defensively
        try:
            parsed = json.loads(cleaned)
        except Exception:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                try:
                    parsed = json.loads(cleaned[start : end + 1])
                except Exception:
                    parsed = {}
            else:
                parsed = {}

        decs, val_errors = validate_agent_decisions(parsed, packet, packet_sha, stage)

        # Atomic cache write
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "request.json").write_text(
            json.dumps(cache_payload, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        (cdir / "raw_response.json").write_text(
            json.dumps(
                {"returncode": proc.returncode, "raw_text": raw_text, "parsed": parsed},
                indent=2,
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )
        validated_dump = {
            "packet_sha256": packet_sha,
            "stage": stage,
            "validation_errors": val_errors,
            "decisions": [
                {
                    "region_id": d.region_id,
                    "action": d.action.value,
                    "reason_codes": d.reason_codes,
                    "evidence_refs": d.evidence_refs,
                    "queries": d.queries,
                    "rejected_reason": d.rejected_reason,
                }
                for d in decs
            ],
        }
        tmp_val = cdir / "validated_response.json.tmp"
        tmp_val.write_text(json.dumps(validated_dump, indent=2, ensure_ascii=True), encoding="utf-8")
        tmp_val.replace(val_file)

        return decs, {
            "backend": self.backend_id,
            "cache_hit": False,
            "cache_key": cache_key,
            "api_calls": 1,
            "validation_errors": val_errors,
        }
