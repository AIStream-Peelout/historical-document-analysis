# File name: eval_runner.py
# Date: 12/18/26
# Author: Isaac Godfried.
"""Resumable evaluation runner and paired comparator for E2, E4, E7, E8, and custom Stage A probes.

Materialises row lists from ``eval_v1.json`` by joining ``meta.row_id`` to ``v0_2/families/*.jsonl``,
renders prompts verbatim with the original Qwen chat template (supporting ``off`` / ``low`` /
``medium`` thinking modes over ``POST /v1/completions`` so altered LM Studio templates never block
thinking probes), yields to live production chat on every call via :mod:`lms_yield_gate`, writes
both ``output_text`` and ``answer`` fields (compatible with :func:`scorer.score_file`), and computes
paired document-level bootstrap comparisons between any two systems.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests

from src.finetuning.text27b import eval_metrics as em
from src.finetuning.text27b import paths as _paths
from src.finetuning.text27b import rows as _rows
from src.finetuning.text27b import scorer as _scorer
from src.finetuning.text27b import textnorm as tn
from src.models.ocr import lms_yield_gate

DEFAULT_BASE_URL = "http://localhost:1234"
DEFAULT_TEMPLATE = Path("logs/text_finetune_27b/eval_t27a/model_metadata/chat_template.original.jinja")
DEFAULT_MAX_NEW: Dict[str, int] = {
    "extract_relations": 1024,
    "catalogue_json": 1536,
    "describe_pgp": 1024,
    "canon_identify": 512,
    "canon_diff": 2048,
    "analyse_document": 2048,
    "rag_context": 2048,
    "translate_en": 2048,
    "translate_he": 2048,
}
THINK_MAX_NEW: Dict[str, int] = {"off": 2048, "low": 4096, "medium": 8192}
STOP_TOKENS: List[str] = ["<|im_end|>"]


def extract_eval_row_ids(eval_v1: Dict[str, Any], set_name: str,
                         families: Optional[Sequence[str]] = None) -> List[Tuple[str, Dict[str, Any]]]:
    """Extract ordered ``(row_id, extra_meta)`` pairs for a named set in ``eval_v1.json``.

    :param eval_v1: Parsed ``eval_v1.json`` dict.
    :param set_name: One of ``E2_test_stratified``, ``E2_read``, ``E7_noise_bands``,
        ``E5_excluded_treatments``, ``E8_canon_sample``, ``E8_canon``.
    :param families: Optional allow-list of family names (e.g. ``["translate_en", "catalogue_json"]``).
    :returns: Deduplicated list of ``(row_id, extra_meta)``.
    :raises KeyError: If ``set_name`` is unknown.
    """
    sets = eval_v1["sets"]
    fam_filter = set(families) if families else None
    seen: Set[str] = set()
    out: List[Tuple[str, Dict[str, Any]]] = []

    def _add(rid: Optional[str], extra: Dict[str, Any]) -> None:
        if not rid or rid in seen:
            return
        fam = extra.get("eval_family")
        if fam_filter and fam and fam not in fam_filter:
            return
        seen.add(rid)
        out.append((rid, extra))

    if set_name == "E2_test_stratified":
        sec = sets["E2_test_stratified"]
        for cell, items in sec["items"].items():
            fam = cell.split(":", 1)[0]
            for it in items:
                for rid in it.get("row_ids") or []:
                    _add(rid, {"eval_set": set_name, "eval_cell": cell, "eval_family": fam})
                for rid in it.get("twin_row_ids") or []:
                    _add(rid, {"eval_set": set_name, "eval_cell": f"{cell}:twin", "eval_family": fam})
        for cell, items in (sec.get("new_books", {}).get("items") or {}).items():
            fam = cell.split(":", 1)[0]
            for it in items:
                for rid in it.get("row_ids") or []:
                    _add(rid, {"eval_set": set_name, "eval_cell": cell, "eval_family": fam})
    elif set_name == "E2_read":
        sec = sets["E2_read"]
        for fam, items in sec["items"].items():
            for it in items:
                _add(it.get("row_id"), {"eval_set": set_name, "eval_family": fam, "band": it.get("band")})
    elif set_name == "E7_noise_bands":
        sec = sets["E7_noise_bands"]
        for fam, fdata in sec["families"].items():
            for it in fdata.get("items") or []:
                meta = {"eval_set": set_name, "eval_family": fam, "band": it.get("band"), "cer": it.get("cer")}
                _add(it.get("read_row_id"), dict(meta, e7_kind="read"))
                for rid in it.get("edition_row_ids") or []:
                    _add(rid, dict(meta, e7_kind="edition"))
    elif set_name == "E5_excluded_treatments":
        sec = sets["E5_excluded_treatments"]
        for it in sec.get("items") or []:
            for rid in it.get("row_ids") or []:
                _add(rid, {"eval_set": set_name, "eval_family": "analyse_document"})
    elif set_name in ("E8_canon_sample", "E8_canon"):
        sec = sets["E8_canon"]
        src = sec["sample"] if set_name == "E8_canon_sample" else sec["families"]
        for fam, rids in src.items():
            for rid in rids:
                _add(rid, {"eval_set": set_name, "eval_family": fam})
    else:
        raise KeyError(f"Unsupported eval set name: {set_name!r}")
    return out


def materialise_eval_rows(
    eval_v1_path: Path,
    families_dir: Path,
    set_name: str,
    out_path: Optional[Path] = None,
    families: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Join ``eval_v1.json`` row IDs against ``families/*.jsonl`` to build an executable row file.

    :param eval_v1_path: Path to ``eval_v1.json``.
    :param families_dir: Directory containing ``<family>.jsonl`` files.
    :param set_name: Eval set name (see :func:`extract_eval_row_ids`).
    :param out_path: Optional output JSONL path to write the materialised rows.
    :param families: Optional family allow-list.
    :returns: ``(materialised_rows, missing_row_ids)``.
    """
    eval_v1 = json.loads(Path(eval_v1_path).read_text(encoding="utf-8"))
    wanted_pairs = extract_eval_row_ids(eval_v1, set_name, families=families)
    wanted_ids = {rid for rid, _ in wanted_pairs}
    found: Dict[str, Dict[str, Any]] = {}
    for jf in sorted(Path(families_dir).glob("*.jsonl")):
        if len(found) == len(wanted_ids):
            break
        for row in _rows.read_jsonl(jf):
            rid = str(row.get("meta", {}).get("row_id") or "")
            if rid in wanted_ids and rid not in found:
                found[rid] = row
    rows_out: List[Dict[str, Any]] = []
    missing: List[str] = []
    for rid, extra in wanted_pairs:
        if rid not in found:
            missing.append(rid)
            continue
        row = json.loads(json.dumps(found[rid]))
        row.setdefault("meta", {}).update({k: v for k, v in extra.items() if v is not None})
        rows_out.append(row)
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(out_path).open("w", encoding="utf-8") as fh:
            for r in rows_out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows_out, missing


class _JinjaTokenizerAdapter:
    """Lightweight fallback wrapper using ``tokenizers.Tokenizer`` + ``jinja2`` for newer models
    (such as Qwen 4 ``TokenizersBackend``) unsupported by older ``transformers`` installs.
    """

    def __init__(self, tokenizer_dir: Path) -> None:
        """Load ``tokenizer.json`` from ``tokenizer_dir``.

        :param tokenizer_dir: Model directory containing ``tokenizer.json``.
        """
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))

    def __call__(self, text: str, add_special_tokens: bool = False) -> Dict[str, List[int]]:
        """Tokenize ``text`` returning ``{"input_ids": [...]}``."""
        return {"input_ids": self._tok.encode(text, add_special_tokens=add_special_tokens).ids}

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        chat_template: str,
        enable_thinking: bool = False,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        """Render ``chat_template`` via Jinja2, stripping HF ``{% generation %}`` mask tags."""
        import jinja2
        import re as _re

        cleaned = _re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", chat_template)
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        tmpl = env.from_string(cleaned)
        kw: Dict[str, Any] = {
            "messages": list(messages),
            "enable_thinking": enable_thinking,
            "add_generation_prompt": add_generation_prompt,
        }
        if reasoning_effort is not None:
            kw["reasoning_effort"] = reasoning_effort
        return tmpl.render(**kw)


def load_eval_tokenizer(tokenizer_path: Path) -> Any:
    """Load a local Hugging Face tokenizer, falling back to :class:`_JinjaTokenizerAdapter`.

    :param tokenizer_path: Local model directory.
    :returns: Tokenizer object supporting ``apply_chat_template`` and ``__call__``.
    """
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    except ValueError:
        return _JinjaTokenizerAdapter(Path(tokenizer_path))


def render_prompt(tokenizer: Any, template_text: str, messages: List[Dict[str, str]],
                  thinking_mode: str = "off") -> str:
    """Render system + user turns with the original Qwen chat template for raw completion.

    :param tokenizer: HuggingFace tokenizer (or :class:`_JinjaTokenizerAdapter`) matching the served model.
    :param template_text: Contents of ``chat_template.original.jinja`` or ``chat_template.jinja``.
    :param messages: System and user message dicts (assistant turns excluded).
    :param thinking_mode: ``off`` (empty think block pre-filled), ``low``, or ``medium``.
    :returns: Rendered prompt string.
    :raises ValueError: If ``thinking_mode`` is invalid or off-mode render lacks the empty think block.
    """
    if thinking_mode not in ("off", "low", "medium"):
        raise ValueError(f"Unsupported thinking_mode {thinking_mode!r}")
    kwargs: Dict[str, Any] = {
        "chat_template": template_text,
        "enable_thinking": thinking_mode != "off",
        "add_generation_prompt": True,
        "tokenize": False,
    }
    if thinking_mode != "off":
        kwargs["reasoning_effort"] = thinking_mode
    text = tokenizer.apply_chat_template(messages, **kwargs)
    if thinking_mode == "off" and not text.endswith(("<think>\n\n</think>\n\n", "<think></think>")):
        raise ValueError("Off-mode prompt render did not end with empty <think> block")
    return text


def split_thinking(text: str, thinking_mode: str) -> Tuple[str, str, bool]:
    """Split raw completion text into ``(thinking, answer, think_unclosed)``.

    :param text: Raw text returned by ``/v1/completions``.
    :param thinking_mode: ``off``, ``low``, or ``medium``.
    :returns: ``(thinking_text, answer_text, think_unclosed)``.
    """
    if thinking_mode == "off":
        stripped = text.lstrip()
        if stripped.startswith("<think>") and "</think>" in stripped:
            think, ans = stripped.split("</think>", 1)
            return think.replace("<think>", "", 1).strip(), ans.strip(), False
        return "", text.strip(), False
    if "</think>" in text:
        think, ans = text.split("</think>", 1)
        return think.replace("<think>", "", 1).strip(), ans.strip(), False
    return text.replace("<think>", "", 1).strip(), "", True


def run_rows(
    rows_path: Path,
    out_path: Path,
    model_id: str,
    system: str,
    precision: str,
    tokenizer_path: Path,
    template_path: Path = DEFAULT_TEMPLATE,
    thinking_mode: str = "off",
    max_tokens_override: Optional[int] = None,
    base_url: str = DEFAULT_BASE_URL,
    limit: Optional[int] = None,
    attempts: int = 3,
    timeout_s: int = 1800,
) -> Dict[str, Any]:
    """Run all uncompleted rows in ``rows_path`` serially against LM Studio with chat yield gating.

    :param rows_path: Materialised JSONL of rows (messages + meta.row_id).
    :param out_path: Output JSONL (appended per row, resumable).
    :param model_id: LM Studio model identifier.
    :param system: Human-readable system label recorded in every output row.
    :param precision: Quantisation / precision label (e.g. ``4bit``, ``8bit``).
    :param tokenizer_path: Local directory containing the model tokenizer.
    :param template_path: Path to ``chat_template.original.jinja``.
    :param thinking_mode: ``off``, ``low``, or ``medium``.
    :param max_tokens_override: Optional fixed ``max_tokens`` cap for every row.
    :param base_url: LM Studio base URL.
    :param limit: Optional maximum number of rows to process.
    :param attempts: Retry attempts on transient HTTP errors.
    :param timeout_s: Per-request HTTP timeout in seconds.
    :returns: Summary counts dict.
    """
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("LMS_YIELD_MODE", "on")
    os.environ.setdefault("LMS_YIELD_DIR", str(Path("logs/lms_yield").resolve()))
    os.environ.setdefault("LMS_CLI", str(Path.home() / ".lmstudio/bin/lms"))

    tokenizer = load_eval_tokenizer(Path(tokenizer_path))
    template_text = Path(template_path).read_text(encoding="utf-8")
    all_rows = list(_rows.read_jsonl(rows_path))
    if limit is not None:
        all_rows = all_rows[:limit]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: Set[Tuple[str, str]] = set()
    if out_path.exists():
        for rec in _rows.read_jsonl(out_path):
            if not rec.get("error"):
                done.add((str(rec["row_id"]), str(rec.get("thinking_mode", "off"))))

    todo = [r for r in all_rows if (str(r["meta"]["row_id"]), thinking_mode) not in done]
    print(f"[{system} ({precision}) mode={thinking_mode}] total={len(all_rows)} done={len(done)} todo={len(todo)}", flush=True)

    n_ok, n_err, n_mismatch = 0, 0, 0
    for idx, row in enumerate(todo, 1):
        meta = row["meta"]
        fam = meta.get("family") or meta.get("task") or "unknown"
        msgs = [m for m in row["messages"] if m.get("role") != "assistant"]
        prompt = render_prompt(tokenizer, template_text, msgs, thinking_mode=thinking_mode)
        expected_tokens = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        max_new = max_tokens_override or (
            THINK_MAX_NEW[thinking_mode] if thinking_mode != "off" else DEFAULT_MAX_NEW.get(fam, 2048)
        )
        rec: Dict[str, Any] = {
            "row_id": str(meta["row_id"]),
            "pgpid": meta.get("pgpid"),
            "family": fam,
            "condition": meta.get("condition"),
            "lang_class": meta.get("lang_class"),
            "eval_set": meta.get("eval_set"),
            "eval_cell": meta.get("eval_cell"),
            "band": meta.get("band"),
            "system": system,
            "model": model_id,
            "precision": precision,
            "thinking_mode": thinking_mode,
            "max_tokens": max_new,
            "temperature": 0.0,
            "seed": 3407,
            "prompt_tokens_expected": expected_tokens,
            "attempts": [],
        }
        for attempt in range(1, attempts + 1):
            lms_yield_gate.wait_for_chat_idle(site=f"eval_runner:{model_id}", base_url=f"{base_url}/v1")
            started = time.monotonic()
            try:
                with lms_yield_gate.own_call(model_id):
                    resp = requests.post(
                        f"{base_url}/v1/completions",
                        json={
                            "model": model_id,
                            "prompt": prompt,
                            "max_tokens": max_new,
                            "temperature": 0.0,
                            "seed": 3407,
                            "stop": STOP_TOKENS,
                            "stream": False,
                        },
                        timeout=timeout_s,
                    )
                body = resp.json()
            except (requests.RequestException, ValueError) as exc:
                rec["attempts"].append({"attempt": attempt, "error": str(exc)[:300]})
                time.sleep(15 * attempt)
                continue
            if resp.status_code != 200 or not isinstance(body, dict) or not body.get("choices"):
                rec["attempts"].append({"attempt": attempt, "status": resp.status_code, "body": str(body)[:300]})
                time.sleep(15 * attempt)
                continue
            choice = body["choices"][0]
            raw_text = choice.get("text") or ""
            thinking, answer, unclosed = split_thinking(raw_text, thinking_mode)
            usage = body.get("usage") or {}
            pt_match = usage.get("prompt_tokens") == expected_tokens
            rec.update({
                "status": 200,
                "finish_reason": choice.get("finish_reason"),
                "output_text": answer,
                "answer": answer,
                "thinking": thinking,
                "thinking_tokens": len(tokenizer(thinking, add_special_tokens=False)["input_ids"]) if thinking else 0,
                "think_unclosed": unclosed,
                "cut_off": choice.get("finish_reason") == "length",
                "usage": usage,
                "seconds": round(time.monotonic() - started, 1),
                "prompt_tokens_match": pt_match,
                "created_at": datetime.now(timezone.utc).isoformat(),
            })
            n_ok += 1
            if not pt_match:
                n_mismatch += 1
            break
        else:
            rec["error"] = f"{attempts} attempts failed"
            rec["created_at"] = datetime.now(timezone.utc).isoformat()
            n_err += 1
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[{idx}/{len(todo)}] {rec['row_id']} {fam} finish={rec.get('finish_reason')} "
            f"chars={len(rec.get('output_text', ''))} think={rec.get('thinking_tokens', 0)} {rec.get('seconds')}s"
            + ("" if rec.get("prompt_tokens_match", True) else " PROMPT-MISMATCH")
            + (f" ERROR {rec['error']}" if rec.get("error") else ""),
            flush=True,
        )
    return {"total": len(all_rows), "done_before": len(done), "ok": n_ok, "err": n_err, "mismatches": n_mismatch}


def compare_systems(
    rows_path: Path,
    hyps_a_path: Path,
    hyps_b_path: Path,
    label_a: str,
    label_b: str,
    scholars_csv: Optional[Path] = None,
    n_boot: int = _scorer.N_BOOT,
    seed: int = _scorer.SEED,
) -> Dict[str, Any]:
    """Score two systems on the same materialised row file and compute paired bootstrap contrasts.

    :param rows_path: Materialised rows JSONL.
    :param hyps_a_path: Outputs JSONL of system A (must carry ``row_id`` and ``output_text`` or ``answer``).
    :param hyps_b_path: Outputs JSONL of system B.
    :param label_a: Display name of system A (e.g. ``t27b-8bit``).
    :param label_b: Display name of system B (e.g. ``stock27b-4bit``).
    :param scholars_csv: Optional PGP ``sources.csv`` path for scholar surnames.
    :param n_boot: Bootstrap resamples.
    :param seed: Random seed.
    :returns: Dict with ``cells_a``, ``cells_b``, and paired ``contrasts`` per ``(family, condition, lang_class)``.
    """
    def _load_hyps(path: Path) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for rec in _rows.read_jsonl(path):
            if rec.get("error"):
                continue
            txt = rec.get("output_text")
            if txt is None:
                txt = rec.get("answer")
            out[str(rec["row_id"])] = txt or ""
        return out

    ha, hb = _load_hyps(hyps_a_path), _load_hyps(hyps_b_path)
    scholars = tn.scholar_surnames(scholars_csv) if scholars_csv and Path(scholars_csv).exists() else set()
    scored_a: List[Dict[str, Any]] = []
    scored_b: List[Dict[str, Any]] = []
    by_cell_a: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    by_cell_b: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = defaultdict(dict)

    for row in _rows.read_jsonl(rows_path):
        rid = str(row["meta"]["row_id"])
        cell = (row["meta"].get("family"), row["meta"].get("condition"), row["meta"].get("lang_class"))
        if rid in ha:
            sa = _scorer.score_output(row, ha[rid], scholars)
            scored_a.append(sa)
            by_cell_a[cell][rid] = sa
        if rid in hb:
            sb = _scorer.score_output(row, hb[rid], scholars)
            scored_b.append(sb)
            by_cell_b[cell][rid] = sb

    contrasts: List[Dict[str, Any]] = []
    for cell in sorted(set(by_cell_a) & set(by_cell_b), key=lambda x: tuple(str(v) for v in x)):
        fam, cond, lang = cell
        rids = sorted(set(by_cell_a[cell]) & set(by_cell_b[cell]))
        if not rids:
            continue
        ra = [by_cell_a[cell][i] for i in rids]
        rb = [by_cell_b[cell][i] for i in rids]
        entry: Dict[str, Any] = {
            "family": fam, "condition": cond, "lang_class": lang,
            "system_a": label_a, "system_b": label_b, "n": len(rids), "metrics": {},
        }
        if fam in ("translate_en", "translate_he"):
            entry["metrics"]["chrfpp"] = _scorer.paired_bootstrap_stats(
                _scorer._row_stats(ra), _scorer._row_stats(rb), n_boot=n_boot, seed=seed
            )
            dense_idx = [i for i, x in enumerate(ra) if (x.get("numbers") or {}).get("n_ref", 0) >= 3]
            if dense_idx:
                na_l = [ra[i]["numbers"] for i in dense_idx]
                nb_l = [rb[i]["numbers"] for i in dense_idx]
                entry["metrics"]["number_recall"] = em.paired_bootstrap_ratio(
                    [x["tp"] for x in na_l], [x["n_ref"] for x in na_l],
                    [x["tp"] for x in nb_l], [x["n_ref"] for x in nb_l], n_boot=n_boot, seed=seed,
                )
                entry["metrics"]["number_precision"] = em.paired_bootstrap_ratio(
                    [x["tp"] for x in na_l], [x["n_hyp"] for x in na_l],
                    [x["tp"] for x in nb_l], [x["n_hyp"] for x in nb_l], n_boot=n_boot, seed=seed,
                )
        elif fam == "catalogue_json":
            cat_specs = {
                "type_acc": lambda r: (1.0 if r.get("type_ok") else 0.0, 1.0),
                "date_acc2": lambda r: (1.0 if r.get("date_ok2") else 0.0, 1.0 if r.get("ref_date") else 0.0),
                "date_acc2_in_text": lambda r: (
                    1.0 if (r.get("ref_date") and r.get("date_in_text") and r.get("date_ok2")) else 0.0,
                    1.0 if (r.get("ref_date") and r.get("date_in_text")) else 0.0,
                ),
                "people_grounded_tolerant": lambda r: (
                    float((r.get("people_grounding") or {}).get("grounded_tolerant", 0)),
                    float((r.get("people_grounding") or {}).get("n", 0)),
                ),
                "unsupported_tolerant_per_summary": lambda r: (
                    float((r.get("summary_specifics") or {}).get("unsupported_tolerant", 0)),
                    1.0 if r.get("summary_specifics") else 0.0,
                ),
                "supported_tolerant_per_summary": lambda r: (
                    float((r.get("summary_specifics") or {}).get("grounded_tolerant", 0)),
                    1.0 if r.get("summary_specifics") else 0.0,
                ),
            }
            for mname, fn in cat_specs.items():
                na_v, da_v = zip(*(fn(r) for r in ra))
                nb_v, db_v = zip(*(fn(r) for r in rb))
                entry["metrics"][mname] = em.paired_bootstrap_ratio(na_v, da_v, nb_v, db_v, n_boot=n_boot, seed=seed)
        elif fam == "extract_relations":
            entry["metrics"].update(_scorer.relations_contrasts(ra, rb, n_boot=n_boot, seed=seed))
        contrasts.append(entry)

    return {
        "scorer_version": _scorer.SCORER_VERSION,
        "system_a": label_a,
        "system_b": label_b,
        "cells_a": _scorer.aggregate_scored(scored_a, n_boot=n_boot, seed=seed),
        "cells_b": _scorer.aggregate_scored(scored_b, n_boot=n_boot, seed=seed),
        "contrasts": contrasts,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for ``materialise``, ``run``, and ``compare``."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    mat = sub.add_parser("materialise", help="join eval_v1.json row IDs to families/*.jsonl")
    mat.add_argument("--eval-v1", type=Path, default=Path("logs/text_finetune_27b/v0_2/eval_v1.json"))
    mat.add_argument("--families-dir", type=Path, default=Path("logs/text_finetune_27b/v0_2/families"))
    mat.add_argument("--set", required=True, dest="set_name")
    mat.add_argument("--families", nargs="*", default=None)
    mat.add_argument("--out", type=Path, required=True)

    run = sub.add_parser("run", help="run LM Studio completions over a materialised rows JSONL")
    run.add_argument("--rows", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--model-id", required=True)
    run.add_argument("--system", required=True)
    run.add_argument("--precision", required=True)
    run.add_argument("--tokenizer", type=Path, required=True)
    run.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    run.add_argument("--thinking-mode", default="off", choices=("off", "low", "medium"))
    run.add_argument("--max-tokens", type=int, default=None)
    run.add_argument("--limit", type=int, default=None)

    cmp_p = sub.add_parser("compare", help="score two output files and compute paired bootstrap contrasts")
    cmp_p.add_argument("--rows", type=Path, required=True)
    cmp_p.add_argument("--hyps-a", type=Path, required=True)
    cmp_p.add_argument("--hyps-b", type=Path, required=True)
    cmp_p.add_argument("--label-a", required=True)
    cmp_p.add_argument("--label-b", required=True)
    cmp_p.add_argument("--out", type=Path, required=True)
    cmp_p.add_argument("--n-boot", type=int, default=_scorer.N_BOOT)

    args = ap.parse_args(argv)
    if args.cmd == "materialise":
        rows, missing = materialise_eval_rows(args.eval_v1, args.families_dir, args.set_name, args.out, args.families)
        print(json.dumps({"set": args.set_name, "rows": len(rows), "missing": len(missing)}, indent=1))
        return 0 if not missing else 1
    if args.cmd == "run":
        res = run_rows(
            args.rows, args.out, args.model_id, args.system, args.precision, args.tokenizer,
            template_path=args.template, thinking_mode=args.thinking_mode,
            max_tokens_override=args.max_tokens, limit=args.limit,
        )
        print(json.dumps(res, indent=1))
        return 0 if res["err"] == 0 else 1
    p = _paths.load_paths()
    res = compare_systems(
        args.rows, args.hyps_a, args.hyps_b, args.label_a, args.label_b,
        scholars_csv=p.pgp_raw / "sources.csv", n_boot=args.n_boot,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"contrasts": len(res["contrasts"])}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
