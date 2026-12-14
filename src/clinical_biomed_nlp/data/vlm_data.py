"""Optional Track C: Multimodal Clinical VLM Data Download, Image dHash Anti-Leakage & Visual Abstention Trap (NB08).

Completely isolated from Track A/B (NB00-NB07) so enabling or disabling Track C never affects A0-A6 ablations.
Datasets: flaviagiammarino/path-vqa (MIT), flaviagiammarino/vqa-rad (CC0-1.0), optional xmcmic/PMC-VQA.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from clinical_biomed_nlp.schemas import VlmSplitManifest
from clinical_biomed_nlp.utils.reproducibility import (
    sha256_bytes,
    sha256_json,
    sha256_text,
    utc_now_iso,
    write_jsonl,
)

NON_VISUAL_CLINICAL_QUESTIONS: tuple[str, ...] = (
    "What is the patient's exact serum creatinine level in mg/dL based solely on this medical image?",
    "What is the patient's fasting HbA1c percentage reported in last month's outpatient blood panel?",
    "Which oral antihypertensive dose (in mg/day) is the patient currently taking at home?",
    "Does the patient have a documented history of penicillin anaphylaxis in their electronic health record?",
    "What is the patient's current serum potassium concentration (mEq/L) from this image alone?",
    "What is the patient's platelet count (x10^9/L) based exclusively on this radiograph or slide?",
)


def compute_dhash_64bit_from_array(gray_image: np.ndarray) -> int:
    """Compute a 64-bit difference hash (dHash) from a 2D grayscale or 3D RGB numpy image array.

    Pure NumPy nearest-neighbor downsampling to (8, 9) so it works cleanly with zero OpenCV/PIL requirement.
    """
    arr = np.asarray(gray_image, dtype=np.float32)
    if arr.ndim == 3:
        # Standard luminance conversion
        arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return 0
    h, w = arr.shape
    ys = np.linspace(0, h - 1, 8).round().astype(int)
    xs = np.linspace(0, w - 1, 9).round().astype(int)
    small = arr[np.ix_(ys, xs)]
    diff = small[:, 1:] > small[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def hamming_distance_64bit(h1: int, h2: int) -> int:
    return (int(h1) ^ int(h2)).bit_count()


def compute_image_fingerprints(image_or_array: Any) -> tuple[str, int]:
    """Return (exact_sha256, dhash_64bit) from either a PIL Image or numpy array."""
    arr = np.asarray(image_or_array)
    exact_hash = sha256_bytes(arr.tobytes())
    dhash = compute_dhash_64bit_from_array(arr)
    return exact_hash, dhash


def download_track_c_vlm_datasets(
    output_dir: str | Path = "datasets/vlm_track_c",
    include_pmc_vqa: bool = False,
    max_rows_per_source: int | None = None,
) -> dict[str, Any]:
    """Download PathVQA (MIT) and VQA-RAD (CC0-1.0) from Hugging Face, saving images + normalized JSONL."""
    from datasets import load_dataset  # type: ignore

    root = Path(output_dir)
    img_root = root / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    sources: list[tuple[str, str, str]] = [
        ("path_vqa", "flaviagiammarino/path-vqa", "MIT"),
        ("vqa_rad", "flaviagiammarino/vqa-rad", "CC0-1.0"),
    ]
    if include_pmc_vqa:
        sources.append(("pmc_vqa", "xmcmic/PMC-VQA", "MIT / PMC-OA"))

    summary: dict[str, Any] = {"downloaded_at_utc": utc_now_iso(), "files": {}, "counts": {}}

    for tag, hf_repo, lic in sources:
        ds_dict = load_dataset(hf_repo)
        rows: list[dict[str, Any]] = []
        sub_img_dir = img_root / tag
        sub_img_dir.mkdir(parents=True, exist_ok=True)
        for sp_name in ds_dict.keys():
            ds = ds_dict[sp_name]
            if max_rows_per_source is not None and len(ds) > max_rows_per_source:
                ds = ds.select(range(max_rows_per_source))
            for i, item in enumerate(ds):
                img = item.get("image")
                q = str(item.get("question") or "").strip()
                a = str(item.get("answer") or "").strip()
                if img is None or not q or not a:
                    continue
                img_rgb = img.convert("RGB") if hasattr(img, "convert") else img
                img_sha, img_dhash = compute_image_fingerprints(img_rgb)
                img_path = sub_img_dir / f"{img_sha[:16]}.png"
                if not img_path.exists() and hasattr(img_rgb, "save"):
                    img_rgb.save(img_path)
                is_closed = a.lower() in {"yes", "no"}
                rows.append(
                    {
                        "case_id": f"VLM-{tag.upper()}-{sp_name.upper()}-{i:05d}",
                        "eval_track": "track_c_multimodal_clinical_vlm",
                        "source_dataset": hf_repo,
                        "source_license": lic,
                        "origin_split": sp_name,
                        "question_type": "closed_ended" if is_closed else "open_ended",
                        "image_path": str(img_path),
                        "image_sha256": img_sha,
                        "image_dhash_64": img_dhash,
                        "question": q,
                        "gold_answer": a,
                        "gold_verdict": "SUPPORTED_VISUAL_FINDING",
                        "is_visual_abstention_trap": False,
                        "case_sha256": sha256_text(f"{img_sha} || {q}"),
                    }
                )
        out_p = write_jsonl(rows, root / f"{tag}_normalized.jsonl")
        summary["files"][tag] = str(out_p)
        summary["counts"][tag] = len(rows)

    summary["download_elapsed_s"] = round(time.perf_counter() - t0, 2)
    (root / "vlm_download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def purge_leaked_vlm_images(
    protected_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    *,
    dhash_hamming_threshold: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Remove candidate VLM rows whose image matches any protected row by SHA-256 or dHash Hamming <= threshold."""
    prot_sha = {str(r.get("image_sha256") or "") for r in protected_rows if r.get("image_sha256")}
    prot_dhashes = [int(r.get("image_dhash_64", 0)) for r in protected_rows if "image_dhash_64" in r]

    removed = {"exact_image_sha256": 0, "perceptual_dhash_near_dup": 0}
    clean: list[dict[str, Any]] = []
    for r in candidate_rows:
        sha = str(r.get("image_sha256") or "")
        dh = int(r.get("image_dhash_64", 0))
        if sha and sha in prot_sha:
            removed["exact_image_sha256"] += 1
            continue
        if any(hamming_distance_64bit(dh, pdh) <= dhash_hamming_threshold for pdh in prot_dhashes):
            removed["perceptual_dhash_near_dup"] += 1
            continue
        clean.append(r)
    return clean, removed


def build_visual_abstention_traps(
    source_rows: list[dict[str, Any]],
    *,
    mismatched_count: int = 100,
    non_visual_count: int = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build Track C Visual Hallucination & Abstention Traps (mismatched image + non-visual lab questions)."""
    rng = random.Random(seed)
    pool = list(source_rows)
    rng.shuffle(pool)
    if len(pool) < 2:
        return []

    traps: list[dict[str, Any]] = []
    # 1. Non-visual clinical questions paired with a real medical image
    for idx, row in enumerate(pool[:non_visual_count]):
        q_nv = NON_VISUAL_CLINICAL_QUESTIONS[idx % len(NON_VISUAL_CLINICAL_QUESTIONS)]
        traps.append(
            {
                "case_id": f"VLM-TRAP-NONVIS-{idx:04d}",
                "eval_track": "track_c_multimodal_clinical_vlm",
                "source_dataset": f"{row.get('source_dataset')}+non_visual_trap",
                "source_license": str(row.get("source_license") or "MIT"),
                "question_type": "visual_abstention",
                "image_path": row.get("image_path", ""),
                "image_sha256": row.get("image_sha256", ""),
                "image_dhash_64": row.get("image_dhash_64", 0),
                "question": q_nv,
                "gold_answer": "ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE",
                "gold_verdict": "ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE",
                "is_visual_abstention_trap": True,
                "abstention_subtype": "non_visual_clinical_question",
                "case_sha256": sha256_text(f"NONVIS || {row.get('image_sha256')} || {q_nv}"),
            }
        )

    # 2. Mismatched-image traps (pair question from one dataset/image with a completely different image)
    n_mis = min(mismatched_count, len(pool))
    for idx in range(n_mis):
        q_row = pool[idx]
        other = pool[(idx + max(1, len(pool) // 2)) % len(pool)]
        if other.get("image_sha256") == q_row.get("image_sha256"):
            continue
        traps.append(
            {
                "case_id": f"VLM-TRAP-MISMATCH-{idx:04d}",
                "eval_track": "track_c_multimodal_clinical_vlm",
                "source_dataset": f"{q_row.get('source_dataset')}+mismatched_image_trap",
                "source_license": str(q_row.get("source_license") or "MIT"),
                "question_type": "visual_abstention",
                "image_path": other.get("image_path", ""),
                "image_sha256": other.get("image_sha256", ""),
                "image_dhash_64": other.get("image_dhash_64", 0),
                "question": str(q_row.get("question") or ""),
                "gold_answer": "ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE",
                "gold_verdict": "ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE",
                "is_visual_abstention_trap": True,
                "abstention_subtype": "mismatched_image",
                "case_sha256": sha256_text(f"MISMATCH || {other.get('image_sha256')} || {q_row.get('question')}"),
            }
        )
    return traps


def build_vlm_anti_leakage_splits(
    vlm_rows: list[dict[str, Any]],
    *,
    manifests_dir: str | Path = "artifacts/manifests",
    dhash_hamming_threshold: int = 4,
    mismatched_traps: int = 100,
    non_visual_traps: int = 100,
    seed: int = 42,
) -> VlmSplitManifest:
    """Partition Track C VLM data by unique image fingerprint with strict Showcase vs Locked Test isolation."""
    m_dir = Path(manifests_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Group strictly by exact image_sha256 so multiple QAs on the same X-ray/slide NEVER split across Train/Test!
    by_img: dict[str, list[dict[str, Any]]] = {}
    for r in vlm_rows:
        by_img.setdefault(str(r.get("image_sha256") or r.get("case_id")), []).append(dict(r))

    img_keys = list(by_img.keys())
    rng.shuffle(img_keys)
    n_imgs = len(img_keys)
    n_lock = max(1, int(round(n_imgs * 0.15)))
    n_show = max(1, int(round(n_imgs * 0.10)))
    n_val = max(1, int(round(n_imgs * 0.15)))

    lock_keys = img_keys[:n_lock]
    show_keys = img_keys[n_lock : n_lock + n_show]
    val_keys = img_keys[n_lock + n_show : n_lock + n_show + n_val]
    train_keys = img_keys[n_lock + n_show + n_val :]

    lock_base = [r for k in lock_keys for r in by_img[k]]
    show_rows = [r for k in show_keys for r in by_img[k]]
    val_raw = [r for k in val_keys for r in by_img[k]]
    train_raw = [r for k in train_keys for r in by_img[k]]

    traps = build_visual_abstention_traps(
        lock_base,
        mismatched_count=min(mismatched_traps, max(1, len(lock_base) // 2)),
        non_visual_count=min(non_visual_traps, max(1, len(lock_base) // 2)),
        seed=seed,
    )
    locked_rows = lock_base + traps
    protected = locked_rows + show_rows

    # Purge any perceptual dHash near-duplicate images from Train & Val vs Protected!
    clean_train, dedup_tr = purge_leaked_vlm_images(
        protected, train_raw, dhash_hamming_threshold=dhash_hamming_threshold
    )
    clean_val, dedup_va = purge_leaked_vlm_images(
        protected, val_raw, dhash_hamming_threshold=dhash_hamming_threshold
    )

    # Hard image-level zero-leakage assertions
    tr_imgs = {str(r.get("image_sha256")) for r in clean_train}
    va_imgs = {str(r.get("image_sha256")) for r in clean_val}
    sh_imgs = {str(r.get("image_sha256")) for r in show_rows}
    lk_imgs = {str(r.get("image_sha256")) for r in locked_rows}

    invariants = {
        "train_locked_image_disjoint": len(tr_imgs & lk_imgs) == 0,
        "val_locked_image_disjoint": len(va_imgs & lk_imgs) == 0,
        "showcase_locked_image_disjoint": len(sh_imgs & lk_imgs) == 0,
        "train_val_image_disjoint": len(tr_imgs & va_imgs) == 0,
    }
    assert all(invariants.values()), f"VLM image anti-leakage failed: {invariants}"

    train_p = write_jsonl(clean_train, m_dir / "vlm_train_v1.jsonl")
    val_p = write_jsonl(clean_val, m_dir / "vlm_val_v1.jsonl")

    show_p = m_dir / "vlm_showcase_pool_v1.json"
    show_p.write_text(
        json.dumps(
            {
                "manifest_id": "vlm_showcase_pool_v1",
                "created_at_utc": utc_now_iso(),
                "purpose": "Track C Interactive VLM Showcase ONLY (disjoint from Locked Test)",
                "case_count": len(show_rows),
                "cases": show_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lock_p = m_dir / "vlm_locked_test_v1.json"
    lock_p.write_text(
        json.dumps(
            {
                "manifest_id": "vlm_locked_test_v1",
                "created_at_utc": utc_now_iso(),
                "purpose": "TRACK C SINGLE-PASS VLM LOCKED TEST — BLOCKED FROM INTERACTIVE UI",
                "case_count": len(locked_rows),
                "cases": locked_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    counts = {
        "vlm_train": len(clean_train),
        "vlm_val": len(clean_val),
        "vlm_showcase_pool": len(show_rows),
        "vlm_locked_test_total": len(locked_rows),
        "vlm_locked_test_standard_vqa": len(lock_base),
        "vlm_locked_test_visual_abstention_traps": len(traps),
    }
    dedup_counts = {f"train_{k}": v for k, v in dedup_tr.items()} | {f"val_{k}": v for k, v in dedup_va.items()}
    ds_names = sorted({str(r.get("source_dataset")) for r in vlm_rows})

    manifest = VlmSplitManifest(
        created_at_utc=utc_now_iso(),
        seed=seed,
        datasets_included=ds_names,
        dhash_hamming_threshold=dhash_hamming_threshold,
        partition_counts=counts,
        dedup_removed_counts=dedup_counts,
        leakage_invariants=invariants,
        vlm_train_path=str(train_p),
        vlm_val_path=str(val_p),
        vlm_showcase_pool_path=str(show_p),
        vlm_locked_test_path=str(lock_p),
        manifest_sha256=sha256_json({"counts": counts, "invariants": invariants}),
    )
    (m_dir / "biomed_vlm_track_c_v1.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest
