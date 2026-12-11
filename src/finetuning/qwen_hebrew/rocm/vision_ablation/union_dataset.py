"""Deterministic deduplicated multi-domain union dataset across pinned HF training pools.

Combines the ``train.parquet`` splits of ``genizah_v24a_arabic``, ``genizah_v25a_arabic``,
and ``genizah_novel_v1`` into a single-pass, pure-transcription dataset with:

* Deterministic per-image deduplication by ``image_sha1`` (preferring fuller transcription
  tasks and newer cleaned revisions: ``novel_v1 > v25a > v24a``)
* Exclusion of non-transcription ``layout_qa`` rows
* Hard zero-leakage assertion against all three repos' ``val.parquet`` splits
* Lazy per-origin JPEG decoding matching the canonical ``ImagesOnceDataset`` row schema
"""

import json
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import pyarrow.parquet as pq
from datasets import Image as HFImage
from huggingface_hub import snapshot_download
from torch.utils.data import Dataset as TorchDataset

from src.finetuning.qwen_hebrew.rocm.vision_ablation.config import (
    CANONICAL_DATASET_REPO,
    CANONICAL_DATASET_REVISION,
)

META_KEY: bytes = b"images_once"
SHA_COLUMN: str = "image_sha1"

# Priority order when an image_sha1 appears under multiple transcription tasks.
# Non-transcription tasks (e.g. layout_qa) are excluded.
TRANSCRIPTION_TASK_PRIORITY: Dict[str, int] = {
    "fragment_transcribe": 0,
    "section_transcribe": 1,
    "region_transcribe": 2,
    "line_transcribe": 3,
    "page_short": 4,
}


@dataclass(frozen=True)
class DatasetSourceSpec:
    """Immutable pinned Hugging Face dataset source participating in the full union.

    :param tag: Short identifier (e.g. ``v24a``, ``v25a``, ``novel_v1``).
    :type tag: str
    :param repo_id: Private Hugging Face dataset repository ID.
    :type repo_id: str
    :param revision: Pinned 40-character commit SHA.
    :type revision: str
    :param priority: Deduplication rank (lower wins when ``image_sha1`` overlaps).
    :type priority: int
    :param include_in_val: Whether to include this source's ``val.parquet`` in the union eval split.
    :type include_in_val: bool
    """

    tag: str
    repo_id: str
    revision: str
    priority: int
    include_in_val: bool = True


CANONICAL_UNION_SOURCES: Tuple[DatasetSourceSpec, ...] = (
    DatasetSourceSpec(
        tag="novel_v1",
        repo_id=CANONICAL_DATASET_REPO,
        revision=CANONICAL_DATASET_REVISION,
        priority=0,
        include_in_val=True,
    ),
    DatasetSourceSpec(
        tag="v25a",
        repo_id="isaacmg/genizah_v25a_arabic",
        revision="effdda48314fd873fd68e54dd1d845ec0d3b6303",
        priority=1,
        include_in_val=True,
    ),
    DatasetSourceSpec(
        tag="v24a",
        repo_id="isaacmg/genizah_v24a_arabic",
        revision="c1b2dd433f5be06dab96af34a863c5265fc8498f",
        priority=2,
        include_in_val=False,
    ),
)

CANONICAL_UNION_COLUMNS: Tuple[str, ...] = (
    "image",
    "question",
    "answer",
    "task",
    "section",
    "stem",
    "label_source",
    "target_chars",
    "target_tokens",
    "image_width",
    "image_height",
    "source",
)


def deduplicate_union_rows(
    rows_by_origin: Sequence[Tuple[DatasetSourceSpec, Sequence[Mapping[str, Any]]]],
    *,
    forbidden_shas: Optional[Set[str]] = None,
) -> Tuple[List[Tuple[str, Dict[str, Any]]], Dict[str, Any]]:
    """Deterministically deduplicate pure-transcription rows across origins by ``image_sha1``.

    Selection order prefers fuller transcription tasks (``fragment_transcribe`` first) and,
    on ties, the highest-priority (newest) dataset origin (``novel_v1 > v25a > v24a``).
    Non-transcription tasks such as ``layout_qa`` and blank answers are excluded. Output
    order is sorted lexicographically by ``image_sha1`` so the resulting index table is
    100% deterministic across machines before ``materialize_order`` permutes it.

    :param rows_by_origin: Sequence of ``(DatasetSourceSpec, row_dicts)`` pairs.
    :type rows_by_origin: Sequence[Tuple[DatasetSourceSpec, Sequence[Mapping[str, Any]]]]
    :param forbidden_shas: Optional set of validation/holdout ``image_sha1`` values that must
        never appear in the deduplicated output.
    :type forbidden_shas: Optional[Set[str]]
    :return: Tuple ``(records, stats)`` where each record is ``(origin_tag, row_dict)``.
    :rtype: Tuple[List[Tuple[str, Dict[str, Any]]], Dict[str, Any]]
    :raises AssertionError: If any selected ``image_sha1`` intersects ``forbidden_shas``.
    """
    best: Dict[str, Tuple[Tuple[int, int], str, Dict[str, Any]]] = {}
    dropped_non_transcription = 0
    dropped_empty_answer = 0

    for spec, rows in rows_by_origin:
        for raw in rows:
            task = str(raw.get("task", ""))
            if task not in TRANSCRIPTION_TASK_PRIORITY:
                dropped_non_transcription += 1
                continue
            answer = str(raw.get("answer") or "")
            if not answer.strip():
                dropped_empty_answer += 1
                continue
            sha = str(raw[SHA_COLUMN])
            rank_key = (TRANSCRIPTION_TASK_PRIORITY[task], spec.priority)
            if sha not in best or rank_key < best[sha][0]:
                best[sha] = (rank_key, spec.tag, dict(raw))

    if forbidden_shas:
        leaked = sorted(set(best) & forbidden_shas)
        assert not leaked, (
            f"Union train/val leakage detected: {len(leaked)} shared image_sha1s, e.g. {leaked[:3]}"
        )

    ordered: List[Tuple[str, Dict[str, Any]]] = [
        (best[sha][1], best[sha][2]) for sha in sorted(best)
    ]
    stats: Dict[str, Any] = {
        "unique_rows": len(ordered),
        "dropped_non_transcription": dropped_non_transcription,
        "dropped_empty_answer": dropped_empty_answer,
        "by_origin": dict(sorted(Counter(tag for tag, _ in ordered).items())),
        "by_source": dict(sorted(Counter(str(r["source"]) for _, r in ordered).items())),
        "by_task": dict(sorted(Counter(str(r["task"]) for _, r in ordered).items())),
    }
    return ordered, stats


class UnionImagesOnceDataset(TorchDataset):
    """Map-style multi-source dataset decoding JPEGs lazily from each origin's cache directory.

    Matches the exact row schema and helper methods of ``ImagesOnceDataset`` so the canonical
    ``UnslothVisionDataCollator``, hygiene assertions, and dataloader gate work identically.

    :param records: Ordered list of ``(origin_tag, row_dict)`` entries from :func:`deduplicate_union_rows`.
    :type records: Sequence[Tuple[str, Dict[str, Any]]]
    :param images_dirs_by_origin: Mapping from ``origin_tag`` to unpacked ``images/`` directory.
    :type images_dirs_by_origin: Mapping[str, Path]
    :param check_files: When ``True``, assert every referenced JPEG exists on disk at init time.
    :type check_files: bool
    """

    def __init__(
        self,
        records: Sequence[Tuple[str, Dict[str, Any]]],
        images_dirs_by_origin: Mapping[str, Path],
        *,
        check_files: bool = True,
    ) -> None:
        self._records: List[Tuple[str, Dict[str, Any]]] = list(records)
        self._images_dirs: Dict[str, Path] = {k: Path(v) for k, v in images_dirs_by_origin.items()}
        self.columns: List[str] = list(CANONICAL_UNION_COLUMNS)
        self.image_column: str = "image"
        self._decoder = HFImage(mode=None)

        if check_files:
            missing: List[str] = []
            for origin_tag, row in self._records:
                img_path = self.image_path(origin_tag, str(row[SHA_COLUMN]))
                if not img_path.exists():
                    missing.append(str(img_path))
                    if len(missing) >= 5:
                        break
            assert not missing, f"Missing union JPEGs on disk, e.g. {missing[:5]}"

    def __len__(self) -> int:
        """Return total number of deduplicated rows.

        :return: Row count.
        :rtype: int
        """
        return len(self._records)

    def image_path(self, origin_tag: str, sha1: str) -> Path:
        """Resolve the JPEG path for an ``(origin_tag, image_sha1)`` pair.

        :param origin_tag: Source dataset tag (``novel_v1``, ``v25a``, ``v24a``).
        :type origin_tag: str
        :param sha1: Image SHA1 hex string.
        :type sha1: str
        :return: Path to the JPEG file on disk.
        :rtype: Path
        """
        return self._images_dirs[origin_tag] / f"{sha1}.jpg"

    def column(self, name: str) -> List[Any]:
        """Return values of one metadata column across all rows without decoding images.

        :param name: Column name (e.g. ``answer``, ``source``, ``task``, ``image_sha1``).
        :type name: str
        :return: List of values in row order.
        :rtype: List[Any]
        """
        return [row[name] for _, row in self._records]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Fetch one row and lazily decode its JPEG image.

        :param idx: Row index.
        :type idx: int
        :return: Row dictionary matching ``CANONICAL_UNION_COLUMNS``.
        :rtype: Dict[str, Any]
        """
        n = len(self)
        if not -n <= idx < n:
            raise IndexError(f"row {idx} out of range for {n} rows")
        origin_tag, row = self._records[idx % n]
        img_bytes = self.image_path(origin_tag, str(row[SHA_COLUMN])).read_bytes()
        decoded_image = self._decoder.decode_example({"path": None, "bytes": img_bytes})
        return {
            col: (decoded_image if col == self.image_column else row[col])
            for col in self.columns
        }


def _download_and_unpack_source(spec: DatasetSourceSpec, cache_root: Path) -> Path:
    """Download one pinned HF dataset repo and unpack its ``images*.tar`` archives if needed.

    :param spec: Pinned dataset source specification.
    :type spec: DatasetSourceSpec
    :param cache_root: Directory holding per-repo dataset caches.
    :type cache_root: Path
    :return: Local unpacked dataset root directory.
    :rtype: Path
    """
    repo_dirname = spec.repo_id.split("/")[-1]
    local_dir = cache_root / repo_dirname
    data_dir = Path(
        snapshot_download(
            spec.repo_id,
            repo_type="dataset",
            revision=spec.revision,
            local_dir=str(local_dir),
            allow_patterns=["rows/*", "*.json", "README.md"],
        )
    )
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    expected_images = sum(s["unique_images"] for s in manifest["splits"].values())
    images_dir = data_dir / "images"
    have_images = len(list(images_dir.glob("*.jpg"))) if images_dir.is_dir() else 0
    if have_images < expected_images:
        snapshot_download(
            spec.repo_id,
            repo_type="dataset",
            revision=spec.revision,
            local_dir=str(local_dir),
            allow_patterns=["images*.tar"],
        )
        for tar_path in sorted(data_dir.glob("images*.tar")):
            with tarfile.open(tar_path) as tf:
                tf.extractall(data_dir, filter="data")
            tar_path.unlink()
        have_images = len(list(images_dir.glob("*.jpg")))
    assert have_images >= expected_images, (
        f"{spec.tag}: unpacked {have_images} images < expected {expected_images}"
    )
    return data_dir


def prepare_full_union_dataset(
    work_root: Path,
    *,
    sources: Sequence[DatasetSourceSpec] = CANONICAL_UNION_SOURCES,
) -> Tuple[Path, UnionImagesOnceDataset, UnionImagesOnceDataset, Dict[str, Any]]:
    """Download, unpack, deduplicate, and verify the full multi-domain transcription union.

    :param work_root: Local working root directory (reuses unpacked repos under ``work_root``).
    :type work_root: Path
    :param sources: Pinned dataset sources to combine (defaults to ``CANONICAL_UNION_SOURCES``).
    :type sources: Sequence[DatasetSourceSpec]
    :return: Tuple ``(work_root, train_ds, val_ds, union_summary_dict)``.
    :rtype: Tuple[Path, UnionImagesOnceDataset, UnionImagesOnceDataset, Dict[str, Any]]
    """
    images_dirs: Dict[str, Path] = {}
    train_inputs: List[Tuple[DatasetSourceSpec, List[Dict[str, Any]]]] = []
    val_inputs: List[Tuple[DatasetSourceSpec, List[Dict[str, Any]]]] = []
    all_val_shas: Set[str] = set()

    for spec in sources:
        data_dir = _download_and_unpack_source(spec, work_root)
        images_dirs[spec.tag] = data_dir / "images"

        val_rows = pq.read_table(data_dir / "rows" / "val.parquet").to_pylist()
        all_val_shas.update(str(r[SHA_COLUMN]) for r in val_rows)
        if spec.include_in_val:
            val_inputs.append((spec, val_rows))

        train_rows = pq.read_table(data_dir / "rows" / "train.parquet").to_pylist()
        train_inputs.append((spec, train_rows))

    train_records, train_stats = deduplicate_union_rows(
        train_inputs, forbidden_shas=all_val_shas
    )
    val_records, val_stats = deduplicate_union_rows(val_inputs, forbidden_shas=None)

    train_ds = UnionImagesOnceDataset(train_records, images_dirs, check_files=True)
    val_ds = UnionImagesOnceDataset(val_records, images_dirs, check_files=True)

    summary: Dict[str, Any] = {
        "name": "genizah_full_union_transcription_v1",
        "sources": [
            {"tag": s.tag, "repo_id": s.repo_id, "revision": s.revision, "priority": s.priority}
            for s in sources
        ],
        "train": train_stats,
        "val": val_stats,
        "all_val_shas_excluded": len(all_val_shas),
    }
    print(
        f"full union OK: train={len(train_ds)} val={len(val_ds)} "
        f"origins={train_stats['by_origin']} tasks={train_stats['by_task']}",
        flush=True,
    )
    return work_root, train_ds, val_ds, summary
