"""Run the recovery over many files and write images, gallery and report."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from . import FAILED, INTACT, Result, looks_like_image, salvage_file, upright
from .bitstream import warm_up
from .gallery import write_gallery
from .jpeg import collect_donors

THUMB = 420
MAX_EXTRA = 4  # further pictures saved per file, such as previews


@dataclass
class Job:
    source: Path
    relative: Path  # path below the output folder
    out_dir: Path
    donors: list
    width: "int | None"
    image_format: str


def find_files(paths, out_dir: Path, everything: bool = False) -> "list[tuple[Path, Path]]":
    """List (file, relative output path) for all inputs, without the output folder."""
    out_dir = out_dir.resolve()
    found, taken = {}, set()
    for root in paths:
        if root.is_file():
            candidates = [(root, Path(root.name))]
        else:
            candidates = [
                (p, p.relative_to(root))
                for p in sorted(root.rglob("*"))
                if p.is_file()
                and out_dir not in p.resolve().parents
                and (everything or looks_like_image(p))
            ]
        for path, relative in candidates:
            real = path.resolve()
            if real in found:
                continue
            number, unique = 1, relative
            while str(unique).lower() in taken:  # same name in two input folders
                number += 1
                unique = relative.with_name(f"{relative.stem}_{number}{relative.suffix}")
            taken.add(str(unique).lower())
            found[real] = (path, unique)
    return list(found.values())


def _save(picture, target: Path) -> "tuple[int, int]":
    image, exif = upright(picture)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".png":
        image.save(target)
        return image.size
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    try:
        image.save(target, quality=95, exif=exif or b"")
    except (ValueError, OSError):  # EXIF block too large or not writable
        image.save(target, quality=95)
    return image.size


def _save_thumb(picture, target: Path) -> None:
    image, _ = upright(picture)
    small = image.convert("RGB")
    small.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    small.save(target, quality=85)


def run_job(job: Job) -> dict:
    """Process one file. Returns one row for the report, never raises."""
    row = {
        "source": str(job.source), "name": str(job.relative), "status": FAILED, "recovered": 0.0,
        "width": 0, "height": 0, "bytes": 0, "sha256": "", "notes": [], "images": [], "thumb": "",
    }
    try:
        result: Result = salvage_file(job.source, job.donors, job.width)
        row.update(
            status=result.status, bytes=result.size, sha256=result.sha256, notes=list(result.notes)
        )
        for i, picture in enumerate(result.pictures[: 1 + MAX_EXTRA]):
            name = job.relative.name
            stem = Path(name).stem if Path(name).suffix.lower() == ".jpg" else name
            label = f"{stem}.{job.image_format}" if i == 0 else f"{stem}.extra{i}.{job.image_format}"
            if i == 0 and result.status == INTACT:
                # No copy of files that are fine, the gallery links to the original.
                size = upright(picture)[0].size
                row["images"].append(str(job.source.resolve()))
            else:
                target = job.out_dir / "images" / job.relative.parent / label
                size = _save(picture, target)
                row["images"].append(str(target))
            if i == 0:
                row.update(width=size[0], height=size[1], recovered=round(picture.fraction, 4))
                thumb = job.out_dir / "thumbs" / job.relative.parent / f"{name}.jpg"
                _save_thumb(picture, thumb)
                row["thumb"] = str(thumb)
    except Exception as exc:
        row["status"] = FAILED
        row["notes"].append(f"{type(exc).__name__}: {exc}")
    return row


def _run_all(jobs, workers: int):
    if workers <= 1 or len(jobs) == 1:
        for job in jobs:
            yield run_job(job)
        return
    waiting = dict(enumerate(jobs))
    try:
        with ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(run_job, job): i for i, job in waiting.items()}
            for future in as_completed(futures):
                row = future.result()
                del waiting[futures[future]]
                yield row
    except BrokenProcessPool:
        # Usually out of memory. One at a time needs the least.
        for job in list(waiting.values()):
            yield run_job(job)


def write_report(rows, target: Path) -> None:
    fields = ["source", "status", "recovered", "width", "height", "bytes", "sha256", "images", "notes"]
    with open(target, "w", newline="", encoding="utf-8", errors="backslashreplace") as fh:
        writer = csv.DictWriter(fh, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "images": " | ".join(row["images"]), "notes": " | ".join(row["notes"])})


def recover(
    files, out_dir: Path, references=(), width: "int | None" = None, image_format: str = "jpg",
    workers: "int | None" = None, on_row=None,
) -> "tuple[list[dict], Path]":
    """Recover *files*, as returned by find_files. Returns (rows, gallery path)."""
    donors = collect_donors(references, [path for path, _ in files])
    warm_up()
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [Job(path, relative, out_dir, donors, width, image_format) for path, relative in files]
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    rows = []
    for row in _run_all(jobs, workers):
        rows.append(row)
        if on_row:
            on_row(row)
    rows.sort(key=lambda r: r["name"].lower())
    write_report(rows, out_dir / "report.csv")
    return rows, write_gallery(rows, out_dir)
