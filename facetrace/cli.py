"""Facetrace CLI — entry point for all commands."""

import hashlib
import threading
from pathlib import Path

import click
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from . import __version__

console = Console()

_TOLERANCE_OPTION = dict(
    default=0.55,
    show_default=True,
    type=click.FloatRange(0.0, 1.0),  # fix #10 — validate range on all tolerance options
    help="Match threshold (0.0–1.0). Lower = stricter.",
)


# ---------------------------------------------------------------------------
# Group
# ---------------------------------------------------------------------------


@click.group()
@click.version_option(__version__)
def cli():
    """Facetrace — detect and track faces across image collections."""


# ---------------------------------------------------------------------------
# scan
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--model",
    default="hog",
    show_default=True,
    type=click.Choice(["hog", "cnn"]),
    help="Detection model. hog=fast (CPU), cnn=accurate (GPU recommended).",
)
@click.option("--force", is_flag=True, help="Re-scan images that are already indexed.")
def scan(directory: Path, model: str, force: bool):
    """Scan DIRECTORY and build a face index for all images found.

    Incremental by default: only new or modified images are processed.
    Use [bold]--force[/bold] to re-scan everything.
    """
    from .detector import detect_faces, find_images, get_exif_date
    from .storage import load_index, needs_rescan, save_index, upsert_image

    images = find_images(directory)
    if not images:
        console.print("[yellow]No supported images found in directory.[/yellow]")
        return

    index = load_index(directory)

    # fix #6 — check mtime so edited files are re-scanned without --force
    to_scan = images if force else [p for p in images if needs_rescan(index, p)]
    skipped = len(images) - len(to_scan)

    if not to_scan:
        console.print(
            f"[green]All {len(images)} image(s) already up to date.[/green]  "
            "Use [bold]--force[/bold] to re-scan."
        )
        return

    total_faces = 0
    errors: list[str] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("{task.fields[faces]} face(s)"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Scanning…", total=len(to_scan), faces=0)

        for path in to_scan:
            try:
                faces = detect_faces(path, model=model)
                upsert_image(
                    index,
                    str(path),
                    faces,
                    date=get_exif_date(path),
                    mtime=path.stat().st_mtime,
                )
                total_faces += len(faces)
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
            finally:
                progress.update(task, advance=1, description=f"[cyan]{path.name}[/cyan]", faces=total_faces)

    save_index(directory, index)

    lines = [
        f"[bold]Scanned[/bold]:     {len(to_scan)} image(s)",
        f"[bold]Faces found[/bold]: {total_faces}",
    ]
    if skipped:
        lines.append(f"[dim]Skipped (up to date): {skipped}[/dim]")
    if errors:
        lines.append(f"[red]Errors: {len(errors)}[/red]")
        for e in errors:
            lines.append(f"  [red]• {e}[/red]")

    console.print(Panel("\n".join(lines), title="[green]Scan complete[/green]", border_style="green"))


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
def info(directory: Path):
    """Show a summary of the face index for DIRECTORY."""
    from .storage import image_faces, index_path, load_index

    p = index_path(directory)
    if not p.exists():
        console.print(
            "[yellow]No index found.[/yellow]  "
            "Run [bold]facetrace scan <directory>[/bold] first."
        )
        return

    index = load_index(directory)
    images = index["images"]
    total_images = len(images)
    total_faces = sum(len(image_faces(v)) for v in images.values())
    with_faces = sum(1 for v in images.values() if image_faces(v))
    named = {k: v for k, v in index.get("labels", {}).items() if v}

    dates = sorted(
        v["date"]
        for v in images.values()
        if isinstance(v, dict) and v.get("date")
    )

    table = Table(title="Face Index Summary", box=box.ROUNDED, show_header=False)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="cyan")
    table.add_row("Indexed images", str(total_images))
    table.add_row("Images with faces", str(with_faces))
    table.add_row("Images without faces", str(total_images - with_faces))
    table.add_row("Total faces", str(total_faces))
    if named:
        table.add_row("Named identities", str(len(named)))
    if dates:
        table.add_row("Earliest photo", dates[0][:10])
        table.add_row("Latest photo", dates[-1][:10])
    table.add_row("Index file", str(p))
    console.print(table)


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--model", default="hog", show_default=True, type=click.Choice(["hog", "cnn"]))
def show(image: Path, model: str):
    """Detect and display faces found in a single IMAGE."""
    from .detector import detect_faces, get_exif_date

    date = get_exif_date(image)
    if date:
        console.print(f"[dim]Photo date: {date[:10]}[/dim]")

    console.print(f"Detecting faces in [cyan]{image}[/cyan]…")
    faces = detect_faces(image, model=model)

    if not faces:
        console.print("[yellow]No faces detected.[/yellow]")
        return

    table = Table(title=f"{len(faces)} face(s) in {image.name}", box=box.ROUNDED)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Top", justify="right")
    table.add_column("Left", justify="right")
    table.add_column("Bottom", justify="right")
    table.add_column("Right", justify="right")
    table.add_column("W", justify="right")
    table.add_column("H", justify="right")

    for i, face in enumerate(faces, 1):
        b = face["box"]
        w = b["right"] - b["left"]
        h = b["bottom"] - b["top"]
        table.add_row(str(i), str(b["top"]), str(b["left"]), str(b["bottom"]), str(b["right"]), str(w), str(h))

    console.print(table)


# ---------------------------------------------------------------------------
# match
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--tolerance", **_TOLERANCE_OPTION)
@click.option("--model", default="hog", show_default=True, type=click.Choice(["hog", "cnn"]))
def match(image: Path, directory: Path, tolerance: float, model: str):
    """Find images in DIRECTORY whose faces match those in IMAGE.

    The directory must have been indexed first with [bold]facetrace scan[/bold].
    """
    from .detector import detect_faces
    from .recognizer import find_matches
    from .storage import index_path, load_index, person_name

    if not index_path(directory).exists():
        console.print("[yellow]No index found.[/yellow]  Run [bold]facetrace scan <directory>[/bold] first.")
        return

    console.print(f"Detecting faces in query image [cyan]{image}[/cyan]…")
    query_faces = detect_faces(image, model=model)

    if not query_faces:
        console.print("[yellow]No faces detected in the query image.[/yellow]")
        return

    console.print(
        f"Found [green]{len(query_faces)}[/green] face(s).  "
        f"Searching index with tolerance [bold]{tolerance}[/bold]…"
    )

    index = load_index(directory)
    results = find_matches([f["encoding"] for f in query_faces], index, tolerance=tolerance, exclude_path=image)

    if not results:
        console.print("[yellow]No matching faces found.[/yellow]")
        return

    table = Table(title=f"{len(results)} match(es) found", box=box.ROUNDED)
    table.add_column("Image", style="cyan")
    table.add_column("Identity", style="green")
    table.add_column("Date", style="dim")
    table.add_column("Distance", justify="right")
    table.add_column("Confidence", justify="right")

    for r in results:
        dist = r["distance"]
        pct = max(0.0, (1.0 - dist / tolerance) * 100)
        identity = person_name(index, r.get("cluster_id"))
        date_str = r["date"][:10] if r.get("date") else "—"
        table.add_row(r["image"], identity, date_str, f"{dist:.4f}", f"[green]{pct:.1f}%[/green]")

    console.print(table)


# ---------------------------------------------------------------------------
# cluster
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--eps", default=0.5, show_default=True, help="Max distance between encodings to group together.")
@click.option("--min-samples", default=1, show_default=True, help="Minimum faces to form a cluster.")
@click.option("--no-save", is_flag=True, help="Display only — do not write cluster assignments to the index.")
def cluster(directory: Path, eps: float, min_samples: int, no_save: bool):
    """Group every indexed face by identity using DBSCAN clustering.

    Cluster assignments are saved to the index automatically so that
    [bold]label[/bold] and [bold]export-crops[/bold] can use them.
    Named clusters keep their Person number across re-runs.
    """
    from .recognizer import cluster_faces, remap_to_stable_ids, update_centroids
    from .storage import index_path, load_index, person_name, save_cluster_assignments, save_index

    if not index_path(directory).exists():
        console.print("[yellow]No index found.[/yellow]  Run [bold]facetrace scan <directory>[/bold] first.")
        return

    index = load_index(directory)

    # fix #8 — remap DBSCAN's arbitrary IDs to stable ones
    raw = cluster_faces(index, eps=eps, min_samples=min_samples)
    clusters = remap_to_stable_ids(raw, index)

    if not clusters:
        console.print("[yellow]No faces in the index.[/yellow]")
        return

    noise = clusters.pop(-1, [])
    named = dict(sorted(clusters.items()))

    summary = f"[green]{len(named)}[/green] identit{'ies' if len(named) != 1 else 'y'} detected"
    if noise:
        summary += f"  +  [yellow]{len(noise)} unmatched face(s)[/yellow]"
    console.print(f"\n{summary}\n")

    for cluster_id, faces in named.items():
        img_counts: dict[str, int] = {}
        for f in faces:
            img_counts[f["image"]] = img_counts.get(f["image"], 0) + 1

        dates = sorted(f["date"] for f in faces if f.get("date"))
        date_range = ""
        if dates:
            date_range = f"  [{dates[0][:10]}]" if dates[0] == dates[-1] else f"  [{dates[0][:10]} – {dates[-1][:10]}]"

        title = (
            f"{person_name(index, cluster_id)}"
            f"  —  {len(faces)} appearance(s) in {len(img_counts)} image(s)"
            f"{date_range}"
        )

        table = Table(title=title, box=box.SIMPLE_HEAVY)
        table.add_column("Image", style="cyan")
        table.add_column("Appearances", justify="right", style="magenta")
        table.add_column("Date", style="dim")

        for img_path, count in sorted(img_counts.items()):
            img_date = next((f["date"][:10] for f in faces if f["image"] == img_path and f.get("date")), "—")
            table.add_row(img_path, str(count), img_date)

        console.print(table)

    if noise:
        console.print(
            f"[dim]{len(noise)} face(s) not grouped (noise).  "
            "Lower [bold]--eps[/bold] or set [bold]--min-samples 1[/bold] to include them.[/dim]\n"
        )

    if not no_save:
        all_clusters = {**named, **({-1: noise} if noise else {})}
        save_cluster_assignments(index, all_clusters)
        update_centroids(index, named)  # persist centroids for stable remapping
        save_index(directory, index)
        console.print("[dim]Cluster assignments saved. Use [bold]facetrace label[/bold] to name identities.[/dim]")


# ---------------------------------------------------------------------------
# label
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--person", "person_num", type=int, metavar="N",
    help="Person number to label (shown by 'facetrace label <dir>').",
)
@click.option(
    "--name", "new_name", default=None, type=str, metavar="NAME",
    # fix #9 — separate options so names with spaces work: --name "Alice Smith"
    help="Name to assign to the person.",
)
@click.option("--clear", "clear_num", type=int, metavar="N", help="Remove the label for person N.")
def label(directory: Path, person_num: "int | None", new_name: "str | None", clear_num: "int | None"):
    """View or edit identity labels for clustered faces.

    Run [bold]facetrace cluster[/bold] first to create person numbers.

    \b
    Examples:
      facetrace label ./photos                           # list all identities
      facetrace label ./photos --person 1 --name Alice  # name Person 1
      facetrace label ./photos --person 1 --name "Alice Smith"
      facetrace label ./photos --clear 1                # remove the label
    """
    from .storage import image_faces, index_path, load_index, save_index, set_label, person_name

    if not index_path(directory).exists():
        console.print("[yellow]No index found.[/yellow]  Run [bold]facetrace scan <directory>[/bold] first.")
        return

    index = load_index(directory)

    if person_num is not None:
        if new_name is None:
            console.print("[red]--name is required when using --person.[/red]  "
                          "Example: --person 1 --name Alice")
            return
        set_label(index, person_num - 1, new_name)
        save_index(directory, index)
        console.print(f"[green]Person {person_num} labelled as '{new_name}'.[/green]")
        return

    if clear_num is not None:
        set_label(index, clear_num - 1, "")
        save_index(directory, index)
        console.print(f"[green]Label cleared for Person {clear_num}.[/green]")
        return

    # --- list mode ---
    face_counts: dict["int | None", int] = {}
    for img_data in index["images"].values():
        for face in image_faces(img_data):
            cid = face.get("cluster_id")
            face_counts[cid] = face_counts.get(cid, 0) + 1

    assigned_ids = sorted(cid for cid in face_counts if cid is not None and cid != -1)
    unclustered = face_counts.get(None, 0) + face_counts.get(-1, 0)

    if not assigned_ids and not unclustered:
        console.print("[yellow]No faces in the index. Run [bold]facetrace scan[/bold] first.[/yellow]")
        return

    if not assigned_ids:
        console.print(
            "[yellow]No cluster assignments found.[/yellow]  "
            "Run [bold]facetrace cluster <directory>[/bold] first."
        )
        return

    table = Table(title="Identity Labels", box=box.ROUNDED)
    table.add_column("Person #", justify="right", style="bold")
    table.add_column("Label", style="green")
    table.add_column("Faces", justify="right")

    for cid in assigned_ids:
        label_name = index.get("labels", {}).get(str(cid), "")
        table.add_row(str(cid + 1), label_name or "[dim]—[/dim]", str(face_counts.get(cid, 0)))

    if unclustered:
        table.add_row("—", "[dim]Unclustered[/dim]", str(unclustered))

    console.print(table)
    console.print("\n[dim]Set a name:  [bold]facetrace label <dir> --person <N> --name <name>[/bold][/dim]")


# ---------------------------------------------------------------------------
# export-crops
# ---------------------------------------------------------------------------


@cli.command("export-crops")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output", type=click.Path(file_okay=False, path_type=Path), default=None, required=False)
@click.option("--padding", default=30, show_default=True,
              type=click.IntRange(0), help="Pixels to pad around each face crop.")
@click.option("--eps", default=0.5, show_default=True, help="Clustering eps if no assignments exist yet.")
@click.option(
    "--format", "img_format",
    default="JPEG", show_default=True,
    type=click.Choice(["JPEG", "PNG"]),
    help="Output image format.",
)
def export_crops(directory: Path, output: "Path | None", padding: int, eps: float, img_format: str):
    """Crop and save every indexed face, organised into folders by identity.

    OUTPUT defaults to <DIRECTORY>/face-crops/.
    Runs clustering automatically if the index has no cluster assignments yet.
    """
    from PIL import Image as PilImage

    from .recognizer import cluster_faces as run_cluster
    from .storage import image_faces, index_path, load_index, person_name, save_cluster_assignments, save_index

    if not index_path(directory).exists():
        console.print("[yellow]No index found.[/yellow]  Run [bold]facetrace scan <directory>[/bold] first.")
        return

    index = load_index(directory)

    needs_cluster = all(
        face.get("cluster_id") is None
        for img_data in index["images"].values()
        for face in image_faces(img_data)
    )
    if needs_cluster:
        total_faces = sum(len(image_faces(v)) for v in index["images"].values())
        if total_faces == 0:
            console.print("[yellow]No faces in the index.[/yellow]")
            return
        console.print("[dim]No cluster assignments — running clustering first…[/dim]")
        clusters = run_cluster(index, eps=eps)
        save_cluster_assignments(index, clusters)
        save_index(directory, index)

    out_dir = output or (directory / "face-crops")
    ext = ".jpg" if img_format == "JPEG" else ".png"
    saved = errors = 0
    seen_dirs: set[Path] = set()  # avoid repeated mkdir syscalls

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=True,
    ) as progress:
        items = list(index["images"].items())
        task = progress.add_task("Exporting crops…", total=len(items))

        for img_path_str, img_data in items:
            progress.update(task, advance=1, description=f"[cyan]{Path(img_path_str).name}[/cyan]")
            faces = image_faces(img_data)
            if not faces:
                continue

            try:
                pil_img = PilImage.open(img_path_str).convert("RGB")
                w, h = pil_img.size
            except Exception as exc:
                console.print(f"[red]Cannot open {Path(img_path_str).name}: {exc}[/red]")
                errors += 1
                continue

            # fix #7 — include a short path hash so same-named files in different dirs
            # don't overwrite each other in the output folder
            path_hash = hashlib.md5(img_path_str.encode()).hexdigest()[:6]

            for i, face in enumerate(faces):
                b = face["box"]
                folder = person_name(index, face.get("cluster_id")).replace(" ", "_")
                crop_dir = out_dir / folder

                # fix — create directory once per unique path, not once per face
                if crop_dir not in seen_dirs:
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    seen_dirs.add(crop_dir)

                crop = pil_img.crop((
                    max(0, b["left"] - padding),
                    max(0, b["top"] - padding),
                    min(w, b["right"] + padding),
                    min(h, b["bottom"] + padding),
                ))
                filename = f"{Path(img_path_str).stem}_{path_hash}_face{i}{ext}"
                crop.save(crop_dir / filename, img_format)
                saved += 1

    lines = [f"[green]Saved[/green]:  {saved} crop(s)", f"[green]Output[/green]: {out_dir}"]
    if errors:
        lines.append(f"[red]Errors[/red]: {errors}")
    console.print(Panel("\n".join(lines), title="[green]Export complete[/green]", border_style="green"))


# ---------------------------------------------------------------------------
# watch
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--model", default="hog", show_default=True, type=click.Choice(["hog", "cnn"]))
@click.option("--tolerance", **_TOLERANCE_OPTION)
def watch(directory: Path, model: str, tolerance: float):
    """Watch DIRECTORY and auto-index and classify new or modified images.

    Each detected face is immediately compared against existing named clusters
    and assigned an identity if a match is found within --tolerance.

    Press Ctrl+C to stop.
    """
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError:
        raise SystemExit("watchdog is required:  pip install watchdog")

    import time

    from .detector import SUPPORTED_EXT, detect_faces, get_exif_date
    from .recognizer import build_anchor_matrix, classify_face
    from .storage import image_faces, load_index, person_name, save_index, upsert_image

    index = load_index(directory)

    # fix #2 — shared mutable state protected by a lock; watchdog dispatches on its own thread
    # fix #5 — pre-build anchor matrix so classify_face is O(M) not O(M) pure-Python per face
    lock = threading.Lock()
    state = {
        "anchors": None,
        "anchor_ids": None,
    }
    state["anchors"], state["anchor_ids"] = build_anchor_matrix(index)

    class _Handler(FileSystemEventHandler):
        def on_created(self, event):
            if not event.is_directory:
                self._process(Path(event.src_path))

        def on_modified(self, event):
            if not event.is_directory:
                self._process(Path(event.src_path))

        def _process(self, path: Path):
            if path.suffix.lower() not in SUPPORTED_EXT:
                return

            # Face detection is slow and reads no shared state — run outside lock.
            try:
                faces = detect_faces(path, model=model)
                date = get_exif_date(path)
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    mtime = None
            except Exception as exc:
                console.print(f"[red]Detection error[/red] {path.name}: {exc}")
                return

            # Classify + write under the lock to avoid lost updates.
            with lock:
                for face in faces:
                    face["cluster_id"] = classify_face(
                        face["encoding"], index, tolerance=tolerance,
                        anchors=state["anchors"], anchor_ids=state["anchor_ids"],
                    )
                upsert_image(index, str(path), faces, date=date, mtime=mtime)
                try:
                    save_index(directory, index)
                except Exception as exc:
                    console.print(f"[red]Save error[/red] {path.name}: {exc}")
                # Rebuild anchor matrix so the next event sees the new face.
                state["anchors"], state["anchor_ids"] = build_anchor_matrix(index)

            if not faces:
                console.print(f"[cyan]{path.name}[/cyan]  →  [dim]no faces[/dim]")
            else:
                names = ", ".join(
                    f"[green]{person_name(index, f['cluster_id'])}[/green]"
                    if f["cluster_id"] is not None
                    else "[yellow]Unclustered[/yellow]"
                    for f in faces
                )
                console.print(f"[cyan]{path.name}[/cyan]  →  {len(faces)} face(s): {names}")

    observer = Observer()
    observer.schedule(_Handler(), str(directory), recursive=True)
    observer.start()

    has_clusters = any(
        face.get("cluster_id") is not None
        for img_data in index["images"].values()
        for face in image_faces(img_data)
    )
    hint = (
        "" if has_clusters
        else "\n[yellow]No clusters yet — run [bold]facetrace cluster[/bold] first for live classification.[/yellow]"
    )

    console.print(
        Panel(
            f"Watching [cyan]{directory}[/cyan]\n"
            f"Model: [bold]{model}[/bold]   Tolerance: [bold]{tolerance}[/bold]   "
            f"Press [bold]Ctrl+C[/bold] to stop.{hint}",
            title="[green]Facetrace Watch[/green]",
            border_style="green",
        )
    )

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        observer.stop()
        observer.join()
        console.print("\n[yellow]Watch stopped.[/yellow]")


# ---------------------------------------------------------------------------
# classify
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--tolerance", **_TOLERANCE_OPTION)
@click.option("--all", "reclassify_all", is_flag=True, help="Re-classify every face, not just unassigned ones.")
def classify(directory: Path, tolerance: float, reclassify_all: bool):
    """Assign identities to unclassified faces using existing cluster anchors.

    Compares each unassigned face against every already-clustered face in the
    index and assigns the nearest cluster if it is within --tolerance.
    Run [bold]facetrace cluster[/bold] at least once first to create the anchors.
    """
    from .recognizer import build_anchor_matrix, classify_face
    from .storage import image_faces, index_path, load_index, save_index

    if not index_path(directory).exists():
        console.print("[yellow]No index found.[/yellow]  Run [bold]facetrace scan <directory>[/bold] first.")
        return

    index = load_index(directory)

    targets = []
    for img_path, img_data in index["images"].items():
        for i, face in enumerate(image_faces(img_data)):
            if reclassify_all or face.get("cluster_id") is None:
                targets.append((img_path, i, face))

    if not targets:
        console.print("[green]All faces already classified.[/green]  Use [bold]--all[/bold] to reclassify.")
        return

    # fix #5 — build anchor matrix once; each classify_face call is then O(M) numpy
    anchors, anchor_ids = build_anchor_matrix(index)
    if anchors.shape[0] == 0:
        console.print(
            "[yellow]No cluster anchors found.[/yellow]  "
            "Run [bold]facetrace cluster <directory>[/bold] first."
        )
        return

    matched = unmatched = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Classifying…", total=len(targets))

        for img_path, face_idx, face in targets:
            cid = classify_face(
                face["encoding"], index, tolerance=tolerance,
                anchors=anchors, anchor_ids=anchor_ids,
            )
            image_faces(index["images"][img_path])[face_idx]["cluster_id"] = cid
            matched += cid is not None
            unmatched += cid is None
            progress.update(task, advance=1, description=f"[cyan]{Path(img_path).name}[/cyan]")

    save_index(directory, index)

    lines = [
        f"[bold]Faces processed[/bold]: {len(targets)}",
        f"[green]Classified[/green]:       {matched}",
    ]
    if unmatched:
        lines.append(f"[yellow]Unclustered[/yellow]:      {unmatched}  (no match within tolerance {tolerance})")
    console.print(Panel("\n".join(lines), title="[green]Classification complete[/green]", border_style="green"))


# ---------------------------------------------------------------------------
# prune  (fix #11 — remove stale index entries for deleted files)
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--dry-run", is_flag=True, help="Preview what would be removed without modifying the index.")
def prune(directory: Path, dry_run: bool):
    """Remove index entries for image files that no longer exist on disk."""
    from .storage import index_path, load_index, save_index

    if not index_path(directory).exists():
        console.print("[yellow]No index found.[/yellow]")
        return

    index = load_index(directory)
    stale = [p for p in index["images"] if not Path(p).exists()]

    if not stale:
        console.print("[green]No stale entries — index is clean.[/green]")
        return

    noun = "entry" if len(stale) == 1 else "entries"
    for p in stale:
        console.print(f"  [dim]• {p}[/dim]")

    if dry_run:
        console.print(
            f"\n[yellow]{len(stale)} stale {noun} would be removed.[/yellow]  "
            "Run without [bold]--dry-run[/bold] to apply."
        )
        return

    for p in stale:
        del index["images"][p]
    save_index(directory, index)
    console.print(f"\n[green]Removed {len(stale)} stale {noun}.[/green]")


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.confirmation_option(prompt="Delete the face index for this directory?")
def clear(directory: Path):
    """Delete the face index for DIRECTORY."""
    from .storage import index_path

    p = index_path(directory)
    if p.exists():
        p.unlink()
        console.print(f"[green]Index deleted:[/green] {p}")
    else:
        console.print("[yellow]No index found — nothing to delete.[/yellow]")


# ---------------------------------------------------------------------------
# recover
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--output", "-o",
    default="recovered",
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder for the recovered images and the gallery.",
)
@click.option(
    "--reference", "-r",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Undamaged photo from the same camera. Helps when headers are lost. Repeatable.",
)
@click.option(
    "--width",
    type=click.IntRange(min=16),
    help="Image width in pixels for files without a header, if the measured width is wrong.",
)
@click.option(
    "--format", "image_format",
    default="jpg",
    show_default=True,
    type=click.Choice(["jpg", "png"]),
    help="Format of the recovered images. png is lossless but large.",
)
@click.option("--workers", type=click.IntRange(min=1), help="Parallel processes. Default: up to 4.")
@click.option("--all", "everything", is_flag=True, help="Try every file, not only likely images.")
@click.option("--open/--no-open", "show", default=True, help="Open the gallery in the browser.")
def recover(paths, output, reference, width, image_format, workers, everything, show):
    """Repair broken image files in PATHS and show them in a gallery.

    Made for files carved by Autopsy or PhotoRec: missing headers or ends,
    foreign data in the middle, lost tables. Input files are never changed.
    """
    from .salvage.batch import find_files
    from .salvage.batch import recover as run
    from .salvage.bitstream import HAVE_NUMBA

    target = output.resolve()
    for path in paths:
        if path.resolve() == target or target in path.resolve().parents:
            raise click.UsageError(f"{path} is inside the output folder. Choose another --output.")

    files = find_files(paths, output, everything)
    if not files:
        console.print("[yellow]No image files found.[/yellow]  Use [bold]--all[/bold] to try every file.")
        return
    if not HAVE_NUMBA:
        console.print("[yellow]numba is not installed, so this will be very slow.[/yellow]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Recovering", total=len(files))
        rows, gallery = run(
            files, output, reference, width, image_format, workers,
            on_row=lambda _row: progress.advance(task),
        )

    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    labels = [
        ("repaired", "Repaired", "green"),
        ("partial", "Partly recovered", "yellow"),
        ("preview", "Only a preview left", "cyan"),
        ("failed", "Nothing recoverable", "red"),
        ("intact", "Already fine", "dim"),
    ]
    lines = [f"[{color}]{label}[/{color}]: {counts[key]}" for key, label, color in labels if key in counts]
    console.print(Panel("\n".join(lines), title="Recovery complete", border_style="green"))
    console.print("Gallery:", str(gallery.resolve()), markup=False, highlight=False, soft_wrap=True)
    if show:
        click.launch(gallery.resolve().as_uri())
