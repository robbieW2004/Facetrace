"""Facetrace CLI — entry point for all commands."""

from pathlib import Path

import click
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from . import __version__

console = Console()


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
    """Scan DIRECTORY and build a face index for all images found."""
    from .detector import detect_faces, find_images
    from .storage import load_index, save_index, upsert_image

    images = find_images(directory)
    if not images:
        console.print("[yellow]No supported images found in directory.[/yellow]")
        return

    index = load_index(directory)
    already_indexed = set(index["images"].keys())

    to_scan = images if force else [p for p in images if str(p) not in already_indexed]
    skipped = len(images) - len(to_scan)

    if not to_scan:
        console.print(
            f"[green]All {len(images)} image(s) already indexed.[/green]  "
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
                upsert_image(index, str(path), faces)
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
        lines.append(f"[dim]Skipped (cached): {skipped}[/dim]")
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
    from .storage import index_path, load_index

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
    total_faces = sum(len(f) for f in images.values())
    with_faces = sum(1 for f in images.values() if f)

    table = Table(title="Face Index Summary", box=box.ROUNDED, show_header=False)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="cyan")
    table.add_row("Indexed images", str(total_images))
    table.add_row("Images with faces", str(with_faces))
    table.add_row("Images without faces", str(total_images - with_faces))
    table.add_row("Total faces", str(total_faces))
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
    from .detector import detect_faces

    console.print(f"Detecting faces in [cyan]{image}[/cyan]…")
    faces = detect_faces(image, model=model)

    if not faces:
        console.print("[yellow]No faces detected.[/yellow]")
        return

    table = Table(
        title=f"{len(faces)} face(s) in {image.name}",
        box=box.ROUNDED,
    )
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
        table.add_row(
            str(i),
            str(b["top"]),
            str(b["left"]),
            str(b["bottom"]),
            str(b["right"]),
            str(w),
            str(h),
        )

    console.print(table)


# ---------------------------------------------------------------------------
# match
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--tolerance",
    default=0.55,
    show_default=True,
    help="Match threshold (0.0–1.0). Lower = stricter.",
)
@click.option("--model", default="hog", show_default=True, type=click.Choice(["hog", "cnn"]))
def match(image: Path, directory: Path, tolerance: float, model: str):
    """Find images in DIRECTORY whose faces match those in IMAGE.

    The directory must have been indexed first with [bold]facetrace scan[/bold].
    """
    from .detector import detect_faces
    from .recognizer import find_matches
    from .storage import index_path, load_index

    if not index_path(directory).exists():
        console.print(
            "[yellow]No index found.[/yellow]  "
            "Run [bold]facetrace scan <directory>[/bold] first."
        )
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
    query_encodings = [f["encoding"] for f in query_faces]
    results = find_matches(query_encodings, index, tolerance=tolerance, exclude_path=image)

    if not results:
        console.print("[yellow]No matching faces found.[/yellow]")
        return

    table = Table(title=f"{len(results)} match(es) found", box=box.ROUNDED)
    table.add_column("Image", style="cyan")
    table.add_column("Distance", justify="right")
    table.add_column("Confidence", justify="right", style="green")

    for r in results:
        dist = r["distance"]
        pct = max(0.0, (1.0 - dist / tolerance) * 100)
        table.add_row(r["image"], f"{dist:.4f}", f"{pct:.1f}%")

    console.print(table)


# ---------------------------------------------------------------------------
# cluster
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--eps",
    default=0.5,
    show_default=True,
    help="Max Euclidean distance between encodings to be grouped together.",
)
@click.option(
    "--min-samples",
    default=1,
    show_default=True,
    help="Minimum faces required to form a cluster.",
)
def cluster(directory: Path, eps: float, min_samples: int):
    """Group every indexed face by identity using DBSCAN clustering.

    Requires the directory to be indexed first with [bold]facetrace scan[/bold].
    """
    from .recognizer import cluster_faces
    from .storage import index_path, load_index

    if not index_path(directory).exists():
        console.print(
            "[yellow]No index found.[/yellow]  "
            "Run [bold]facetrace scan <directory>[/bold] first."
        )
        return

    index = load_index(directory)
    clusters = cluster_faces(index, eps=eps, min_samples=min_samples)

    if not clusters:
        console.print("[yellow]No faces in the index.[/yellow]")
        return

    noise = clusters.pop(-1, [])
    named = {k: v for k, v in sorted(clusters.items())}

    summary = f"[green]{len(named)}[/green] identit{'ies' if len(named) != 1 else 'y'} detected"
    if noise:
        summary += f"  +  [yellow]{len(noise)} unmatched face(s)[/yellow]"
    console.print(f"\n{summary}\n")

    for cluster_id, faces in named.items():
        img_counts: dict[str, int] = {}
        for f in faces:
            img_counts[f["image"]] = img_counts.get(f["image"], 0) + 1

        unique_images = len(img_counts)
        total = len(faces)
        label = f"Person {cluster_id + 1}  —  {total} appearance(s) in {unique_images} image(s)"

        table = Table(title=label, box=box.SIMPLE_HEAVY)
        table.add_column("Image", style="cyan")
        table.add_column("Appearances", justify="right", style="magenta")

        for img, count in sorted(img_counts.items()):
            table.add_row(img, str(count))

        console.print(table)

    if noise:
        console.print(
            f"[dim]{len(noise)} face(s) not grouped (noise).  "
            "Try lowering [bold]--eps[/bold] or setting [bold]--min-samples 1[/bold].[/dim]\n"
        )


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
