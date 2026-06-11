# Facetrace

A command-line tool that scans a directory of images, detects faces, and lets you find the same face appearing across multiple photos.

## Installation

### 1. Install system dependencies for dlib

**macOS**
```bash
brew install cmake
```

**Ubuntu / Debian**
```bash
sudo apt install cmake build-essential
```

**Windows** — install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) and [cmake](https://cmake.org/download/).

### 2. Install Python dependencies

```bash
pip install dlib face-recognition
pip install -r requirements.txt
pip install -e .
```

## Usage

### Index a directory

Scan every image in `~/Photos` and store face encodings alongside it:

```bash
facetrace scan ~/Photos
```

Use the slower but more accurate CNN model (GPU recommended):

```bash
facetrace scan ~/Photos --model cnn
```

### View the index summary

```bash
facetrace info ~/Photos
```

### Show faces in a single image

```bash
facetrace show portrait.jpg
```

### Find where a face appears

Find all indexed images that contain the same person(s) as `query.jpg`:

```bash
facetrace match query.jpg ~/Photos
```

Tighten or loosen the match threshold (default `0.55`; lower = stricter):

```bash
facetrace match query.jpg ~/Photos --tolerance 0.45
```

### Group faces by identity

Cluster every indexed face into likely identities:

```bash
facetrace cluster ~/Photos
```

Tune the clustering distance (default `0.5`):

```bash
facetrace cluster ~/Photos --eps 0.45
```

### Clear the index

```bash
facetrace clear ~/Photos
```

## How it works

1. **Detection** — `face_recognition` (wrapping dlib) locates faces in each image.
2. **Encoding** — Each face is converted to a 128-dimensional vector.
3. **Index** — Encodings are saved to `.facetrace_index.json` inside the scanned directory.
4. **Matching** — Query face encodings are compared against the index using Euclidean distance.
5. **Clustering** — All encodings are grouped with DBSCAN to identify recurring individuals.

## Detection models

| Flag | Speed | Accuracy | Notes |
|------|-------|----------|-------|
| `hog` (default) | Fast | Good | Runs on CPU |
| `cnn` | Slow | Excellent | Use with a GPU for reasonable speed |
