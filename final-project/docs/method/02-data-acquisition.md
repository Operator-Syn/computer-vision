<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Data acquisition

This step gets the raw silhouette images onto disk.
In: a download of the public dataset "Silhouettes for Human Posture Recognition" (a free account or a Kaggle token is needed).
Out: 4,800 Joint Photographic Experts Group (JPEG) files under `data/silhouettes/<class>/`, which [data-cleaning.md](03-data-cleaning.md) turns into masks.

## Why public data

I cannot film myself, so my first plan, recording my own webcam data in two sittings, was abandoned. The experiment needs labelled binary silhouettes of four postures, and a public dataset provides them. The camera code stays in the repository as a reference and is not the data source.

Four options were considered:

| Option | Outcome |
| --- | --- |
| (a) Synthetic bodies | Not used. The `anny` package is installed under the `train` dependency group in `pyproject.toml`, but no code imports it. |
| (b) One 12-second real clip | Not used. |
| (c) Keep two recording sittings | Not possible without filming. |
| (d) A public silhouette dataset | Chosen. |

## The chosen dataset

| Property | Value |
| --- | --- |
| Title | Silhouettes for Human Posture Recognition |
| Citable source | Institute of Electrical and Electronics Engineers (IEEE) DataPort, digital object identifier (DOI) 10.21227/9c9b-3j44 |
| Mirror | Kaggle dataset `mexwell/silhouettes-for-human-posture-recognition` |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Files | 4,800 JPEG, 512x512, 3 channels |
| Classes | standing, sitting, bending, lying, 1,200 each |
| Polarity | figure is DARK on a WHITE background |

The class names must match the four directory names exactly. `src/totbb/data/dataset.py` fixes the class order as `POSES = ("standing", "sitting", "bending", "lying")`, and `public.ingest` raises `FileNotFoundError` if any of those directories is missing.

## How it was obtained

IEEE DataPort needs a free account login and the Kaggle copy needs an API token. Neither existed on the machine. I supplied a Kaggle bearer token, stored in a file outside the repository. The token is never printed, committed or quoted in these documents.

The download was one Hypertext Transfer Protocol (HTTP) GET:

```text
GET https://www.kaggle.com/api/v1/datasets/download/mexwell/silhouettes-for-human-posture-recognition
Authorization: Bearer <token>
```

| Result | Value |
| --- | --- |
| Status | HTTP 200 |
| Size | 30,666,755 bytes |
| Time | 10 seconds |
| Format | zip (magic bytes `PK\x03\x04`) |
| Saved as | `data/raw/silhouettes-posture.zip` |
| Extracted to | `data/silhouettes/<class>/` |

The `kaggle` command-line tool is not installed, so plain HTTP was used. The zip holds 4,800 files laid out as `<class>/<number>.jpg` (for example `bending/1.jpg`), which extracts straight into the layout `public.py` expects. On disk afterwards, `data/silhouettes` is 56 MB with 4,800 source images.

## Sources checked and rejected

| Source | What it is | Why it was not used |
| --- | --- | --- |
| bbpostures.free.fr "Human Posture Datasets" (Boulay/Belen set) | Reachable with no account. `person1.tar.gz` is 41,279,642 bytes (downloaded in 2 min 39 s) and holds seq1, seq2 and seq3 with 512, 601 and 532 colour frames at 388x284. | A sampled frame showed a ceiling-mounted surveillance view of a cluttered office with a small person. Labels are per sequence, not per frame, and the frames are not pre-segmented. Segmenting them would cost more than the rest of the project. |
| CAUCAFall | Fall-detection videos with bounding boxes in the You Only Look Once (YOLO) format: 20,001 frames, 20,099 boxes, CC BY 4.0. 8,326,349,365 bytes. | It holds boxes, not masks, so it cannot supply silhouettes. It was fetched through a rented server because the direct route measured 0.14 MB/s against 18.9 MB/s from the server. The file was checked against its SHA-256 (Secure Hash Algorithm, 256-bit) and extracted. |
| Self-recorded webcam data | The original plan. | I cannot film myself. |

CAUCAFall still occupies about 7.8 GB (zip) plus 7.9 GB (extracted) under `data/`. It is a cleanup candidate and nothing reads it.

## Provenance caveat

The IEEE DataPort record is the citable source. Where the underlying images originally came from is not established here. The Kaggle mirror's acknowledgement was noted during the search and was not independently verified. The dataset has no subject or session metadata, so the held-out axis later is a near-duplicate group and not a person (see [data-cleaning.md](03-data-cleaning.md)).

## How to reproduce

1. Obtain the dataset from IEEE DataPort or the Kaggle mirror.
2. Place it as `data/silhouettes/<class>/*.jpg`, with the four class directories named above.
3. Run the ingestion in [data-cleaning.md](03-data-cleaning.md).

`data/`, `captures/` and `runs/` are gitignored (see `.gitignore`), so the repository holds the code that rebuilds the data, not the data. The dataset is cited by DOI and not vendored. `.gitignore` also ignores every `*.png` and `*.jpg` outside `docs/`.
