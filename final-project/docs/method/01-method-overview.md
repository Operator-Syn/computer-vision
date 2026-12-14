<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Method overview

This is the index to the four method documents and how they connect.
In: nothing; read it first.
Out: the order to read them in, and the command behind each step.

| Document | Covers |
| --- | --- |
| [data-acquisition.md](02-data-acquisition.md) | why a public dataset, where it came from, what was rejected |
| [data-cleaning.md](03-data-cleaning.md) | threshold, crop, pad, resize, near-duplicate groups, the manifest, the known grouping leak |
| [pipeline.md](04-pipeline.md) | every stage end to end, commands, environments, the audit gate, the live camera code |
| [training-process.md](05-training-process.md) | the two-stage recipe, the split arithmetic, results, why each choice was made |
| [experiment-log.md](06-experiment-log.md) | what was tried, what failed, what was retracted and what each mistake cost, in order |
| [throughput.md](07-throughput.md) | where an epoch's time goes, what parallelism and batching did and did not help, and how to reproduce it |

## How they relate

```mermaid
flowchart LR
    SRC["Public dataset, 4800 images"]
    ACQ["Data acquisition"]
    REJ["Rejected: own recording, bounding box sets, surveillance sequences"]
    CAM["Live camera code, reference only"]

    subgraph PIPE ["Pipeline, pipeline.md"]
        CLEAN["Data cleaning, public.py"]
        MAN["Manifest and 128 px masks"]
        AUD["Audit gate, audit.py"]
        SPLIT["Group split, dataset.py"]
        TRAIN["Training, train.py and augment.py"]
    end

    LEAK["Known leak: grouping compares to first frame only"]
    RUN["Run records, run.json and model.pt"]
    RES["Results, course/progress.md"]
    TP["training-process.md"]

    SRC --> ACQ
    ACQ --> CLEAN
    ACQ -.-> REJ
    CLEAN --> MAN
    CLEAN -.- LEAK
    MAN --> AUD
    AUD -->|"pass"| SPLIT
    SPLIT --> TRAIN
    TRAIN --> RUN
    RUN --> RES
    TRAIN -.- TP
    CAM -.-> PIPE
```

Solid arrows are data flow. Dashed lines are side branches or notes. The audit is a gate: when it fails, `train` refuses to start. In code both `audit` and `train` build the split themselves from the manifest.

## Step by step

| Step | File | Input | Output | Command |
| --- | --- | --- | --- | --- |
| Acquire | [data-acquisition.md](02-data-acquisition.md) | Kaggle or IEEE DataPort download | `data/silhouettes/<class>/*.jpg`, 4,800 files | one Hypertext Transfer Protocol (HTTP) GET, then unzip |
| Clean | [data-cleaning.md](03-data-cleaning.md) | `data/silhouettes/` | `captures/public/<class>/NNNNN.png` and `captures/manifest.csv` | `python -m totbb.data.public --root data/silhouettes --out captures/public --manifest captures/manifest.csv` |
| Audit | [pipeline.md](04-pipeline.md) | `captures/manifest.csv` | split sizes, baseline, noise floor, exit code 0 or 1 | `uv run python -m totbb.data.audit --manifest captures/manifest.csv` |
| Train | [training-process.md](05-training-process.md) | `captures/manifest.csv` | `runs/single-split/<name>/model.pt` and `run.json` | `uv run --group train python -m totbb.training.train --manifest captures/manifest.csv --split group --out runs/single-split/<name>` |
| Read the record | [pipeline.md](04-pipeline.md) | `runs/single-split/<name>/run.json` | test accuracy, macro F1 score, confusion matrix, diagnostics | open the JavaScript Object Notation (JSON) file |
