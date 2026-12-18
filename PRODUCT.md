# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Static HTML/CSS with self-contained browser JavaScript, no build step, served by GitHub Pages from a `gh-pages` branch. Confirmed by the user 2026-12-17.

## Users

Primary: classmates and the general public arriving from the repository link. Situation: curious what this project is and whether it actually works. Job: watch pose recognition work, then follow how it was built. Secondary: the course adviser and graders (CSC173, MSU-IIT), who need the method and the real numbers reachable within the same scroll.

## Product Purpose

Tell the story of how "Think Outside the Bounding Box" was developed — the human decisions, the challenges hit, the workarounds, and the limitations that remain — for a study that compares four hand-crafted silhouette shape descriptors against a fine-tuned MobileNetV3-Small classifier on identical held-out frames. Success: a visitor plays with the method's mechanism in the browser, follows the development story as an honest first-person account, and can reach every reported number without digging.

## Positioning

The method is the name: silhouettes are compared by normalising outside the bounding box (crop, align, scale to 128×128), so a short figure can match a tall one and what remains is pose. The comparison runs both arms on the same group-disjoint held-out frames and reports what it can and cannot claim. A neighbouring project could not truthfully copy the pairing of that mechanism with a fully honest account of its own failures.

## Operating Context

A static site on GitHub Pages (`gh-pages` branch of Operator-Syn/computer-vision), reachable from the repository front page. Source material lives in the repository: `final-project/README.md` (canonical copy), `docs/course/02-progress.md` (results tables), `docs/images/` (six figures drawn from saved records), `docs/demo/replay.mp4` (recorded 48-frame replay), `docs/method/06-experiment-log.md` (attempts, failures, retractions — the raw material of the development story), `results/` (committed small records). Course context: final week, week of 2026-12-17.

## Capabilities and Constraints

- Static, no build step, no backend; interactive pieces are self-contained browser JavaScript that must work offline from a clone.
- Interactive playgrounds run real algorithms on real recorded data in the visitor's browser. The replay playground replays recorded per-frame predictions; no model inference runs in the browser, and the site must not imply otherwise. Model weights are not committed; they live on the `v1.0.1` release.
- Every number shown is traceable to a committed record. Claims stop where the data stops: no webcam accuracy is claimed anywhere (none was measured); generalisation to unseen bodies is untested; the replay's 43/48 is those 48 frames only, a sample and not an estimate.
- Dataset attribution is required: "Silhouettes for Human Posture Recognition", IEEE DataPort, DOI 10.21227/9c9b-3j44, CC BY 4.0. Code licence: GPL-3.0-or-later.
- Prose is first person, written as the author, in plain human language; the development story draws on events recorded in the experiment log, never invented ones.
- Open decision (user deferred 2026-12-17): which playgrounds ship. Proposed set: a bounding-box normalisation playground (the mechanism, live), a descriptor-distance playground, a replay/confidence-cutoff playground using the recorded held-out frames. Browser-native model inference is not promised and not planned.

## Brand Commitments

- Name: "Think Outside the Bounding Box" — the name describes the method, not a joke.
- Voice: first person, plain, concrete, honest about failures; the register of the repository's own captions ("demo, not a measured result"). Explicitly excluded: generic AI-flavoured taglines, marketing filler, emoji decoration — the user named this as the failure that would make a polished result feel wrong.
- Every caption that labels a demo or a sample carries the same honesty the repository uses.

## Evidence on Hand

- Six figures, drawn from saved records: `final-project/docs/images/` (training curve, recipe ranking, two confusion matrices, turning-angle confusion, adaptation curves).
- Recorded demo: `final-project/docs/demo/replay.mp4` (48 held-out frames, 43/48 on those frames; the model scores 0.9329 on all 447 test frames).
- Results tables and caveats: `final-project/docs/course/02-progress.md`; per-frame recorded predictions for the 48 replay frames exist locally in `runs/single-split/final/` (rebuildable; the source manifest `captures/manifest.csv` is not published, so replay assets must be exported as static site data).
- Development-story source: `final-project/docs/method/06-experiment-log.md` (recorded attempts, failures, retractions) and `docs/method/` documents.
- Absence: no webcam accuracy data exists anywhere; none will be shown or implied.

## Product Principles

1. The playground is the argument: let the visitor perform the method's one idea (normalise outside the bounding box) before reading a sentence about it.
2. Human prose over generated prose: real recorded events, first person, plain words, no taglines.
3. Every number traceable to a committed record; claims stop where the data stops.
4. The development story includes the failures — a workaround told without the challenge that forced it is a lie by omission.
5. Static and standalone: the site works from a clone, offline, with no build step.
