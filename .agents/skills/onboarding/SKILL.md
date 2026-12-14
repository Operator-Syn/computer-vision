---
name: totbb-onboarding
description: "Use when entering, resuming or reviewing work in the totbb silhouette-pose project (final-project/). Orients from the live checkout and a task-routed map."
---

# totbb onboarding

Orient in the `totbb` project ("Think Outside the Bounding Box", the `final-project/` folder of this repository) before
substantial implementation, review, or after context was lost. Onboarding is read-only: no installs, downloads,
training, sweeps, camera access or GPU use. The only files you may edit during onboarding are this skill's own.

## 1. Verify scope

Run `python3 .agents/skills/onboarding/scripts/check_repository_map.py` from the repository root (it also works from any
folder when you pass `--root <git root>`).

- Exit 2: this is not the totbb project. Stop and do not apply the guidance below.
- Exit 1: the map is out of date. Read the failures, trust the live tree over the map, and fix the map after the task
  (see "Keeping the map true").
- Exit 0: the map matches the tracked files. That says nothing about whether the code does what the documents claim.

## 2. Read the live checkout

Before reading any project file, run `git status --short --branch`, `git worktree list`, `git stash list` and
`git log --oneline -10`.

- Existing uncommitted work, other worktrees and other branches are someone's in-flight work. Preserve them: do not
  reset, restore, clean, rebase or switch away from them to make a clean start.
- Note which files already differ from `HEAD`, and whether your task touches them.
- `git status --short --ignored` shows files that exist on disk but not in a clone. The checker fails on those under
  `src`, `tests`, `scripts` and `docs`.

## 3. Read the instructions that apply

This checkout has no contributor or tool instruction files (such as `CONTRIBUTING.md`); the checker fails if a tracked
one appears and the map does not index it. Authoritative guidance today is `final-project/README.md` (what the project
claims, how to run it, the layout) and the document the task's route names. When an instruction file exists, read the nearest one to the files you
will change first, and follow it over this skill.

## 4. Load only what the task needs

Open `references/repository-map.md`, find the task in "Where to start for a task", and read the "Start here" files, then
"Follow with" as the task requires. Do not read the whole `docs/` tree. Commands run from `final-project/`.

## 5. Verify against the source

- Source and tests describe current behaviour. Documents describe intent, method and what was measured on a date; a
  count, flag default or file list in prose may be stale, so confirm it in the code or by listing the folder.
- `final-project/docs/course/01-proposal.md` is a plan. `final-project/docs/method/06-experiment-log.md` and
  `final-project/docs/course/02-progress.md` are historical records of what was measured. Quote them as such and
  recompute from the saved records when a number matters.
- When two sources disagree, prefer the order: the code and tests, then the README, then the method documents, then the
  plan. Resolve silently only when an instruction or recorded decision settles it. Otherwise list the conflict with
  both paths and ask before choosing, especially for anything that changes a stated result, a claim about the webcam, or
  a user-visible behaviour.

## 6. Summarise before continuing

Give a short summary and then carry on with the user's task: the entry points the task goes through, any uncommitted
or branched work that overlaps it, and what you could not verify (for example tests that need `captures/manifest.csv`,
the training dependency group, a GPU, or a camera, none of which onboarding runs).

## Keeping the map true

Update `references/repository-map.md` when a project boundary, the authoritative guidance, or an entry-point path
changes: a module moves or is added, a command is added to `MODULES` in `final-project/src/totbb/__main__.py`, a document
is added or renamed, or an instruction file appears. Then rerun `scripts/check_repository_map.py` until it exits 0. Do
not record status in the map: test counts, results, open work and dates are read from the checkout. Ordinary
implementation changes do not need a map update; verify them from the live tree.

This skill is tracked with the project. Change it in the same commit series as the change that moves a boundary or an
entry point, so a clone always has a map that passes the checker.
