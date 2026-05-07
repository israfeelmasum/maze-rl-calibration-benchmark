# Release checklist (GitHub + Zenodo)

The flow below produces a citable, archived, DOI-bearing release.

## 1. Final pre-flight on the local copy

```bash
# Clean run from a fresh environment
python -m pip install -r requirements.txt
python experiments.py --quick           # ~10 s smoke test
python experiments.py --aggregate       # rebuild summaries from results/raw/
node paper/build_paper.js               # rebuild .docx
git status                              # should be clean
```

Update three files with the version you're cutting:

- `CITATION.cff` — `version` and `date-released`
- `.zenodo.json` — `version`
- `CHANGELOG.md` — new section at the top with the date

## 2. Publish to GitHub

If you don't already have a remote:

```bash
# From inside the working copy (after cloning maze_rl_repo.bundle)
gh auth login                                # or set up SSH
gh repo create maze-rl-calibration-benchmark \
    --public \
    --source=. \
    --description "A calibration benchmark of tabular Q-Learning vs. one-hot DQN on enumerable mazes" \
    --homepage "https://github.com/israfeelmasum/maze-rl-calibration-benchmark"
git push -u origin main
```

If `gh` isn't installed, create the repo on github.com first, then:

```bash
git remote add origin git@github.com:israfeelmasum/maze-rl-calibration-benchmark.git
git branch -M main
git push -u origin main
```

After the push, on the repo's GitHub page:

- Add topics: `reinforcement-learning`, `benchmark`, `q-learning`, `dqn`, `numpy`, `reproducibility`
- Pin the README, paper PDF (export from the .docx if you want a PDF mirror)
- Set "About" → website to your paper's eventual TMLR/arXiv URL

## 3. Connect Zenodo

One-time setup:

1. Go to <https://zenodo.org> and sign in with ORCID or GitHub.
2. Settings → GitHub → flip the toggle next to your repository to **On**.
   Zenodo now watches that repo for releases.
3. The first time, Zenodo will offer to create a DOI for the repo as a whole
   (the "concept DOI") and a separate DOI for each future release.

Cut the first release:

```bash
git tag -a v2.0.0 -m "v2.0.0 — calibration benchmark with algorithmic ablation"
git push origin v2.0.0

# Either via gh CLI:
gh release create v2.0.0 \
    --title "v2.0.0 — calibration benchmark with algorithmic ablation" \
    --notes-file CHANGELOG.md \
    paper/Comparative_Study_RL_Maze_Navigation.docx \
    maze_rl_repo.bundle
# Or click "Draft a new release" on github.com.
```

Within ~1 minute Zenodo will:

- Pull the tarball of `v2.0.0`
- Read `.zenodo.json` for metadata
- Mint a release DOI (e.g. `10.5281/zenodo.1234567`)
- Email you the badge snippet

Add the DOI badge to the top of `README.md`:

```markdown
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.1234567.svg)](https://doi.org/10.5281/zenodo.1234567)
```

Add the same DOI to `CITATION.cff`:

```yaml
identifiers:
  - type: doi
    value: 10.5281/zenodo.1234567
    description: Zenodo archive of v2.0.0
```

Re-commit and push (the badge does not need a new release).

## 4. Optional but recommended

- **arXiv mirror**: convert `paper/Comparative_Study_RL_Maze_Navigation.docx`
  to LaTeX (`pandoc -s -o paper.tex Comparative_Study_RL_Maze_Navigation.docx`),
  fix references, upload to arXiv → cs.LG. This gives the paper a citation
  separate from the code DOI.
- **TMLR submission**: <https://openreview.net/group?id=TMLR>. Reviewers can
  fetch the code from your public GitHub repo. The expected turnaround is
  about nine weeks.
- **Reviewer-anonymous mirror**: for a double-blind venue, run the
  anonymisation step in `NOTES_FOR_REVIEWERS.md` against a private fork
  before uploading the supplemental zip.

## 5. Future releases

Bump `CITATION.cff`/`CHANGELOG.md`/`.zenodo.json`, commit, tag, push tag,
draft GitHub release. Zenodo mints a fresh DOI per release while the
"all-versions" concept DOI stays stable.
