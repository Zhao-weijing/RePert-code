# Maintaining the software archive

Run the commands below in a Git checkout with Python 3.12. Readers using an extracted archive can use the [reproduction guide](README.md) without Git.

## Review changes

`MANIFEST.csv` covers non-Markdown software files including the original example inventory in `metadata/FILE_MANIFEST.csv`. The two inventories exclude Markdown and `metadata/DOCUMENTS.csv`. That separate file records Markdown hashes. A wording change leaves the computational hashes unchanged. Broken local file links and private path or token markers can still fail a check.

```sh
git status --short
git diff
git diff --cached
python -B scripts/maintain_release.py check
python -B -m unittest discover -s revision/tests -v
```

The tool uses Git's tracked paths and reads their current working files, including unstaged changes. Add new intended files individually to the index. Keep supplementary data, outputs and private files outside the checkout. Investigate unexpected changes before regenerating hashes. Checksums detect differences against an inventory. They cannot establish source authenticity by themselves.

## Prepare an archive

After reviewing intentional changes, refresh the inventories, inspect their diff and stage them for the candidate. A documentation-only edit should change only the documentation inventory among the three. The strict check and pack command require all three inventories to match.

```sh
python -B scripts/maintain_release.py update
git diff -- MANIFEST.csv metadata/FILE_MANIFEST.csv metadata/DOCUMENTS.csv
git add -- MANIFEST.csv metadata/FILE_MANIFEST.csv metadata/DOCUMENTS.csv
python -B scripts/maintain_release.py check --strict
python -B scripts/maintain_release.py pack "../Supplementary Software 1.zip"
```

Choose a new output path outside the checkout. The command creates a local ZIP and prints its SHA-256. It does not publish anything. Extract into a new directory, install the dependencies in a fresh environment, run the [full CPU workflow](README.md) and inspect both numerical and pixel results. Keep the ZIP checksum with the verification record.

The [revision workflow](../.github/workflows/revision.yml) checks source integrity, packaging behavior and the saved S15 diagnostics without journal attachments. The two-archive CPU run and comparisons with independent training outputs remain separate checks.
