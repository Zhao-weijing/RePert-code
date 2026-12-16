# Getting the two data attachments

For the full CPU workflow use the two ZIP files supplied with the revised RePert manuscript. During peer review, obtain them from the manuscript's supplementary files in the journal submission system. If you received a review package, use the copies alongside Supplementary Software 1.zip. If the attachments are unavailable, request the exact revision files from the corresponding author. The two ZIP files are distributed separately from this software release.

| Required filename | Archive contents | Used for |
|---|---|---|
| Supplementary Data 1.zip | `Source_Data/` | Figure inputs, numerical checks and saved prediction diagnostics |
| Supplementary Data 2.zip | `Additional_Data/` | Additional table records, genetic comparisons and sci-Plex3 summaries |

The code repository contains [expected SHA-256 values](archives.json). Keep both ZIPs unchanged. Extract only the software archive. The default layout is

```text
project/
    RePert-code/
        revision/
    Supplementary Data 1.zip
    Supplementary Data 2.zip
```

Run these from the repository root with Python 3.12. The first command works without the data. The second checks both original ZIPs without extracting them or installing Python packages.

```sh
python -B revision/reproduce.py --verify-only
python -B revision/reproduce.py --check-data
```

For a different folder, append `--data "/path/to/attachments"` to the second command and the full run. If a checksum differs, obtain the original file again. Recompressing extracted data changes the ZIP digest.

Continue with the [CPU workflow](README.md). The [source catalogue](DATA_SOURCES.md) and [training guide](TRAINING.md) cover external inputs for model fitting.
