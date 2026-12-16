"""Identify archived plate-sharing across original partitions and the full Fig. 2a cohort."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


base, out = map(Path, sys.argv[1:])
records = {}; names = set()
for modality in ('cp','ge'):
    plates = {}
    for split in ('train','valid','test'):
        with np.load(base/f'{split}_{modality}_plate_rows.npz', allow_pickle=False) as f:
            plates[split] = set(f['plate'].astype(str))
            if modality == 'cp': names.update(f['smiles'].astype(str))
    records[modality] = {**{k:len(v) for k,v in plates.items()},
                         'train_test':len(plates['train'] & plates['test']),
                         'valid_test':len(plates['valid'] & plates['test'])}
orig = pd.read_csv(out/'figure2_panelA_compounds.csv').query("modality=='CP'")
assert len(orig) == orig.canonical_smiles.nunique() == 18082
missing = sorted(set(orig.canonical_smiles) - names)
records['figure2a'] = dict(submitted=len(orig), exact_compound_keys_in_CP_cache=len(orig)-len(missing), missing=len(missing))
pd.DataFrame({'canonical_smiles':missing}).to_csv(out/'fig2a_missing_compounds.csv', index=False)
(out/'archived_plate_audit.json').write_text(json.dumps(records, indent=2))
print(json.dumps(records))
