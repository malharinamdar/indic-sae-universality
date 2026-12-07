"""Load concept signatures with Bengali nouns paired to their translations.

concept_probe.py numbers concepts by their position in the word lists. The
Bengali noun list has one extra entry at position 173, so every later Bengali
noun sits one position after its Marathi translation. Loading drops that entry
and moves the later ones back by one. The last Bengali noun (sleep) was never
extracted, so 198 Bengali concepts remain (Appendix A of the paper).

positional=True skips the correction. It is only used for the sampling
comparison in Appendix A.1, which predates it.
"""
import os

import numpy as np

from src import config as C

EXTRA_BENGALI_NOUN = 173


def load_signatures(path, positional=False):
    """Return (concept ids, signature matrix) for one concept_sig_*.npz file.

    A bare file name is looked up in SAE_CKPT_DIR.
    """
    if not os.path.dirname(path):
        path = os.path.join(C.SAE_CKPT_DIR, path)
    z = np.load(path, allow_pickle=True)
    ids, sig = z["concept_ids"], z["signatures"]
    if str(z["lang"]) == "bengali" and not positional:
        keep = ids != EXTRA_BENGALI_NOUN
        ids, sig = ids[keep], sig[keep]
        ids = ids - (ids > EXTRA_BENGALI_NOUN)
    return [int(i) for i in ids], sig
