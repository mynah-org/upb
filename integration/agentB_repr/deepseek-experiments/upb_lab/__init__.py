"""Independent UPB experiment package (DeepSeek workstream).

Shared, single-implementation modules used by every experiment here:

* :mod:`upb_lab.ipa`        IPA normalization and segmentation
* :mod:`upb_lab.features`   factorized features + collision audit
* :mod:`upb_lab.vocab`      symbol -> pretrained-row contract
* :mod:`upb_lab.sequences`  per-arm id sequences and the controls
* :mod:`upb_lab.batch`      collation with exact EOS supervision
* :mod:`upb_lab.objectives` distillation + flow anchor + EOS
* :mod:`upb_lab.model`      real Pocket model plumbing
* :mod:`upb_lab.data`       manifests, prompts, latent cache
* :mod:`upb_lab.checks`     the correctness suite
"""

__version__ = "0.1.0"
