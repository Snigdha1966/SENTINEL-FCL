# SENTINEL-FCL: public-safe code candidate

This folder contains project-authored implementation source and a limited study
summary aligned to the revision-15 paper, *SENTINEL-FCL: A Controlled Evaluation
of Shared Drift Coordination in Online Federated Continual Learning for
Surveillance Video*. It is a **local candidate**, not an uploaded repository or
a reviewer-accessible release.

## What this copy contains

- `sentinel/`, `configs/` and `tests/`: project code, configurations and tests.
- `scripts/`: the clean-surveillance, registered group-comparison, matched-feature
  and EWC scripts plus their direct local script dependencies.
- `STUDY_SCOPE.md`: endpoints, signed findings and limits reported in the paper.
- `SOURCE_COPY_RECEIPT.json`: hashes of each source file before and after the
  machine-path substitutions. `verify_public_copy.py` checks the file inventory
  and scans for selected private-path and credential patterns.

The path substitutions change only local dataset/workspace locations; three
legacy module descriptions were also narrowed to match the paper's claims.
These edits do **not** create a new experimental result. The original measured
source and complete evidence are retained privately by the authors. This
public copy is not byte-identical to every measured source file. Reproducing
the full study still requires the public datasets, feature caches, registered
input partitions, full result tensors and the original execution environment.

No raw imagery, cached embeddings, sample membership tensors, checkpoints,
result receipts, figures, paper PDFs, LaTeX publisher template, reviewer
correspondence, personal contact details or prior Git history are included.
The paper is the authority for methods, exact tables and citations. This folder
does not establish native CLAP or FedAGC reproduction, person/video-level
privacy, new-camera performance or physical deployment measurements.

No software license is required merely to let reviewers inspect a repository.
The authors have not selected one, and code ownership has not been
independently verified. Without a license, [GitHub explains that default
copyright applies](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository);
do not assume broader permission to redistribute or modify the code. The
authors should approve this code-only file set, publish a new repository and
test its URL from a reviewer-like account before the paper claims access.
