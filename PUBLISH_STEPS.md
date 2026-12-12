# Before publishing this folder

This is the folder to use for a new repository. Do not push the older local
research stage: it contains internal workspace paths, selected evidence
binaries and earlier Git history. This code-only folder has
no `.git` history, remote, dataset or manuscript asset.

1. Confirm that the included implementation code is the authors' work and that
   the team agrees to show it to reviewers. You may leave the license option
   at **None**; a license is not a condition for reviewer access. Keep the
   repository private only until the authors agree on publication.
2. Run `python verify_public_copy.py` from this folder. It checks file hashes
   and selected private-path, email and credential patterns. A passing scan is
   a useful gate, not a complete security or rights certification.
3. Create a **new** GitHub repository from this folder with a fresh history.
   Do not connect it to the older local stage or import that stage's commits.
   Use a public repository if the authors agree that anyone may view the code;
   otherwise arrange explicit reviewer access to a private repository. The
   authors choose their own Git commit identity.
4. If the repository is to be cited in a journal response, test the exact URL
   and a clean clone from an account with reviewer-like access. Only then update
   the paper's code-availability text and reviewer response.

The full measured evidence and paper submission files remain in the private
project workspace. This code-only copy does not support a full independent
rerun by itself.
