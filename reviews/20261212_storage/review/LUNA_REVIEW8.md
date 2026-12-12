A. Previous MAJOR findings

1. Late dependency after recomputation: **NOT CLOSED**. `decisions_now()` runs once before removal, while `named_now()` runs only after deletion (`PROMPT8.md:791-796`, `875-880`). A GPU queue worker can write a record, symlink, or milestone under a reference root after recomputation; queue locks protect queue JSON files, not those records. The post-run report detects the loss but cannot prevent it.

2. Replacement race: **NOT CLOSED as a general invariant**. The original-path replacement is handled by no-replace rename and inode comparison, but after the private inode is checked, another GPU worker or queue tool could remove/rename that private inode and create another file. The tool can then unlink the replacement before checking the held inode’s link count; the check is post-destruction (`PROMPT8.md:834-857`). This is closed only under an explicit condition that no process can mutate the family trees during the run.

B. Other concrete defects

- Reference discovery is not fail-closed. `references()` skips `blobs`, `.git`, `audio`, and other directories, and does not walk linked directories (`PROMPT8.md:161`, `220`). Oversized or unreadable records are merely reported (`PROMPT8.md:364-366`); pruning does not refuse them. For example, a pre-existing `refs/blobs/selection.yaml` naming an intermediate checkpoint is invisible, so that checkpoint can still be removed.

- Manifest creation truncates an existing `OUT.json.tmp` with `"w"` before replacing the output (`PROMPT8.md:428-435`). A prior evidence file at that path can be overwritten.

C. Verdict

Unconditionally: **NO-GO** for both:

1. `intermediate` + `optimizer_intermediate`
2. Those reasons plus `optimizer_last`

A conditional **GO** is acceptable only if all of these are guaranteed for the entire manifest, dry-run, execution, and post-run period:

- no GPU worker, queue tool, or other session writes, renames, links, or changes metadata anywhere under the family roots or reference roots;
- all queue workers are idle or have no job capable of touching those trees;
- every reference root is complete and has no relevant skipped, linked, oversized, or unreadable records;
- the owner separately authorizes removing non-milestone `optimizer_last` states.

To make this unconditional, the tool must fail closed on all omitted reference material, and all writers must share a lock covering the complete dependency scan and removal. The latter requires changing the other writer processes; operational quiescence does not.

D. Residual risks

Root-owned processes whose `/proc` descriptors cannot be inspected may evade the open-file check. A power loss after unlink but before successful directory synchronization can leave durable storage and journal state divergent. References encoded only on another machine, in unsupported formats, or solely through unresolved variables remain unseen.

Not verified: no worker-side tests, real manifests, queues, or first `--execute` were run.