# Provider metadata dependency follow-up — 17 December 2026

PR #716 source: `e8023517ed12b7848f68892880cb5f531ca03717`.
This bounded follow-up restores two historical reproduction manifests to the
PR base and corrects the emitted provider revision to the exact new immutable
Kairos source selected by all five direct declarations and six lock entries:
`ca2d11de1aa69d727b5174d721ce6fc40c95e369`.

The existing installed-consumer regression executes DES, ABM and network
engines, checks known counts, and compares emitted metadata against the
manifest and lock. Its assertions remain unchanged. The independent
`CHECKPOINT_PROVIDER` compatibility namespace remains unchanged; its comment
now states the required replay gate without claiming source equality for the
new provider. A read-only provider comparison shows real changes, including
hazard-clock and scheduler code, so prior replay receipts cannot qualify it.

Observed validation at this stage is structural: all five direct pins and six
selected lock sources identify the emitted revision; the historical files
match the PR base exactly; `git diff --check` passes. These checks are not
installed native execution. Current-head consumer identity, retained checkpoint
replay, provider/consumer parity and ordinary CI remain required. No native
wheel, scientific acceptance, provider promotion or release result is claimed.
The PR remains draft while the current dependency graphs and hosted results
are reconciled. Historical evidence and I07/I10 pending gates retain their
original identities and status.
