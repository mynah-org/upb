# Overview refresh 2026-12-27 — receipt

Mac-only. Zero SSH, zero GPU, zero downloads, no external publication.
Not committed (coordinator commits after verification).

## Build

Generator restored from git object `73052429` (unmodified build first
reproduced the approved PDF: 8 pages, text diff 0 lines), then edited
in place as the canonical generator for this snapshot. Gallery
counts/labels come from the `gallery_stats.json` sidecar.

```
python3 reviews/20261227_overview/build_overview_v3rev.py html
wrote /Users/gabrielemastrapasqua/source/personal/upb/reviews/20261227_overview/UPB_project_overview_v3rev.html (48049 bytes)
next: Chrome --print-to-pdf-no-header (escalated), then: stamp
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-sandbox \
  --print-to-pdf-no-header --print-to-pdf=UPB_project_overview_v3rev_raw.pdf UPB_project_overview_v3rev.html
578558 bytes written to file UPB_project_overview_v3rev_raw.pdf
python3 reviews/20261227_overview/build_overview_v3rev.py stamp
stamped 8 pages -> /Users/gabrielemastrapasqua/source/personal/upb/reviews/20261227_overview/UPB_project_overview_v3rev.pdf
copied -> /Users/gabrielemastrapasqua/Downloads/UPB_project_overview_20261227.pdf
page images -> /Users/gabrielemastrapasqua/source/personal/upb/reviews/20261227_overview/pages
```

Page count: **8** (`pdfinfo`: Pages: 8, A4). Deliverable:
`~/Downloads/UPB_project_overview_20261227.pdf`
(sha256 `bb8b8d4a13ea823617aba756429da1ff386a63839dab4d4c353a37d586af2fcf`).

## Original preserved

`~/Downloads/UPB_project_overview_v3rev_final.pdf` sha256 before and
after (identical, byte-intact, never written):
`2a767f3f42f417f51c2e590761f6ea8d1206a5976cb1410255d4928a695b2d26`.

## Visual verification

All 8 pages rendered to PNG (`pages/p01.png` … `p08.png`, 130 dpi via
the stamp step) and inspected as images: no cut or overflowing text,
no near-empty pages (pages 2 and 4 carry only figure-avoidance white
space at the foot), diagrams/tables/IPA render correctly (/ɑ̃/
intact p.1; /sˤ/ vs velarisation p.2; Fig. 6 and Table 1 legible;
Refs complete p.8), pagination sane at 8 pages. No RTL-script content
occurs in this document. Internal-ID grep over the final text
(PLAST|KABIG|D3b|FS0|S72|S69|allocator|KAVEL|GENmimi): no hits.

## NOT verified

- Scientific numbers were verified against the listed source
  documents only (PLAN §13.29–13.39, FINDINGS.md spot checks,
  STATE.md top, NIGHT_NOTES, CURRICULUM_UPDATE,
  EOS_DOMAINSHIFT_NOTES, prep RECONCILIATION); underlying worker
  receipts were not re-opened on the DGX (Mac-only window).
- Gallery coverage beyond preview2: SW/XH/YO rows do not exist yet;
  final-pack counts await the LAN regeneration (sidecar refresh).
- Independent/coordinator review of the updated prose: pending
  (this refresh is uncommitted by design).
- Print behaviour on paper (colour fidelity of the teal/navy palette)
  not checked; screen rendering verified only.
