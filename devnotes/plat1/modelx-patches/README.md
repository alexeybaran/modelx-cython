# modelx patches (PLAT-1)

The modelx changes of PLAT-1, as `git format-patch` output against modelx
`claude/lifelib-asset-alm-library-s3l80l` at `cf0da32`; the same commits are on
`claude/alm-plat1-s3l80l` of alexeybaran/modelx. Apply with
`git am devnotes/plat1/modelx-patches/*.patch` in a modelx checkout of that base.

* `0001` FIX: an exported model raises `StaleItemSpaceError` when a Reference is set on a Space
  whose ItemSpaces were made with the old value (item 3; lifelib ALM fw1
  `repro_export_stale_reference.py`). Test: `modelx/tests/export/test_reference_reassigned.py`.
