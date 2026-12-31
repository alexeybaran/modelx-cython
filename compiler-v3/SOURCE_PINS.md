# Source pins

Use these revisions to resume the handover. The exact compiler handover revision is the commit containing this file on `codex/compiler-v3-upstream`. An upstream refresh requires a separate source lock and affected checks.

| Role | Exact source |
|---|---|
| Live modelx upstream functional control | [`2ea9cd2195c400e054b494c9646c0265cf11e9a7`](https://github.com/fumitoh/modelx/commit/2ea9cd2195c400e054b494c9646c0265cf11e9a7) |
| modelx-cython upstream functional control and original Direct A compiler | [`14863cf22196860031d519ac4d012602bc645d3b`](https://github.com/fumitoh/modelx-cython/commit/14863cf22196860031d519ac4d012602bc645d3b) |
| Authored lifelib baseline | [`21d25847c7dc19ee0c9eb4a2f787269a5a92bb8a`](https://github.com/lifelib-dev/lifelib/commit/21d25847c7dc19ee0c9eb4a2f787269a5a92bb8a) |
| lifelib model-selection register | [`b6bac6d0787bceaacf8aa94808f9f9e5ffe1b0b9`](https://github.com/alexeybaran/lifelib/tree/b6bac6d0787bceaacf8aa94808f9f9e5ffe1b0b9/devnotes/compiler-models) |

[upstream.py](upstream.py) is the executable source of truth for the upstream functional pins. These controls verify the declared behaviors on the pinned dependencies. Performance controls also require the exact model, initial inputs, schedule, precision, provider, build, host and timer evidence.

## Prototype lineage

| Historical source | Commit |
|---|---|
| Recursive PR 63 comparison base | [`d22426fbac8637f84510902c2fa33b6466e5acb4`](https://github.com/alexeybaran/modelx-cython/commit/d22426fbac8637f84510902c2fa33b6466e5acb4) |
| Recursive PR 63 comparison head | [`eb7fcc41fcf07e94938d06e9433dc0bc42b3e4df`](https://github.com/alexeybaran/modelx-cython/commit/eb7fcc41fcf07e94938d06e9433dc0bc42b3e4df) |
| Recursive benchmark procedure | [`acd2862642412efb7e15208fbbd7878b4759cf1a`](https://github.com/alexeybaran/modelx-cython/commit/acd2862642412efb7e15208fbbd7878b4759cf1a) |
| Second Direct compiler | [`0cb1cb7f9dfeac4bff45df4ff0b96780f2cd725f`](https://github.com/alexeybaran/modelx-cython/commit/0cb1cb7f9dfeac4bff45df4ff0b96780f2cd725f) |
| ISL prototype B | [`3ef53061597c6be757c8bea72dc506d6c31ac55e`](https://github.com/alexeybaran/modelx-cython/commit/3ef53061597c6be757c8bea72dc506d6c31ac55e) |
| GPU pilot | [`1298d14fa34d3bc77ad1ba3a4a5f62767ff3ab11`](https://github.com/alexeybaran/lifelib/commit/1298d14fa34d3bc77ad1ba3a4a5f62767ff3ab11) |
| PoC 7 native | [`04ed423a047a0e8154727513223024a58da04fbe`](https://github.com/alexeybaran/lifelib/commit/04ed423a047a0e8154727513223024a58da04fbe) |
| Fast export PR 2 | [`590313a9ca82b39b399fb3d4357e89f2c9e90e6d`](https://github.com/alexeybaran/modelx/commit/590313a9ca82b39b399fb3d4357e89f2c9e90e6d) |

The [prototype catalogue](PROTOTYPES.md) has individual PR 63 commits, additional mechanisms and their transfer tests. The authorized local source lock and reference manifests pin overlays and built controls. Corrected C and K1 are restored overlays and must be identified by their private manifests. The historical C commit alone cannot identify either of those controls. Follow [startup](START_CODEX.md) to verify the private pins before using their results.
