# hIPPYlib reference mesh

`ad_20.xml` is the unmodified triangular mesh from
[`hippylib/hippylib`, `tutorial/ad_20.xml`](https://github.com/hippylib/hippylib/blob/0a3a7e3d2c30dbf13c24be8d216a70c66281d74e/tutorial/ad_20.xml),
pinned to commit `0a3a7e3d2c30dbf13c24be8d216a70c66281d74e`.

Its SHA-256 checksum is
`837edf183bbe18d45820ad4c23b0e074577eb80e4d03dd11cfed997f31ed8f26`.

The mesh covers the unit square minus two rectangular buildings:
`[0.25, 0.50] × [0.15, 0.40]` and
`[0.60, 0.75] × [0.60, 0.85]`. The fluid area is `0.9`.
Uniform midpoint refinement gives these dimensions:

| Refinement levels | Vertices / P1 degrees of freedom | Triangles |
| --- | ---: | ---: |
| 0 | 534 | 954 |
| 1 | 2,023 | 3,816 |
| 2 | 7,863 | 15,264 |

The [hIPPYlib advection–diffusion tutorial](https://hippylib.github.io/tutorials_v3.0.0/4_AdvectionDiffusionBayesian/)
uses this reference mesh. Two refinements reproduce the domain and P1
dimension described in Figure 1 and Section 7.1 of
[Shen and Chen, arXiv:2601.05868v1](https://arxiv.org/abs/2601.05868v1).
The paper does not name its mesh file: the provenance match is inferred
from the reference problem, geometry and refinement dimensions. The authors'
exact node numbering and refinement connectivity have not been confirmed.

## License and attribution

This third-party mesh asset is distributed under the GNU General Public
License, version 2.0, as specified by the upstream hIPPYlib distribution.
The upstream license and copyright notices are included verbatim as
`LICENSE.hippylib` and `COPYRIGHT.hippylib`.

Copyright (c) 2016–2018, The University of Texas at Austin and University of
California, Merced. Copyright (c) 2019–2020, The University of Texas at
Austin, University of California–Merced, and Washington University in
St. Louis. See `COPYRIGHT.hippylib` for the complete upstream notice.
