# Panel preparation and final figure assembly

The author reports that some figures combine panels prepared separately by
Veronica and Manuelka. Figure 1 is explicitly confirmed as a merged figure, and
Figure 1b is confirmed as Veronica's `Map_seisRainier` contribution.

## Original figure authorship and repository preparation

Veronica prepared the original Figure 1b map before this repository-collection
task. `Map_seisRainier.ipynb` was already on `main` in commit `16e5632`
(22 May 2025), authored by Veronica Gaete Elgueta. All six `fig.plot` calls in
the current PR are AST-identical to that pre-existing notebook. This PR packages
and documents her map. Original panel credits remain those confirmed by the
authors; no ownership of other panels is inferred from repository updates.

## Separately prepared panels

Figure 2 and the author's "last two" figures may also follow this workflow.
The exact numbering of those final two figures and their panel-by-panel ownership
have not been confirmed. No author assignments have been inferred for them.

For these figures, accountability is tracked at panel level:

1. Panel author or contributor, where confirmed.
2. Source notebook/script or original supplied panel asset.
3. Numerical input tables or external data references, with hashes where recovered.
4. Scientific settings and any source/caption differences.
5. Final assembly and visual additions as a separate step.

The absence of a single combined plotting notebook does not, by itself, mean
the analysis code is missing. The remaining search should identify the underlying
panel sources/assets and their inputs. It should not invent a combined notebook
or change scientific parameters to mimic the finished artwork.

Figure 1 is documented in `figure1_map_accountability.md`. For Figure 2, bridge
processing is present; the traffic/snowplow panel sources/assets still need
identification. For Figure 9, CCF/ACF processing exists; the plotted CCF, ACF and
weather panel sources/derived inputs still need identification. Manual assembly
is compatible with reproducibility once those panel inputs and methods are
accounted for.
