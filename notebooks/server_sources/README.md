# Recovered plotting source

`Station_template_CC_plot.ipynb` contains original cell 27 (zero-based) from
`/home/velgueta/notebooks/RainierDas/TM-seismometerdata/templates-seismometers.ipynb`.
It plots saved CC results for template `20230827T101023` with threshold 0.55.
The only executable change is to save its PNG into this repository's `figures/`
directory instead of the original server result folder. All scientific settings
are preserved. The extraction, source hash and change are recorded in
`../../docs/server_source_manifest.json`.

This notebook needs the original derived CC cache, not waveform processing. For
the small-table station panel, use `../Fig8_station_panel_from_csv.ipynb`.
The full two-panel notebook is `../Fig8_template_matching_from_csv.ipynb`; its
DAS CSV has now been recovered with its per-block timing verified; the full
CSV notebook executes successfully. The recovered server-source
notebook was syntax-checked without reading the full cache a second time.

Related infrastructure and surface-event examples were located during the search,
but their configured dates/filters did not establish that they generated the
paper's exact panels. They were not relabeled as final figure code or copied into
the repository as certified reproductions. See the recovery report.
