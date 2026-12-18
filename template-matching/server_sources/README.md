# Recovered server TM source snapshot

Recovered on 17 December 2026 from
`/home/velgueta/notebooks/project_Mt-Rainier_DAS/Scripts/` on `sermeq`.
See `../../docs/server_source_manifest.json` for original paths and SHA-256 hashes.

The four Python files belong to the same server directory. They are kept together
to avoid silently combining a newer driver with older helper modules. They do not
replace the historical files in the parent directory. Python comments were
removed to keep the added documentation in English. The helper filename is
`get_analysis_files.py`; the driver's import was renamed to match it. One Spanish error message was translated to English. Apart from that diagnostic
message, the helper import name and docstring trailing whitespace, Python abstract
syntax trees match the server sources. No dates, channels, filters, thresholds or calculations were changed.

This is a recovered working snapshot, not a certification of the final paper's
production configuration. It is not safe to import the driver to inspect it:
the original driver runs processing at module level and writes to its configured
output directories. It was neither imported nor executed during collection.
Read the code and configure output locations in a separate working copy before
running a new analysis. No waveform or full matching run is needed to use the
small station CC table added to the repository.

## Preserved settings and discrepancies

- Driver: 50 Hz inputs; channels `[0, 2500)`; 5-second templates; second-order
  2-10 Hz bandpass; templates selected from 25-31 August 2023 within 35 km;
  matching from 23 August 2023 21:00 to 23 November 2023 21:00 UTC.
- The driver's input root is `/data/fast0/rainier50Hz/2023/` and its output root
  is `/data/data2/veronica-rainier/cc_results`. These are preserved source paths.
- `get_analysis_files.py` (originally `getanalisisfiles.py`) uses 18 x MAD in its result-screening/plotting functions;
  its MAD definition and rounding are preserved. The supplied manuscript instead
  describes 20 x MAD, 2-9 Hz filtering and a 25-km template query. The author
  reports that the 25-km query gives the same template count. The query radius
  is separate from the evaluation region; no detection-count change is inferred.
  The preserved code settings were not edited.
- The legacy `process_folders_and_plot` concatenates `os.listdir` results without
  sorting and pairs them with a prefix of the saved timestamp array. That method
  does not verify missing correlation-file indices. It is preserved as found;
  the unresolved mapping was not used to manufacture a Figure 8 DAS CSV.

The current compact CSV exporter in the parent directory accepts self-describing
`cc_*.npy` dictionaries. The legacy DAS `corrs_*.npy` arrays have a different schema
and must not be passed to it as if they were the same format.
