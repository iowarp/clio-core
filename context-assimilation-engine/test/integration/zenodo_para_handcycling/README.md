# Zenodo para-handcycling N-of-1 dataset

OMNI files for the longitudinal, multimodal physiological dataset of one
para-handcyclist with spinal cord injury (Spinazzola & Prono, *Scientific
Data* 2026, [doi:10.1038/s41597-026-08691-1](https://doi.org/10.1038/s41597-026-08691-1)),
published on Zenodo as v4.0, [doi:10.5281/zenodo.23168228](https://doi.org/10.5281/zenodo.23168228).

The deposit holds 42 session zips named by recording date (36 training
sessions, 20230714 to 20231211; 6 race sessions, 20231229 to 20240113), 115 MB
to 875 MB each, 15 GB in all. Each zip contains `<date>/<date>.h5` with the
device-processed signals of the Healer wearable, and the authors' derived
features `Variable.mat` (HR, RR) and `PRQ.mat`.

| File | What it ingests |
|---|---|
| `para_handcycling_omni.yaml` | All 42 sessions: every `.h5` and `.mat` member, every dataset. |
| `para_handcycling_race_20231231_omni.yaml` | One race session (the smallest zip) with only the signals the paper's analyses use: limb leads l1/l2, respiration, SpO2, temperature, acceleration and the time vectors. |

Both read the zips as web archives (`https://` sources to `iowarp::`): CAE
fetches the zip's directory and the selected members with HTTP range requests,
so nothing else in the archive is downloaded. The HDF5 members go through the
HDF5 assimilator (one CTE tag per dataset, `description` plus `chunk_N` blobs);
`.mat` members land as binary blobs. Zenodo serves ranged reads: listing a
session's members costs three requests and 65 KB.

## HDF5 layout

From the paper (Table 3) and `h5ls -r` of `20231231.h5` (49 datasets): the root
group carries file-level attributes; each modality is a group holding a
device-specific subgroup (a hexadecimal id) with one dataset per channel and a
time vector `t`. A channel is itself a group with `v` (native values) and/or
`vEng` (engineering units); every dataset is `{N, 1}` float64.

| Group | Datasets (per device subgroup) | Unit | Rate |
|---|---|---|---|
| `/ACCELEROMETER_3D/<id>` | `t`, `x/v`, `x/vEng`, `y/…`, `z/…` | m/s² | 100 Hz |
| `/ECG_LEAD_OFF_8_CH/<id>` | `t`, `la/vEng`, `ll/vEng`, `ra/vEng`, `v1/vEng`..`v6/vEng` | mV | 1 Hz |
| `/ELECTROCARDIOGRAM_8_CH/<id>` | `t`, `l1/v`, `l1/vEng`, `l2/…`, `v1/…`..`v6/…` | mV | 500 Hz |
| `/RESPIRATION_3_CH/<id>` | `t`, `abd/vEng`, `trx/vEng`, `xif/vEng` | RUS | 50 Hz |
| `/SPO2/<id>` | `t`, `spo2_eng/vEng`, `spo2_perfusion_eng/vEng`, `spo2_quality_eng/vEng`, `spo2_status_eng/vEng` | % | ~1 Hz |
| `/TEMPERATURE/<id1>`, `/TEMPERATURE/<id2>` | `t`, `0/v`, `0/vEng` in each: the two sensors (Tskin, Tenv) are two device subgroups, each with one channel named `0` | °C | 1 Hz |

Because `*` matches across `/`, an `hdf5:` pattern can name a group and a
channel without spelling out the device subgroup between them, for example
`hdf5:/TEMPERATURE/*` or `hdf5:/ELECTROCARDIOGRAM_8_CH/*/l1/*`. The selective
OMNI's patterns keep 27 of the 49 datasets: six time vectors, `l1` and `l2`
(4), respiration (3), SpO2 (4), temperature (4) and acceleration (6).

## Running

```bash
export CLIO_SERVER_CONF=/path/to/clio_config.yaml   # CTE + CAE composed
clio_run start --fresh &
export CLIO_CAE_TELEMETRY=/tmp/cae_telemetry.jsonl    # one record per HDF5 file
clio_cae para_handcycling_race_20231231_omni.yaml
clio_run stop
```

Staged members live under `$CAE_DATAVERSE_CACHE` (default
`~/.clio/cae_dataverse/web_zenodo.org_records_23168228_files_<date>.zip`) and are
reused by a later run. To only stage without a runtime:

```bash
cae_dataverse_tool list  "https://zenodo.org/records/23168228/files/20231231.zip?download=1" -i "*.zip/*"
cae_dataverse_tool stage "https://zenodo.org/records/23168228/files/20231231.zip?download=1" /tmp/hc -i "*.zip/*.h5"
```
