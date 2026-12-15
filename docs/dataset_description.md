# CIC-IDS2017 Dataset Description

## 1. Dataset Source and Official URL

- **Dataset Name:** CIC-IDS2017 (Intrusion Detection Evaluation Dataset)
- **Source:** Canadian Institute for Cybersecurity (CIC), University of New Brunswick
- **Official URL:** https://www.unb.ca/cic/datasets/ids-2017.html
- **Local Directory:** `data/raw/CIC-IDS2017/` (excluded from Git)

## 2. Dataset File Inventory

All 8 CSV files were discovered directly inside `data/raw/CIC-IDS2017/` with no nested directories or unexpected file formats.

| Filename | Size (Bytes) | Size (MB) | Rows | Columns |
|---|---:|---:|---:|---:|
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 77,123,859 | 73.55 | 225,745 | 79 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 76,906,168 | 73.34 | 286,467 | 79 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 58,316,725 | 55.62 | 191,033 | 79 |
| `Monday-WorkingHours.pcap_ISCX.csv` | 176,927,918 | 168.73 | 529,918 | 79 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 83,102,436 | 79.25 | 288,602 | 79 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 52,023,263 | 49.61 | 170,366 | 79 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 135,078,995 | 128.82 | 445,909 | 79 |
| `Wednesday-workingHours.pcap_ISCX.csv` | 225,166,395 | 214.74 | 692,703 | 79 |
| **Total** | **884,645,760** | **843.66** | **2,830,743** | **79** |

## 3. Observed Columns and Schemas

- **Schema Consistency:** All 8 CSV files share an identical **79-column** schema after stripping leading/trailing whitespace from column headers.
- **Formatting Note:** Raw CSV headers contain leading/trailing whitespace (e.g., `" Label"`, `" Flow Duration"`), which `src/data_loader.py` strips in memory without modifying source files.
- **Target Column:** `Label`

## 4. Observed Target Labels & Class Distribution

Across all **2,830,743** rows, **15** distinct target labels were observed:

| Label | Count | Percentage (%) |
|---|---:|---:|
| `BENIGN` | 2,273,097 | 80.3004% |
| `DoS Hulk` | 231,073 | 8.1630% |
| `PortScan` | 158,930 | 5.6144% |
| `DDoS` | 128,027 | 4.5227% |
| `DoS GoldenEye` | 10,293 | 0.3636% |
| `FTP-Patator` | 7,938 | 0.2804% |
| `SSH-Patator` | 5,897 | 0.2083% |
| `DoS slowloris` | 5,796 | 0.2048% |
| `DoS Slowhttptest` | 5,499 | 0.1943% |
| `Bot` | 1,966 | 0.0695% |
| `Web Attack  Brute Force` | 1,507 | 0.0532% |
| `Web Attack  XSS` | 652 | 0.0230% |
| `Infiltration` | 36 | 0.0013% |
| `Web Attack  Sql Injection` | 21 | 0.0007% |
| `Heartbleed` | 11 | 0.0004% |

*(Note: The `` character in the three `Web Attack` labels reflects non-UTF-8 byte encoding in the original CSVs.)*

## 5. Missing-Value and Infinite-Value Findings

- **Total Missing (`NaN`) Values:** 1,358
- **Total Infinite (`inf` / `-inf`) Values:** 4,376
- These occur in `Flow Bytes/s` and `Flow Packets/s` and will require explicit handling during Phase 3 preprocessing.

## 6. Duplicate Analysis Methodology and Findings

- **Methodology:** Per-file duplicate analysis was performed using deterministic sampling (`n=100,000`, `random_state=42`) per file to keep memory usage bounded on ordinary hardware. This measures within-sample duplicates rather than a verified global cross-file duplicate count.
- **Findings:** Duplicate rows were observed in every file's sample; full deduplication strategy will be addressed in Phase 3.

## 7. Dataset Limitations

- **Severe Class Imbalance:** `BENIGN` represents 80.30% of all flows, whereas `Heartbleed` (11), `Web Attack  Sql Injection` (21), and `Infiltration` (36) have very few samples.
- **Data Quality:** Presence of `NaN` and `inf`/`-inf` values, duplicate flows, and non-UTF-8 characters in `Web Attack` labels.
- **Generalization:** Captured in a controlled testbed environment; models trained on CIC-IDS2017 may not generalize directly to arbitrary production networks without domain adaptation.

## 8. Ethical and Responsible-Use Considerations

- This dataset is used strictly for **defensive cybersecurity research, education, and threat detection prototyping**.
- No offensive exploitation or unauthorized network scanning is performed.
- Original raw dataset files remain unmodified and excluded from version control.
