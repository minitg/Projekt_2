# Niederschlagsklassen mit Zeitreihen-Foundation-Modellen

Vergleich von **TiViT**, **Timestral** und **Tiny Time Mixers (TTM)** für die Klassifikation des Niederschlags
eines zukünftigen Dreistundenblocks an der DWD-Station 04104 Regensburg: **0 = 0 mm**, **1 = >0 bis <3 mm**,
**2 = ≥3 mm** (Projektklassen, keine amtlichen Warnstufen). Jedes Modell wird zuerst **eingefroren** und dann
**fine-tuned** bewertet; gemessen werden Güte, Inferenzzeit und Trainingszeit. Anschließend werden die Modelle mit
XAI-Methoden erklärt (`run_xai.py`).

Ausführliche Schritt-für-Schritt-Anleitung, Erklärung der Ergebnisse und des Repository-Aufbaus:
**[ANLEITUNG.md](ANLEITUNG.md)**.

## Schnellstart

### 1. Lokal: Code hochladen

```powershell
git push
```

### 2. Cluster / GPU-Rechner: einmal einrichten, dann ein Befehl

```bash
git clone <repo-url> Projekt_2 && cd Projekt_2      # später nur: git pull
TAG=probe PRESET=smoke bash scripts/cluster_run.sh  # Probelauf (kleine Teilmenge, prüft die ganze Kette)
TAG=final PRESET=full  bash scripts/cluster_run.sh  # eigentlicher Lauf, in tmux/screen oder mit nohup starten
```

`cluster_run.sh` richtet beim ersten Mal die Umgebung ein (`scripts/setup_gpu_env.sh`: venv, CUDA-torch, Pakete,
`git lfs pull`), prüft alle Modelle mit einem Vorwärts- und Rückwärtsdurchlauf, rechnet alles, schreibt Report und
Abbildungen und packt am Ende `outputs/benchmark/<TAG>_ergebnisse.zip` (ohne Modellgewichte).

- **SLURM-Cluster:** einmal auf dem Login-Knoten `bash scripts/setup_gpu_env.sh`, dann
  `TAG=final PRESET=full sbatch scripts/slurm_benchmark.sbatch` (Partition/Laufzeit im Skript anpassen).
- **Windows-GPU-Rechner:** `powershell -ExecutionPolicy Bypass -File scripts\cluster_run.ps1 -Tag final -Preset full`.
- **CUDA-Version:** `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126` vor dem ersten Aufruf setzen, falls der
  Treiber (`nvidia-smi`) kein CUDA 12.8 unterstützt.
- **Abbruch/Fortsetzen:** denselben Befehl mit demselben `TAG` erneut starten; fertige Teilläufe werden übersprungen.
  Alles steht zusätzlich in `outputs/benchmark/<TAG>/run.log`.

### 3. Lokal: Ergebnisse holen und auswerten

```powershell
scp user@cluster:Projekt_2/outputs/benchmark/final_ergebnisse.zip .
.\.venv\Scripts\python.exe analyze_results.py --archive final_ergebnisse.zip
```

Das entpackt nach `outputs/benchmark/final/` und erzeugt dort `analysis/` (Rohwahrscheinlichkeiten) und
`analysis_kalibriert/` (nach Temperatur-Skalierung) mit `befunde.md`, Tabellen (CSV, Markdown, LaTeX) und
Abbildungen. Interaktiv: [notebooks/benchmark_auswertung.ipynb](notebooks/benchmark_auswertung.ipynb).
Optionen: `--formats png pdf`, `--dpi 220`, `--n-boot 5000` (genauere Intervalle).

## Presets

| Preset | Modelle | Horizonte | Fine-Tuning | Zweck |
|---|---|---|---|---|
| `smoke` | Kernmodelle | 3 h | 1 Lernrate, Seed 0, 2 Epochen, 120 Fälle je Split | Technischer Test, keine Ergebnisse |
| `standard` | Kernmodelle | 3 h | 1 Lernrate, Seed 0 | Erster vollständiger Lauf |
| `full` | Kernmodelle + Timestral-209M | 3, 6, 12, 24 h | Lernraten ×0,3/×1/×3, Seeds 0–2 | Ergebnisse für die Arbeit |

Kernmodelle: `tivit`, `timestral` (5M), `ttm`, `ttm_all`, `lstm`, `hgb`, `baselines`. Weitere: `timestral_28m`,
`timestral_209m`. Alles lässt sich überschreiben, z. B. `--models tivit ttm --horizons 3 6 --seeds 0 1`.

**Protokoll festhalten:** Den `full`-Lauf mit unveränderten Einstellungen starten und die Evaluation 2024 erst danach
ansehen. Auswahl (Regularisierung, Lernrate, Abbruch, Temperatur) erfolgt ausschließlich auf Validation 2022–2023.
`config.json` und `environment.json` jedes Laufs dokumentieren Argumente, Hardware, Paketversionen und Commit.

## Modelle und Protokoll

| Modell | Eingabe je Fall | Merkmal für die Klassifikation | Stufen |
|---|---|---|---|
| TiViT (CLIP ViT-B/32, Layer 6) | 48 h × 20 Merkmale, je Kanal ein Bild | 20 × 768 Embeddings, L2-normalisiert | eingefroren, fine-tuned |
| Timestral-5M (/28M/209M) | Regenhistorie [mm] + 15 Kovariaten + Kalender der Zielstunden | 9 Quantile × 3 Zielstunden | eingefroren, fine-tuned |
| TTM (`52-16-ft-r2.1`) | 6 physikalische Kanäle (Regen fehlend maskiert) | Punktprognose 3 Zielstunden × 6 | eingefroren, fine-tuned |
| TTM (20 Kanäle) | dieselben 48 h × 20 Merkmale wie TiViT/LSTM/HGB | Punktprognose 3 Zielstunden × 20 | eingefroren, fine-tuned |
| LSTM (2 × 64) | 48 h × 20 Merkmale | direkt Klassen | von Grund auf trainiert |
| Gradient Boosting | 48 h × 20 Merkmale (flach) | direkt Klassen | von Grund auf trainiert |
| Markov-Kette, saisonale Klimatologie, Klimatologie | letzter Regenblock bzw. Monat × Stunde bzw. Trainingshäufigkeit | Zähltabellen | Referenz |

- **eingefroren:** Backbone fest, nur eine lineare Klassifikationsschicht (multinomiale logistische Regression,
  Regularisierung per Validation-Brier).
- **fine-tuned (LP-FT):** Backbone und Schicht gemeinsam mit Cross-Entropy, Start bei der eingefrorenen Schicht,
  AdamW mit Warm-up und Cosine-Abfall, Early Stopping auf Validation-Brier. Epoche 0 ist die eingefrorene Variante;
  schlägt keine Epoche sie, bleibt sie erhalten (`best_epoch = 0`). Die Normalisierung der Schicht ist dabei eine
  BatchNorm, die nach jeder Epoche auf Trainingsfällen neu kalibriert wird; ohne sie verstärkten sich kleine
  Verschiebungen der TiViT-Merkmale zu extremen Wahrscheinlichkeiten.
- **Kalibrierung:** Zusätzlich werden alle Modelle mit einer auf Validation gefitteten Temperatur nachkalibriert
  (`analysis_kalibriert/`). Damit vergleicht man Trennschärfe ohne Vorteil für zufällig gut kalibrierte Modelle.
- **TTM-Variante:** Statt des kurzen Checkpoints lässt sich mit `--ttm-revision main` das stündlich trainierte
  `512-96-r2` testen (48 h werden links aufgefüllt und maskiert); dafür einen eigenen `TAG` verwenden.

## Was gemessen wird

- **Güte (alle Modelle auf denselben Fällen):** Multiklassen-Brier (Hauptmetrik), Brier-Skill gegen Klimatologie,
  RPS (berücksichtigt 0 < 1 < 2), Log-Loss, Macro-F1, Balanced Accuracy, AUC/AP nass, AP Klasse 2, Kalibrierungsfehler.
  95%-Intervalle per Block-Bootstrap über UTC-Tage, Modellpaare per gepaartem Bootstrap (`paired_comparisons.csv`).
  Klasse 2 hat in der Evaluation nur rund 85 Fälle: Brier und RPS sind belastbarer als Recall/F1 dieser Klasse.
- **Inferenzzeit:** Latenz pro Einzelfall (p50/p95) und Durchsatz im Batch, `Array → GPU → Modell → Schicht →
  Softmax → CPU`, mit CUDA-Synchronisation, ohne Warm-up und Modellladen (`load_seconds` separat).
- **Trainingszeit je Durchlauf:** Fine-Tuning (nur Training und inklusive Validierung), Sekunden je Epoche, Zeit bis
  zur besten Epoche, Trainingszeit von LSTM/HGB, Feature- und Schicht-Zeit der eingefrorenen Stufe,
  GPU-Spitzenspeicher für Training und Inferenz, Parameterzahlen.

## Ergebnisordner `outputs/benchmark/<TAG>/`

```text
config.json, environment.json, run.log, runs.jsonl, errors.log
h03/<modell>/frozen/                 scores.csv, predictions.parquet, probe.npz, run.json
h03/<modell>/finetuned/lr*_seed*/    zusätzlich history.csv (je Epoche), checkpoint.safetensors
h03/lstm/supervised/seed*/           history.csv, checkpoint.safetensors
h03/hgb/supervised/, h03/markov/reference/, h03/saisonal/reference/
report/                              summary*.md/csv, paired_comparisons*.csv, results_long.csv, finetune_runs.csv
analysis/, analysis_kalibriert/      befunde.md, tabellen/*.{csv,md,tex}, abbildungen/*.png
```

Abbildungen: 01 Übersicht mit Intervallen, 02 ROC/PR, 03 Kalibrierung, 04 Konfusion, 05 Klassen, 06 Jahresgang,
07 Fine-Tuning-Gewinn, 08 Güte gegen Zeit (Pareto), 09 Lernkurven, 10 Zeitaufwand, 11 Horizonte.

## Erklärbarkeit (XAI)

Auf dem Cluster nach dem Benchmark (dort liegen die feinabgestimmten Gewichte): `.venv/bin/python run_xai.py --tag final
--device cuda` oder gleich `XAI=1 TAG=final PRESET=full bash scripts/cluster_run.sh`. Alle Modelle werden auf
denselben 48 h × 20 Merkmalen erklärt: Okklusion, Permutation und Kernel SHAP (je Merkmal und je Zeitblock) für alle
Modelle, Integrated Gradients für TTM und LSTM (mit Vollständigkeitsprüfung). Ergebnisse in `<TAG>/xai/` (Abbildungen
`xai_01` bis `xai_07`); `analyze_results.py` baut sie lokal mit. Details: [ANLEITUNG.md](ANLEITUNG.md), Abschnitt 10.

## Daten

`run_benchmark.py` baut den Datensatz bei Bedarf selbst; manuell:

```bash
python build_precipitation_dataset.py                 # data/processed/precipitation_v2/
python build_precipitation_classification_dataset.py  # data/processed/precipitation_classification_v1/
```

- Quelle: `data/processed/weather_clean_hourly.csv`. Der Build prüft sie gegen `data/provenance/dwd_04104/audit.json`
  (UTC und SHA-256 der Datei; deshalb erzwingt `.gitattributes` LF-Zeilenenden). Original-Metadaten, Qualitätsflags
  und Intervallvergleiche liegen daneben; das Audit ist mit `audit_dwd_metadata.py` reproduzierbar.
- 48 Stunden Historie mit 20 Merkmalen je Stunde (6 physikalische Größen, 6 Fehlend-Flags, 4 Übertragen-Flags,
  4 Kalendermerkmale). Kontinuierliche Größen werden höchstens 3 h fortgeschrieben, Regen und Sonne nie.
  Mediane und Skalierung stammen nur aus Trainingsdaten.
- Primärzeitraum ab 2018 (erstes volles Jahr nach Einbau des Regenmessers rain[e]H3 am 2017-11-14).
- Ausgabezeitpunkte im 3-Stunden-Raster (23:50, 02:50, ... UTC); der letzte Regenwert gilt als eine Stunde vor
  Ausgabe verfügbar (hypothetisches Szenario, kein Echtzeit-Feed). Zielblöcke enden 3, 6, 12 oder 24 h nach Ausgabe.
- Alle drei Zielstunden müssen beobachtet, plausibel und mit DWD-Qualitätscode 3 oder 10 versehen sein.
- Training vor 2022, Validation 2022–2023, retrospektive Evaluation 2024 (bereits einmal angesehen, kein
  unberührter Test). Für Ortszeit `tz_convert("Europe/Berlin")` verwenden, nie einen festen Versatz.

## Projektstruktur

```text
run_benchmark.py, analyze_results.py   Benchmark starten bzw. auswerten
benchmark/                             data, adapters, heads, stages, report, analysis, common
scripts/                               setup_gpu_env.*, cluster_run.*, slurm_benchmark.sbatch
classification_data.py, precipitation_data.py, build_*.py, audit_dwd_metadata.py   Datensatz
evaluate_precipitation_baselines.py    Zähl-Baselines (auch im Benchmark genutzt)
models/clip-vit-base-patch32/          CLIP-Gewichte (Git LFS, mit Herkunftsnachweis)
tests/                                 python -m unittest discover -s tests -v (ohne GPU und ohne Gewichte)
```

Tests laufen bei jedem Push per GitHub Actions (`.github/workflows/tests.yml`).

## Altbestand

- **Temperatur-LSTM** (erstes Beispiel, Tageswerte): `build_weather_dataset.py`, `weather_dataloader.py`,
  `train_weather_rnn.py`, `models/weather_lstm.py`, `notebooks/lstm_training.ipynb`, Pakete in `requirements.txt`.
- **Einzelmodell-Auswertungen** vor der Pipeline: `notebooks/precipitation_tivit.ipynb` mit `tivit_classifier.run`
  (`requirements-tivit.txt`) und `train_foundation_classifiers.py` für Chronos-2/Timestral (`requirements-foundation.txt`).
- `data/final.parquet` stammt aus `data_preperation/dwd_pipeline.ipynb` und ist global imputiert; für die
  Niederschlagsklassifikation nicht verwenden.
