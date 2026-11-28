# Anleitung: Benchmark starten, auswerten und das Repository verstehen

Diese Anleitung beschreibt Schritt für Schritt, wie der Modellvergleich (TiViT, Timestral, Tiny Time Mixers und
Referenzmodelle) auf einem Cluster oder GPU-Rechner gestartet und anschließend lokal ausgewertet wird, und wie das
Repository aufgebaut ist. Die Kurzfassung steht in der [README](README.md).

---

## 1. Überblick

**Aufgabe:** Für einen Ausgabezeitpunkt wird vorhergesagt, wie viel Niederschlag im Dreistundenblock fällt, der
3, 6, 12 oder 24 Stunden später endet. Drei Klassen: **0 = 0 mm**, **1 = >0 bis <3 mm**, **2 = ≥3 mm**.
Jedes Modell sieht die letzten 48 Stunden der DWD-Station Regensburg (04104) und gibt drei Wahrscheinlichkeiten aus.

**Ablauf des Projekts:**

```text
lokal (Windows)                 Cluster / GPU-Rechner                      lokal
---------------                 ---------------------                      -----
git push        ──►  git pull ─► setup (einmal) ─► cluster_run.sh  ─►  <TAG>_ergebnisse.zip  ──►  analyze_results.py
                                                    check → frozen → finetune → report → pack
```

**Was verglichen wird:**

| Kürzel | Modell | Stufen |
|---|---|---|
| `tivit` | TiViT: Zeitreihen als Bilder in CLIP ViT-B/32 | eingefroren, fine-tuned |
| `timestral`, `timestral_28m`, `timestral_209m` | Timestral-Foundation-Modelle (5M/28M/209M Parameter) | eingefroren, fine-tuned |
| `ttm` | Tiny Time Mixers mit 6 physikalischen Kanälen | eingefroren, fine-tuned |
| `ttm_all` | Tiny Time Mixers mit denselben 20 Merkmalen wie TiViT/LSTM/HGB | eingefroren, fine-tuned |
| `lstm` | LSTM, von Grund auf trainiert | überwacht |
| `hgb` | Gradient Boosting auf den flachen 48 × 20 Merkmalen | überwacht |
| `baselines` | Markov-Kette (letzter Regenblock) und saisonale Klimatologie (Monat × Stunde) | Referenz |
| – | Klimatologie (Klassenhäufigkeiten im Training), automatisch im Report | Referenz |

---

## 2. Voraussetzungen

**Lokal (Windows):** Git mit Git LFS, Python 3.12 und die Projektumgebung `.venv` (für die Auswertung reichen die
Pakete aus `requirements-benchmark.txt` plus `torch` für CPU). Zum Pushen einmal
`git config --global credential.helper manager` setzen; beim ersten `git push` öffnet sich ein Browser-Login.

**Cluster / GPU-Rechner:**

- NVIDIA-GPU mit aktuellem Treiber (`nvidia-smi` muss funktionieren). Getestet ist die Pipeline auf CPU;
  ausgelegt ist sie für eine Karte wie die RTX 6000 Ada (48 GB).
- Python ≥ 3.10 (auf Clustern oft per `module load python/3.11` o. Ä.).
- Git, möglichst Git LFS. Ohne Git LFS lädt das Setup die CLIP-Gewichte direkt von Hugging Face und wandelt sie
  geprüft in Safetensors um (`scripts/download_clip_checkpoint.py`).
- Internetzugang zu `pypi.org`, `download.pytorch.org`, `github.com` und `huggingface.co` **während des Setups**.
  Der eigentliche Lauf kann danach ohne Internet laufen (`--local-files-only`).
- Freier Speicherplatz für Modellgewichte, Cache und Checkpoints. Das Programm warnt bei weniger als 30 GB.

---

## 3. Schritt für Schritt

### 3.1 Lokal: Stand hochladen

```powershell
git status              # nichts Unerwartetes offen?
git push
```

### 3.2 Cluster: Repository holen

```bash
git clone <repo-url> Projekt_2
cd Projekt_2
# später reicht:
git pull
```

### 3.3 Cluster: Umgebung einmalig einrichten

```bash
bash scripts/setup_gpu_env.sh
```

Das Skript

1. prüft die Python-Version (anderes Python: `PYTHON=python3.11 bash scripts/setup_gpu_env.sh`),
2. legt `.venv/` an und installiert torch mit CUDA, die Pakete aus `requirements-benchmark.txt` und
   `granite-tsfm` (TTM) ohne seine veralteten Abhängigkeitsgrenzen,
3. holt die CLIP-Gewichte (Git LFS oder Download mit Prüfsumme),
4. lädt alle Modellgewichte des Presets `full` vorab nach `.cache/foundation_models/` (`--stages download`),
5. baut den Datensatz (`--stages data`) und
6. zeigt an, ob torch die GPU sieht.

Passt die CUDA-Version des torch-Wheels nicht zum Treiber, vorher die Variante setzen, z. B.
`TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash scripts/setup_gpu_env.sh`.

Auf einem **SLURM-Cluster** das Setup auf dem Login-Knoten ausführen: Rechenknoten haben oft kein Internet.

### 3.4 Cluster: Probelauf

```bash
TAG=probe PRESET=smoke bash scripts/cluster_run.sh
```

Der Probelauf nutzt 120 Fälle je Split, 2 Fine-Tuning-Epochen und nur Horizont 3 h. Er prüft die ganze Kette:

- **check:** Jedes Foundation-Modell wird geladen und rechnet einen echten Vorwärts- und Rückwärtsdurchlauf.
  Schlägt das fehl, bricht der Lauf sofort mit einer Meldung pro Modell ab.
- **frozen / finetune:** alle Stufen in klein,
- **report / pack:** Auswertung und `outputs/benchmark/probe_ergebnisse.zip`.

Die Zahlen eines Probelaufs sind **keine Ergebnisse** (Teilmenge); die Befunde weisen darauf hin. Aus
`outputs/benchmark/probe/run.log` lässt sich ablesen, wie lange eine Epoche je Modell dauert.

### 3.5 Cluster: eigentlicher Lauf

Direkt per SSH, gegen Verbindungsabbrüche in `tmux` oder `screen`:

```bash
tmux new -s benchmark
TAG=final PRESET=full bash scripts/cluster_run.sh
# abkoppeln: Strg+B, dann D      wieder verbinden: tmux attach -t benchmark
```

oder mit `nohup`:

```bash
TAG=final PRESET=full nohup bash scripts/cluster_run.sh > final.out 2>&1 &
```

oder als **SLURM-Job** (Partition, Speicher und Zeitlimit oben in `scripts/slurm_benchmark.sbatch` anpassen):

```bash
TAG=final PRESET=full sbatch scripts/slurm_benchmark.sbatch
squeue -u $USER                 # Status
tail -f slurm-<jobid>.out       # Ausgabe
```

**Fortschritt verfolgen:** `tail -f outputs/benchmark/final/run.log` (enthält alles, was auch auf der Konsole
steht). `outputs/benchmark/final/runs.jsonl` bekommt pro fertigem Teillauf eine Zeile.

**Abbruch und Fortsetzen:** Denselben Befehl mit demselben `TAG` erneut starten. Fertige Teilläufe (erkennbar an
`run.json` mit `"status": "complete"`) werden übersprungen. Das gilt auch, wenn ein SLURM-Job am Zeitlimit endet:
einfach erneut einreichen. Fehler einzelner Modelle stehen in `errors.log`; die übrigen Modelle laufen weiter.

**Windows-GPU-Rechner** statt Linux:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_env.ps1
powershell -ExecutionPolicy Bypass -File scripts\cluster_run.ps1 -Tag probe -Preset smoke
powershell -ExecutionPolicy Bypass -File scripts\cluster_run.ps1 -Tag final -Preset full
```

### 3.6 Ergebnisse herunterladen

Am Ende liegt `outputs/benchmark/final_ergebnisse.zip` vor: alle Vorhersagen, Kennzahlen, Lernkurven, Logs,
Hardware- und Versionsangaben, aber **keine** Modellgewichte.

```powershell
scp user@cluster:Projekt_2/outputs/benchmark/final_ergebnisse.zip .
```

Die feinabgestimmten Gewichte (`checkpoint.safetensors`) bleiben auf dem Cluster. Sie werden erst für den
XAI-Schritt gebraucht; deshalb läuft dieser ebenfalls auf dem Cluster (Abschnitt 10).

### 3.7 Lokal auswerten

```powershell
.\.venv\Scripts\python.exe analyze_results.py --archive final_ergebnisse.zip
```

Das entpackt nach `outputs/benchmark/final/` und schreibt:

- `analysis/befunde.md`: automatisch formulierte Kernaussagen mit Signifikanzangaben,
- `analysis/tabellen/`: Ergebnisse, Laufzeit, Klassen, Rangfolge, Jahresgang, Fine-Tuning-Gewinn als CSV,
  Markdown und LaTeX (`\input{...}` in die Arbeit, bester Wert fett),
- `analysis/abbildungen/`: alle Grafiken (siehe Abschnitt 6),
- dasselbe nach Temperatur-Kalibrierung in `analysis_kalibriert/`,
- `report/`: maschinenlesbare Gesamttabellen.

Nützliche Optionen: `--formats png pdf` (Vektorgrafiken für LaTeX), `--dpi 220`, `--n-boot 5000` (genauere
Intervalle), `--no-calibration`. Interaktiv geht es mit `notebooks/benchmark_auswertung.ipynb`.

---

## 4. Presets und Optionen

| Preset | Modelle | Horizonte | Fälle | Fine-Tuning | Seeds |
|---|---|---|---|---|---|
| `smoke` | Kernmodelle | 3 h | 120 je Split | 1 Lernrate, max. 2 Epochen | 0 |
| `standard` | Kernmodelle | 3 h | alle | 1 Lernrate, Modellstandard | 0 |
| `full` | Kernmodelle + `timestral_209m` | 3, 6, 12, 24 h | alle | Lernraten ×0,3 / ×1 / ×3 | 0, 1, 2 |

Kernmodelle: `tivit timestral ttm ttm_all lstm hgb baselines`.

Alle Argumente von `run_benchmark.py` lassen sich an `cluster_run.sh` anhängen:

| Option | Wirkung |
|---|---|
| `--models tivit ttm ...` | Modellauswahl statt Preset |
| `--horizons 3 6` | Horizonte statt Preset |
| `--seeds 0 1`, `--lr-multipliers 0.5 1` | Seeds bzw. Lernraten-Raster |
| `--ft-epochs N`, `--lstm-epochs N`, `--patience N` | Epochenobergrenzen, Early-Stopping-Geduld |
| `--stages ...` | `download check data frozen finetune report pack` einzeln oder kombiniert |
| `--batch-size N` | einheitliche Batchgröße statt Modellstandard |
| `--precision bf16` | nur TiViT in bfloat16 (schneller; Standard fp32) |
| `--max-cases N` | technische Teilmenge; nie mit Volläufen unter demselben `TAG` mischen (wird abgelehnt) |
| `--local-files-only` | keine Hub-Zugriffe, nur vorab geladene Gewichte |
| `--timestral-model <id oder ordner>`, `--ttm-model ...`, `--ttm-revision main` | andere Checkpoints |
| `--no-checkpoints`, `--keep-all-checkpoints` | keine bzw. alle Gewichte behalten (Standard: nur die gewählte Lernrate) |
| `--force` | fertige Teilläufe neu rechnen |
| `--fail-fast` | beim ersten Fehler aufhören |

Nur Report und Zip neu erzeugen: `python run_benchmark.py --tag final --stages report pack`.

**Protokoll:** Für die Arbeit den `full`-Lauf mit unveränderten Einstellungen starten und die Evaluation 2024 erst
danach ansehen. Alle Entscheidungen (Regularisierung, Lernrate, Abbruch, Temperatur) fallen auf Validation
2022–2023. `config.json` und `environment.json` halten Argumente, Hardware, alle Paketversionen und den Commit fest.

---

## 5. Wie die Pipeline arbeitet

### 5.1 Daten

`ensure_dataset` baut bei Bedarf zuerst `data/processed/precipitation_v2/` (`build_precipitation_dataset.py`) und
daraus `data/processed/precipitation_classification_v1/` (`build_precipitation_classification_dataset.py`).
Grundlage ist `data/processed/weather_clean_hourly.csv`; ihre Prüfsumme muss zu
`data/provenance/dwd_04104/audit.json` passen (daher LF-Zeilenenden per `.gitattributes`).

- 48 h Historie, 20 Merkmale je Stunde: 6 physikalische Größen (Temperatur, Feuchte, Niederschlag, Sonne, Wind,
  Druck), 6 Fehlend-Flags, 4 Übertragen-Flags, 4 Kalendermerkmale. Skalierung nur aus Trainingsdaten.
- Splits: Training bis 2021, Validation 2022–2023, Evaluation 2024.
- `benchmark/data.py` erzeugt daraus pro Horizont und Split alle Modell-Eingaben auf einmal: die skalierte Matrix
  (TiViT, LSTM, HGB, TTM-20), Regenhistorie mit Lücken und Kovariaten (Timestral), 6 physikalische Kanäle (TTM).
  Teilmengen (`--max-cases`) sind gleichmäßig über die Zeit verteilt und für alle Modelle identisch.

### 5.2 Stufen

1. **download** (optional): Gewichte vorab laden.
2. **check:** jedes Foundation-Modell laden, einmal vorwärts und rückwärts rechnen.
3. **frozen** (ohne Fine-Tuning): Merkmale aller Splits mit eingefrorenem Backbone berechnen, dann eine
   multinomiale logistische Regression auf Training fitten; Regularisierung per Validation-Brier.
   In dieser Stufe laufen auch LSTM, Gradient Boosting und die Zähl-Baselines.
4. **finetune:** Backbone und Klassifikationsschicht gemeinsam trainieren (LP-FT: Start bei der Schicht aus
   Stufe 3), Cross-Entropy, AdamW, Warm-up mit Cosine-Abfall, Gradienten-Clipping, Early Stopping auf
   Validation-Brier. Epoche 0 = eingefrorene Variante; wird sie nie geschlagen, bleibt sie (`best_epoch = 0`).
   Die Normalisierung in der Schicht ist eine BatchNorm, die nach jeder Epoche auf Trainingsfällen neu
   kalibriert wird. Pro Lernrate und Seed entsteht ein eigener Teillauf; danach werden nur die Gewichte der auf
   Validation besten Lernrate behalten.
5. **report:** Tabellen, Statistik, Abbildungen, Befunde (roh und kalibriert).
6. **pack:** Zip ohne Gewichte.

### 5.3 Was gemessen wird

- **Güte:** Multiklassen-Brier (Hauptmetrik), Brier-Skill gegen Klimatologie, RPS, Log-Loss, Macro-F1, Balanced
  Accuracy, Accuracy, AUC und AP für „nass“, AUC und AP für Klasse 2, Precision/Recall/F1 je Klasse,
  Kalibrierungsfehler. Alle Modelle werden auf exakt denselben Fällen bewertet.
- **Unsicherheit:** 95%-Intervalle per Block-Bootstrap über Kalendertage (benachbarte Fälle sind abhängig),
  paarweise Differenzen mit gepaartem Bootstrap; bei mehreren Seeds wird über die Seeds gemittelt.
- **Inferenzzeit:** Latenz eines Einzelfalls (p50, p95) und Durchsatz im Batch, mit CUDA-Synchronisation und
  ohne Aufwärmphase; Modellladen separat.
- **Trainingszeit je Durchlauf:** Fine-Tuning (nur Training sowie inklusive Validierung), Sekunden pro Epoche, Zeit
  bis zur besten Epoche, Trainingszeit von LSTM und HGB, Merkmals- und Schichtzeit der eingefrorenen Stufe.
- **Ressourcen:** GPU-Spitzenspeicher für Training und Inferenz, Parameterzahlen, Hardware und Paketversionen.

---

## 6. Ergebnisse lesen

### 6.1 Ordner eines Laufs (`outputs/benchmark/<TAG>/`)

```text
config.json              Argumente des Laufs
environment.json         GPU, Treiber, CUDA, Python, alle Paketversionen, Commit
run.log                  komplette Konsolenausgabe
runs.jsonl               eine Zeile pro fertigem Teillauf
errors.log               Fehler einzelner Modelle (falls vorhanden)
h03/                     Horizont 3 h (h06, h12, h24 entsprechend)
  tivit/frozen/          run.json, scores.csv, predictions.parquet, probe.npz, *_confusion.csv
  tivit/finetuned/lr1e-05_seed0/   zusätzlich history.csv (je Epoche) und checkpoint.safetensors
  lstm/supervised/seed0/ history.csv, checkpoint.safetensors
  hgb/supervised/, markov/reference/, saisonal/reference/
report/                  summary.md/.csv, paired_comparisons.csv, results_long.csv, finetune_runs.csv,
                         *_kalibriert-Varianten
analysis/                befunde.md, tabellen/, abbildungen/
analysis_kalibriert/     dasselbe nach Temperatur-Skalierung
```

- `run.json`: alles zu einem Teillauf (Zeiten, Latenz, Speicher, Parameter, Trainingseinstellungen, Kennzahlen).
- `predictions.parquet`: je Fall `case_id`, Ausgabezeit, beobachtete Klasse und die drei Wahrscheinlichkeiten.
  Daraus lassen sich alle Kennzahlen jederzeit neu berechnen.
- `history.csv`: je Epoche Trainingsverlust, Validation-Kennzahlen, Zeiten und Speicher.

### 6.2 Abbildungen (`analysis/abbildungen/`)

| Datei | Inhalt |
|---|---|
| `01_uebersicht_hXX` | Brier, RPS, Macro-F1 je Modell mit 95%-Intervall, Klimatologie als Linie |
| `02_roc_pr_hXX` | ROC und Precision-Recall für „nass“ sowie Precision-Recall für Klasse 2 |
| `03_kalibrierung_hXX` | Zuverlässigkeitsdiagramme und Verteilung der Vorhersagen |
| `04_konfusion_hXX` | Konfusionsmatrizen |
| `05_klassen_hXX` | Recall, Precision, F1 je Klasse |
| `06_jahresgang_hXX` | Brier und Skill je Monat |
| `07_finetuning_gewinn_hXX` | Verbesserung durch Fine-Tuning mit Intervall und Fine-Tuning-Zeit |
| `08_guete_vs_zeit_hXX` | Güte gegen Inferenzzeit und gegen Trainingsaufwand, mit Pareto-Front |
| `09_lernkurven_hXX` | Validation-Brier je Epoche und je Trainingsminute |
| `10_zeitaufwand_hXX` | Aufwand bis zum fertigen Modell und Inferenzzeit |
| `11_horizonte` | Güte über die Horizonte |

### 6.3 Wie man die Zahlen liest

- **Brier** (0 = perfekt) ist die Hauptmetrik, weil er die Wahrscheinlichkeiten bewertet. **Brier-Skill > 0**
  heißt besser als die Klimatologie.
- Ein Unterschied gilt als belastbar, wenn sein 95%-Intervall in `paired_comparisons.csv` die 0 nicht enthält
  (`significant_95`). `befunde.md` formuliert das bereits aus.
- **Klasse 2** ist selten (rund 85 Fälle in der Evaluation bei 3 h). Recall und F1 dieser Klasse schwanken stark;
  Precision-Recall-Kurven und AP sind aussagekräftiger.
- **Roh oder kalibriert?** Roh zeigt das Modell, wie es ist. Kalibriert zeigt, wie gut es Fälle trennt, wenn die
  Wahrscheinlichkeiten nachträglich auf Validation angepasst werden. Beide Sichten gehören in die Arbeit.
- **Eingaben:** TiViT, TTM (20 Kanäle), LSTM und HGB sehen dieselben Merkmale; Timestral zusätzlich den Kalender der
  Zielstunden; TTM (6 Kanäle) weniger. Der Vergleich `ttm` gegen `ttm_all` zeigt den Effekt der Eingaben.
- Die Evaluation 2024 wurde schon vorher angesehen und ist kein unberührter Test; das gehört als Einschränkung in
  die Arbeit.

---

## 7. Aufbau des Repositories

```text
run_benchmark.py                 Einstieg auf dem Cluster: Stufen, Presets, Modellregister, Fortsetzen
run_xai.py                       Erklärungen für die Modelle eines Laufs berechnen (Abschnitt 10)
analyze_results.py               Einstieg lokal: Zip entpacken, Report und Abbildungen erzeugen (inkl. XAI, falls vorhanden)
benchmark/
  data.py                        Arrays je Horizont und Split für alle Modelle (SplitData)
  adapters.py                    Modelle hinter einer gemeinsamen Schnittstelle: TiViT, Timestral, TTM, LSTM
  heads.py                       Klassifikationsschicht: logistische Regression (Probe) und Torch-Variante für Fine-Tuning
  stages.py                      frozen, finetune, LSTM, Gradient Boosting, Zähl-Baselines, Latenzmessung
  report.py                      Läufe einsammeln, Lernrate wählen, Kalibrierung, Kennzahlen, Bootstrap, Tabellen
  analysis.py                    Abbildungen, LaTeX-/Markdown-Tabellen, befunde.md
  xai.py                         gemeinsamer Eingaberaum, Modelle laden, Integrated Gradients, Okklusion, Permutation
  xai_report.py                  XAI-Abbildungen und -Tabellen
  common.py                      Zeitmessung, Umgebung, Metriken, Bootstrap, Zip packen/entpacken
benchmark_timing.py              Uhr mit CUDA-Synchronisation
scripts/
  setup_gpu_env.sh / .ps1        Umgebung einrichten, Gewichte und Daten vorab laden
  cluster_run.sh / .ps1          ein Befehl für Setup (falls nötig), Lauf, Report, Zip
  slurm_benchmark.sbatch         SLURM-Job
  download_clip_checkpoint.py    CLIP-Gewichte ohne Git LFS (mit Prüfsumme, sicher konvertiert)
classification_data.py           Klassifikationsdatensatz: Fälle, Labels, Eingaben (ohne Labels in den Eingaben)
precipitation_data.py            Niederschlagsdatensatz v2: Bereinigung, Splits, Skalierung
build_precipitation_dataset.py, build_precipitation_classification_dataset.py   Datensätze bauen
audit_dwd_metadata.py            UTC- und Quellenprüfung gegen DWD-Originaldaten
evaluate_precipitation_baselines.py   Zähl-Baselines (vom Benchmark mitgenutzt)
foundation_classifiers.py        gemeinsame Konstanten/Prüfungen für Forecast-Eingaben (auch Altbestand)
tivit_classifier.py              TiViT-Bilderzeugung (`time_images`) und alte Einzelmodell-Variante
models/clip-vit-base-patch32/    CLIP-Gewichte (Git LFS) mit Herkunftsnachweis
data/processed/, data/provenance/   Quelldaten und Audit
notebooks/benchmark_auswertung.ipynb   interaktive Auswertung
tests/                           Unit-Tests (ohne GPU und ohne Gewichte; laufen bei jedem Push in GitHub Actions)
requirements-benchmark.txt       Pakete für Benchmark und Auswertung (torch separat)
```

**Altbestand** (für den Vergleich nicht nötig): Temperatur-LSTM (`build_weather_dataset.py`,
`weather_dataloader.py`, `train_weather_rnn.py`, `models/weather_lstm.py`, `notebooks/lstm_training.ipynb`),
`notebooks/precipitation_tivit.ipynb`, `train_foundation_classifiers.py` (Chronos-2), `data/final.parquet`.

---

## 8. Häufige Probleme

| Problem | Lösung |
|---|---|
| `check failed for [...]` | Meldung in `run.log` lesen. Häufig: Gewichte nicht geladen (`--stages download` auf einem Rechner mit Internet), falsche torch-CUDA-Variante, zu wenig GPU-Speicher. Modell notfalls mit `--models` weglassen. |
| `CUDA requested but not available` | `nvidia-smi` prüfen; torch mit passender `TORCH_INDEX_URL` neu installieren (`rm -rf .venv` und Setup erneut). |
| `model.safetensors is missing or a Git LFS pointer` | `git lfs pull` oder `.venv/bin/python scripts/download_clip_checkpoint.py`. |
| Hugging Face nicht erreichbar | Setup auf einem Rechner mit Internet ausführen und `.cache/foundation_models/` kopieren; dann `--local-files-only`. Alternativ Ordner direkt angeben: `--timestral-model <ordner>`. |
| `metadata audit does not verify ... source CSV` | CSV hat CRLF-Zeilenenden: `git rm --cached data/processed/weather_clean_hourly.csv && git checkout -- data/processed/weather_clean_hourly.csv`. |
| `tag ... was started with max_cases=...` | Teilmengen- und Volllauf nicht mischen: neuen `TAG` wählen. |
| Lauf bricht ab (Zeitlimit, SSH, Strom) | Denselben Befehl mit demselben `TAG` erneut starten. |
| Speicher knapp | `--no-checkpoints` oder Checkpoints anderer Läufe löschen; Ergebnisse brauchen sie nicht. |
| GPU-Speicher reicht nicht | `--batch-size` kleiner wählen, für TiViT zusätzlich `--precision bf16`. |
| Fine-Tuning bringt nichts (`best_epoch = 0`) | Kein Fehler: keine Epoche war auf Validation besser als die eingefrorene Variante. Im `full`-Preset werden drei Lernraten probiert. |

---

## 9. Erweitern

**Neues Modell:** In `benchmark/adapters.py` eine Klasse von `Adapter` ableiten mit `modules()` (die Torch-Module),
`make_batch(split, idx)` (Eingaben für die Fälle `idx` aus `SplitData`) und `encode(batch)` (Merkmalsvektor je
Fall). Danach in `run_benchmark.py` den Namen in `FOUNDATION` eintragen und in `build_adapter` erzeugen; Farbe und
Anzeigename in `benchmark/analysis.py` (`NAMES`, `COLORS`, `MODEL_ORDER`) ergänzen. Eingefrorene Stufe,
Fine-Tuning, Zeitmessung, Report und Abbildungen funktionieren dann ohne weitere Änderungen.

**Neue XAI-Methode:** In `benchmark/xai.py` eine Funktion schreiben, die ein `ExplainableModel` (`forward(x, idx)`
liefert Wahrscheinlichkeiten für Eingaben `x` der Form Fälle × 48 × 20) und die Fälle bekommt, und sie in
`run_xai.py` (`METHODS`, `explain`) aufrufen. Feinabgestimmte Gewichte stellt `load_explainable` über
`benchmark.stages.load_finetuned` wieder her.

**Tests:** `python -m unittest discover -s tests -v`. Sie nutzen winzige Zufallsmodelle und synthetische Fälle,
brauchen also weder GPU noch Gewichte, und laufen bei jedem Push automatisch.

---

## 10. Erklärbarkeit (XAI)

### 10.1 Starten

Nach dem Benchmark auf dem Cluster, im selben Repository und mit demselben `TAG` (die feinabgestimmten Gewichte
liegen nur dort):

```bash
.venv/bin/python run_xai.py --tag final --device cuda
```

oder gleich zusammen mit dem Benchmark:

```bash
XAI=1 TAG=final PRESET=full bash scripts/cluster_run.sh
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\cluster_run.ps1 -Tag final -Preset full -Xai
```

Danach wird das Zip neu gepackt (`final_ergebnisse.zip` enthält dann den Ordner `xai/`). Lokal wie gewohnt
`analyze_results.py --archive final_ergebnisse.zip`; die XAI-Abbildungen werden mit erzeugt. Fertige Modelle
werden beim erneuten Start übersprungen (`--force` rechnet neu). Probelauf: `--horizons 3 --cases-per-class 5`.

| Option | Wirkung |
|---|---|
| `--models tivit lstm ...`, `--model-stages frozen finetuned supervised` | Auswahl (Standard: alles im Lauf) |
| `--horizons 3 6` | Horizonte (Standard: alle des Laufs) |
| `--methods ig occlusion permutation shap` | Methoden |
| `--targets wet class2` | erklärte Größe: P(nass) = P(Klasse 1) + P(Klasse 2), P(Klasse 2); auch `class1`, `class0` |
| `--cases-per-class 40` | Evaluationsfälle je Klasse für lokale Erklärungen (geschichtet, gleich für alle Modelle) |
| `--ig-steps 32`, `--ig-references 8` | Stützstellen und Referenzeingaben für Integrated Gradients |
| `--window 6` | Fensterbreite der Okklusion und Zeitblöcke von SHAP in Stunden |
| `--shap-samples 256` | Koalitionen je Fall für SHAP auf Merkmalsebene (Zeitblöcke werden exakt berechnet) |
| `--perm-cases 1000`, `--perm-repeats 3` | Fälle und Wiederholungen der Permutation |
| `--stages report` | nur Abbildungen und Tabellen neu erzeugen |

Lokal ohne Cluster gehen eingefrorene Modelle, LSTM und Gradient Boosting, sofern die vortrainierten Gewichte
vorhanden sind (TiViT auf der CPU: rund 15 Minuten für 6 Fälle; für echte Läufe die GPU nutzen).

### 10.2 Gemeinsamer Eingaberaum

Alle Modelle werden als Funktion `f(x) → Wahrscheinlichkeiten` auf **derselben** Eingabe erklärt: der skalierten
Matrix aus 48 Stunden × 20 Merkmalen. TiViT, LSTM, Gradient Boosting und TTM-20 lesen sie direkt; für Timestral
und TTM (6 Kanäle) baut `FeatureCodec` die Modelleingaben daraus neu auf (Rückskalierung, Regenlücken aus dem
Fehlend-Flag). Ein Test prüft auf den echten Daten, dass dabei exakt die Benchmark-Eingaben entstehen. Dadurch
liegen alle Attributionen auf demselben Raster (Stunde × Merkmal) und sind zwischen Modellen vergleichbar.

### 10.3 Methoden

| Methode | Modelle | Was sie zeigt |
|---|---|---|
| **Integrated Gradients** | TTM, TTM-20, LSTM | Beitrag jeder Stunde und jedes Merkmals zur Vorhersage eines Falls, relativ zu 8 über den Trainingszeitraum verteilten Referenzeingaben |
| **Okklusion** | alle | Änderung der Vorhersage, wenn ein Merkmal in einem 6-h-Fenster durch seinen Trainingsmittelwert ersetzt wird |
| **Permutation** | alle | Anstieg des Brier-Scores auf der Evaluation, wenn ein Merkmal (bzw. ein Zeitblock) zwischen Fällen vertauscht wird |
| **Kernel SHAP** | alle | Shapley-Werte je Merkmal (über alle Stunden) und je 6-h-Zeitblock (über alle Merkmale), wie TimeSHAP; fehlende Spieler bekommen den Trainingsmittelwert. Die Werte summieren sich exakt zu f(x) − f(Mittelwert) |

Integrated Gradients wird für jeden Fall auf **Vollständigkeit** geprüft: Die Summe der Attributionen muss die
Änderung der Ausgabe gegenüber der Referenz erklären. Fällt ein Modell durch (Fehler > 10 % der Änderung), steht
im Log eine Warnung, `IG vollständig` ist in `xai_aufwand_und_pruefung.csv` falsch, und die Abbildungen nutzen für
dieses Modell Okklusion.

**TiViT und Timestral nur mit Okklusion, Permutation und SHAP:** Beide normieren jede Eingabereihe intern. TiViT skaliert
jedes Kanalbild per Median/IQR und Min-Max (mit eps 1e-5): Auf dem Weg von einer Referenz mit flachem Kanal (z. B.
kein Regen) springt das Bild schon bei einem Anteil von 1e-6, was keine Integration auflöst (gemessen: Fehler so
groß wie die Ausgabeänderung). Timestral berechnet seine Normierung ohne Gradienten, sodass Eingabegradienten
nicht zum Modell passen. Für den Modellvergleich sind deshalb Okklusion, Permutation und SHAP die gemeinsame Basis.

SHAP ist eine eigene, kleine Implementierung (`benchmark/xai.py`, `kernel_shap`) statt des Pakets `timeshap`, das
alte Paketversionen voraussetzt. Bei 8 Zeitblöcken werden alle 254 Koalitionen ausgewertet (exakte Shapley-Werte),
bei 20 Merkmalen 256 gezogene Koalitionen in Komplement-Paaren. Aufwand: rund 510 Modellauswertungen je Fall.

### 10.4 Ergebnisse (`<TAG>/xai/`)

```text
h03/<modell>__<stufe>/   explanations.npz (Fälle, Eingaben, Wahrscheinlichkeiten, Attributionen), permutation.csv, run.json
abbildungen/             xai_01 … xai_07
tabellen/                merkmale_*, permutation_*, uebereinstimmung_*, shap_*, xai_aufwand_und_pruefung.csv
```

| Datei | Inhalt |
|---|---|
| `xai_01_merkmale_<ziel>_hXX` | Anteil jedes Merkmals an der Gesamtattribution je Modell (IG und Okklusion) |
| `xai_02_zeitprofil_<ziel>_hXX` | Wie weit zurück schaut das Modell? Attribution je Stunde vor der Vorhersage |
| `xai_03_heatmaps_<ziel>_hXX` | Mittlere \|Attribution\| nach Stunde und Merkmal, ein Feld je Modell |
| `xai_04_permutation_hXX` | Globale Wichtigkeit je Merkmal und je Zeitblock (Brier-Anstieg mit Streuung) |
| `xai_05_uebereinstimmung_<ziel>_hXX` | Rangkorrelation (Spearman) der Merkmalswichtigkeit zwischen Modellen |
| `xai_06_beispiel_<ziel>_hXX_<fall>` | Einzelfälle: beobachteter Regen und vorzeichenbehaftete Attribution je Modell |
| `xai_07_shap_<ziel>_hXX` | Kernel SHAP: Anteil je Merkmal und je Zeitblock, alle Modelle |

`xai_aufwand_und_pruefung.csv` enthält die Rechenzeit je Methode und die Vollständigkeitsprüfung. `run.json` hält
alle Einstellungen fest (Referenzen, Fenster, Fälle, Quelle der Gewichte).
