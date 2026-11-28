Plan (Stand: Modellvergleich vor XAI)

 1. Modelle zum Laufen bringen, gemeinsame Testgrundlage            [erledigt: run_benchmark.py, gleiche Fälle/Splits]
 2. Ohne Fine-Tuning vergleichen (eingefroren + Klassifikationsschicht) [Code fertig, Lauf auf dem Cluster offen]
 3. Fine-Tuning, Zeit je Durchlauf messen                            [Code fertig, Lauf auf dem Cluster offen]
 4. Konsistenter Vergleich: Güte, Inferenz- und Trainingszeit         [analyze_results.py, Abbildungen, LaTeX]
 5. XAI / Erklärbarkeit                                               [vorbereitet: run_xai.py, Lauf nach dem Benchmark]

 Auf dem Cluster:
  - TAG=probe PRESET=smoke bash scripts/cluster_run.sh  (prüft echte Timestral/TTM-Gewichte)
  - TAG=final PRESET=full  bash scripts/cluster_run.sh
  - lokal: python analyze_results.py --archive final_ergebnisse.zip

Recherche Literatur: XAI auf RNN, Timeseries, Ensemble-Modellen
 - SHAP, LIME? (Repositories: xai_technique_repositories.md)   [SHAP: Kernel SHAP je Merkmal/Zeitblock in run_xai.py]

 Evaluierungsmaß für Korridor-'weite' bei Ensemble-Modellen (Varianz?)

 Code:
  - Preprocessing der Daten                     [erledigt: precipitation_v2 / classification_v1]
  - RNN / LSTM                                  [LSTM als Referenz im Benchmark]
  - Ensemble-Modell (variierte Architektur der einzelnen Modelle?)

  - Visualisierung der Kenngrößen (kommt auf die Metriken an)   [benchmark/analysis.py]
     - Feature-Importance                                        [benchmark/xai_report.py: Okklusion, Permutation, IG]
