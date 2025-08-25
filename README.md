# Edge-AI Parkplatzerkennung

Ein KI-basiertes Bilderkennungssystem zur **Erkennung belegter Parkplätze** optimiert für Edge-Devices (Laptop/Mobile).

## Projektübersicht

Dieses Projekt implementiert ein lokales Edge-AI-System zur Parkplatzerkennung im Kontext von Smart Cities. Das System verarbeitet Bilddaten direkt auf dem Edge-Device, um Datenschutz zu stärken und Übertragungslatenzen zu reduzieren.

## Hardware-Anforderungen

**Zielplattform:**
- CPU: AMD Ryzen 5 3600X (6 Kerne/12 Threads, 3.8 GHz)
- RAM: 16 GB
- GPU: NVIDIA RTX 3060 Ti (optional für Training)
- OS: Windows 10

**Performance-Ziele:**
- Latenz: <50ms pro Frame
- Genauigkeit: F1 ≥ 0.92
- Modellgröße: ≤ 20 MB
- CPU-Auslastung: <70% für Dauerbetrieb

## Projektstruktur

```
edge-parking-vision/
├── configs/          # Konfigurationsdateien
├── data/            # Datensätze und Verarbeitung
│   ├── raw/         # Rohdaten (PKLot Dataset)
│   ├── processed/   # Vorverarbeitete Daten
│   └── splits/      # Train/Val/Test Splits
├── docs/            # Dokumentation
├── models/          # Trainierte Modelle
│   ├── baseline/    # Baseline-Modelle
│   └── exported/    # Edge-optimierte Modelle (.tflite, .onnx)
├── reports/         # Evaluationsberichte und Metriken
│   └── figures/     # Diagramme und Visualisierungen
├── scripts/         # Utility-Skripte
├── src/             # Quellcode
│   └── inference/   # Inferenz-Pipeline
└── release/         # Deployment-Artefakte
```

## Schnellstart

1. **Umgebung einrichten:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Datensatz herunterladen:**
   ```bash
   python scripts/fetch_data.py
   ```

3. **Demo starten:**
   ```bash
   python src/demo.py --model models/exported/parking_model.tflite --source 0
   ```

## Datenschutz

- Keine Speicherung von Rohbildern/Videos
- Nur Belegungsstatus wird verarbeitet
- Lokale Verarbeitung ohne Cloud-Upload
- Automatische Anonymisierung außerhalb der ROI-Bereiche

## Lizenz

Dieses Projekt ist für Studienzwecke im Rahmen des Kurses "DLBAIPEAI01_D – Projekt: Edge AI" erstellt.
