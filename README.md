# Video Derush App

Application desktop Python dédiée au dérushage vidéo automatisé et à l'assemblage narratif (ingestion média, extraction audio, transcription horodatée, moteur de récit et export vers logiciels de montage).

## Structure du projet

```text
video_derush_app/
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
├── core/
│   ├── __init__.py
│   ├── ingest.py
│   ├── audio_extract.py
│   ├── transcriber.py
│   ├── story_engine.py
│   └── exporters.py
└── templates/
    └── story_arcs.json
```

## Prérequis

- Python 3.10+
- `ffmpeg` et `ffprobe` disponibles dans le `PATH` système

## Installation

```bash
python -m venv .venv
# Windows PowerShell :
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Lancement

```bash
python main.py
```
