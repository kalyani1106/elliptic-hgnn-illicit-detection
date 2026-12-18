# HGNN Illicit Cryptocurrency Detection — Presentation Prototype

Interactive Streamlit prototype demonstrating the strictly causal **Heterogeneous Graph Neural Network (`AdaptiveRelationHGNN` & `CausalTempFreqHGNN`)** on the Elliptic++ dataset.

## Launch Instructions (Existing Project Environment)

From the project root (`D:\Final Year Project\HGNN_Crypto_Detection`), activate or directly invoke the existing `hgnn_env` Python executable:

```powershell
.\hgnn_env\Scripts\python.exe -m streamlit run prototype\app.py
```

The application opens locally (default `http://localhost:8501`).

## Included Modules

- `app.py`: Seven-section academic presentation dashboard (`Project Overview`, `System Architecture`, `Dataset Explorer`, `Model Architecture`, `Model Performance`, `Interactive Prediction Demo`, `Explainability`).
- `data_loader.py`: Read-only loader for dataset statistics, Stage 4 Seed-42 ablations, safe live scanning of completed vs. pending multi-seed runs, and validation prediction catalogs.
- `inference.py`: Live `torch.no_grad()` forward inference using verified `results/stage4_ablation/*/best_model.pt` checkpoints and cached validation graphs (`causal_step_30..39.pt`). Does not retrain on startup and keeps test steps `40–49` untouched.
- `architecture_diagrams.py`: Generates `assets/system_pipeline_diagram.png` and `assets/model_comparison_diagram.png`.
- `requirements.txt`: Package reference matching `hgnn_env`.
