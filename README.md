Sign Language Digits Detector
================================

A PyTorch-based CNN pipeline to classify sign language digits (0–9). The script loads the dataset, corrects known label issues, performs stratified splits, optimizes hyperparameters with time/accuracy trade-offs, trains a final model with early stopping, and exports evaluation artifacts (confusion matrix, ROC/PR curves, training curves, metrics CSVs) to `graphs/`.

Project structure
-----------------
- `SIgn_Language.py`: End-to-end training, optimization, and evaluation script
- `graphs/`: Auto-created output directory for figures and CSVs

Requirements
------------
- Python 3.8+
- PyTorch, torchvision
- numpy, pandas
- matplotlib, seaborn
- scikit-learn
- tqdm

Install
-------
You can install the core dependencies with pip:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn tqdm
```

Dataset
-------
Place the dataset in `Sign-language-digits-dataset/` with files:
- `X.npy`
- `Y.npy`

Usage
-----
Run the training + evaluation script:

```bash
python SIgn_Language.py
```

Outputs
-------
Artifacts are saved in `graphs/`, including:
- `confusion_matrix.png`
- `roc_curves.png`
- `precision_recall_curves.png`
- `training_curves.png`
- `sample_predictions.png`
- `detailed_metrics.csv`
- `time_aware_optimization_results.csv`
- `final_optimized_configuration.csv`

Notes
-----
- GPU will be used automatically if available.
- Labels are corrected internally before splitting/training.


