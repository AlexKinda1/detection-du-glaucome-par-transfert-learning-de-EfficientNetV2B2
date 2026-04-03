from pathlib import Path

class Config:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"

    model_dir = project_root / "models"
    batch_size = 16
    image_size = (224, 224)
    learning_rate = 1e-4
    epochs = 20

    num_classes = 2
    random_seed = 42
