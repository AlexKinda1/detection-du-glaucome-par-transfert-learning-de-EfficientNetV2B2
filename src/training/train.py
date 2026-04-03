from ..config import Config
from ..models.efficientnet_builder import build_model
from ..training.callbacks import get_callbacks


def run_training(record_path=None):
    # Remplacez par votre pipeline réel de chargement de données ici
    config = Config()
    model = build_model(input_shape=(*Config.image_size, 3), num_classes=Config.num_classes)
    callbacks = get_callbacks(Config.model_dir)

    # Placeholders pour dataset
    train_ds = None
    val_ds = None

    if train_ds is None or val_ds is None:
        raise RuntimeError("Dataset non défini. Implémentez loading/dataset dans src/data.")

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=Config.epochs,
        callbacks=callbacks,
    )
    return model
