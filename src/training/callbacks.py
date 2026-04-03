import tensorflow as tf


def get_callbacks(model_dir):
    callbacks = []
    callbacks.append(
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    )
    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_dir / "best_model.h5"),
            save_best_only=True,
            monitor="val_loss",
        )
    )
    callbacks.append(tf.keras.callbacks.TensorBoard(log_dir="logs"))
    return callbacks
