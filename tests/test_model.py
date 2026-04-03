import tensorflow as tf
from src.models.efficientnet_builder import build_model


def test_model_compiles_and_output_shape():
    model = build_model(input_shape=(224, 224, 3), num_classes=2)
    assert model is not None
    assert model.output_shape == (None, 2)
    x = tf.random.uniform((1, 224, 224, 3))
    y = model(x)
    assert y.shape == (1, 2)
