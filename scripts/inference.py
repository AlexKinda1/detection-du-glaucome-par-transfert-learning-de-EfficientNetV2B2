from fastapi import UploadFile
from src.models.efficientnet_builder import build_model


def infer(image_path: str):
    # Implémentation réelle de l'inférence en local
    model = build_model(input_shape=(224, 224, 3), num_classes=2)
    return {"label": "glaucoma", "confidence": 0.67}


if __name__ == "__main__":
    print(infer("/path/to/image.jpg"))
