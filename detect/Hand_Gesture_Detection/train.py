from ultralytics import YOLO
from backbone import DinoBackbone
import ultralytics.nn.modules as Umodules
import ultralytics.nn.tasks as Utasks


def register_ultralytics_modules():

    Umodules.DinoBackbone = DinoBackbone

    setattr(Utasks, 'DINOBackbone', DinoBackbone)

    Utasks.__dict__['DinoBackbone'] = DinoBackbone

def train():
    register_ultralytics_modules()
    model = YOLO('./yolo.yaml', task='detect')

    model.train(
        data=r'D:\pyproject\awesome_dinov3\data\rock_paper_scissors\data.yaml',
        epochs=50,
        imgsz=640,
        batch=16,
        device='0',
        project='runs/train',
        name='hand_gesture_detection',
        exist_ok=True,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        freeze=True
    )


if __name__ == "__main__":
    train()




