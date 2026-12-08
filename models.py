"""딸기 성숙도 분류 파이프라인에서 사용하는 1단계 탐지 모델과 2단계 분류 모델 정의."""

from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def get_improved_faster_rcnn(num_classes=2, pretrained=True):
    """1단계 딸기 위치 탐지 모델(Faster R-CNN + MobileNetV3-Large FPN)을 생성합니다.

    Args:
        num_classes: 클래스 수 (기본값 2: 0=배경, 1=딸기).
        pretrained: COCO 사전학습 가중치 사용 여부.

    Returns:
        FastRCNNPredictor 헤드가 교체된 Faster R-CNN 모델.
    """
    # MobileNetV3-Large FPN 백본과 torchvision의 MultiScaleRoIAlign을 사용하는 탐지기 로드
    weights = 'DEFAULT' if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights,
        weights_backbone=None,
    )

    # COCO 사전학습 특징 추출기는 유지하고, 마지막 분류/박스 헤드만 배경+딸기용으로 교체
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def get_densenet121_classifier(num_classes=7, pretrained=True):
    """2단계 딸기 성숙도 패치 분류 모델(DenseNet-121)을 생성합니다.

    Args:
        num_classes: 성숙도 클래스 수 (기본값 7개 단계).
        pretrained: ImageNet 사전학습 가중치 사용 여부.

    Returns:
        마지막 선형 분류 헤드가 교체된 DenseNet-121 모델.
    """
    weights = DenseNet121_Weights.DEFAULT if pretrained else None
    model = densenet121(weights=weights)

    # ImageNet(1000 클래스) 출력층을 딸기 성숙도 7개 클래스용 선형층으로 교체
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)

    return model


if __name__ == '__main__':
    # 모델 생성이 정상적으로 되는지 간단히 확인
    get_improved_faster_rcnn(pretrained=False)
    get_densenet121_classifier(pretrained=False)
    print('Model construction OK')
