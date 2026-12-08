"""학습된 탐지·분류 모델을 연결해 원본 이미지에 딸기 위치와 성숙도를 시각화하는 추론 모듈."""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from dataset import get_classification_transform, get_detection_transform
from models import get_densenet121_classifier, get_improved_faster_rcnn
from training_utils import load_state


# 성숙도 클래스 ID(0~6) → 화면 표시용 이름 매핑
MATURITY_CLASSES = {
    0: 'Flower',
    1: 'Small Green',
    2: 'Green',
    3: 'White',
    4: 'Turning Red',
    5: 'Red',
    6: 'Overripe',
}

# 클래스별 바운딩 박스 및 라벨 배지 색상
CLASS_COLORS = {
    0: '#F2F4F8',
    1: '#B5E36E',
    2: '#77C67D',
    3: '#FAE48A',
    4: '#FFAA55',
    5: '#FF7575',
    6: '#EAA2B9',
}


def load_models(det_weights_path, cls_weights_path, device):
    """저장된 탐지·분류 가중치 파일을 검증하고 eval 모드로 로드합니다."""
    for path in (det_weights_path, cls_weights_path):
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f'Trained weights are required: {path!r}')

    detector = get_improved_faster_rcnn(pretrained=False)
    detector.load_state_dict(load_state(det_weights_path))

    classifier = get_densenet121_classifier(pretrained=False)
    classifier.load_state_dict(load_state(cls_weights_path))

    return detector.to(device).eval(), classifier.to(device).eval()


def classify_boxes(image, boxes, classifier, device, transform, cls_tta=False, batch_size=16):
    """원본 이미지에서 각 바운딩 박스 영역을 크롭해 7개 성숙도 확률을 예측합니다.

    평가(evaluation.py)와 추론(inference.py)이 완전히 동일한 크롭·정규화 로직을 공유합니다.
    """
    crops = []
    for x1, y1, x2, y2 in boxes.tolist():
        # 크롭 좌표가 이미지 범위를 벗어나거나 너비/높이가 0이 되지 않도록 안전하게 클리핑
        left = max(0, min(int(x1), image.width - 1))
        top = max(0, min(int(y1), image.height - 1))
        right = max(left + 1, min(int(x2), image.width))
        bottom = max(top + 1, min(int(y2), image.height))
        crops.append((left, top, right, bottom))

    probabilities = []
    for start in range(0, len(crops), batch_size):
        batch_boxes = crops[start:start + batch_size]
        batch = torch.stack([transform(image.crop(box)) for box in batch_boxes]).to(device)

        prob = classifier(batch).softmax(1)
        if cls_tta:
            # Test-Time Augmentation: 좌우 반전 예측 확률과 평균
            flipped_prob = classifier(batch.flip(-1)).softmax(1)
            prob = (prob + flipped_prob) / 2

        probabilities.append(prob.cpu())

    if probabilities:
        all_probs = torch.cat(probabilities)
    else:
        all_probs = torch.empty((0, len(MATURITY_CLASSES)))

    return crops, all_probs


@torch.inference_mode()
def run_inference(
    image_path,
    det_model,
    cls_model,
    device,
    threshold=0.5,
    cls_tta=False,
    maturity_threshold=None,
):
    """이미지 1장에 대해 탐지 → 패치 분류 → 결과 박스/라벨 그리기를 수행합니다."""
    with Image.open(image_path) as source:
        original = source.convert('RGB')

    # 1. 탐지 모델로 딸기 후보 박스 추출 및 신뢰도 임계값 필터링
    det_input = get_detection_transform()(original).to(device)
    pred = det_model([det_input])[0]

    keep = pred['scores'] >= threshold
    scores = pred['scores'][keep].cpu()
    kept_boxes = pred['boxes'][keep].cpu()

    # 2. 크롭 패치를 분류기에 통과시켜 성숙도 클래스와 확률 획득
    crops, probabilities = classify_boxes(
        original,
        kept_boxes,
        cls_model,
        device,
        get_classification_transform(),
        cls_tta,
    )
    confidence, labels = probabilities.max(1)

    # 3. 겹치는 박스가 있어도 분류 입력이 오염되지 않도록 별도 복사본에 시각화
    result = original.copy()
    draw = ImageDraw.Draw(result)

    font_size = max(15, min(38, round(min(result.size) * 0.012)))
    try:
        font = ImageFont.truetype('arial.ttf', font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)

    shown = 0
    joint_scores = (confidence * scores).tolist()

    for box, label, score in zip(crops, labels.tolist(), joint_scores):
        # 결합 점수(탐지 점수 × 분류 확률) 임계값이 지정된 경우 미만 결과 제외
        if maturity_threshold is not None and score < maturity_threshold:
            continue

        x1, y1, x2, y2 = box
        color = CLASS_COLORS[label]
        line_width = max(2, font_size // 5)
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=line_width)

        # 라벨 텍스트 배지 크기 계산 및 이미지 밖으로 잘리지 않도록 위치 조정
        name = MATURITY_CLASSES[label]
        left, top, right, bottom = draw.textbbox((0, 0), name, font=font)
        badge_w = right - left + 8
        badge_h = bottom - top + 8

        text_x = max(0, min(x1, result.width - badge_w))
        raw_y = y1 - badge_h if y1 >= badge_h else y1
        text_y = min(max(0, result.height - badge_h), raw_y)

        draw.rectangle(
            (
                text_x,
                text_y,
                min(result.width - 1, text_x + badge_w),
                min(result.height - 1, text_y + badge_h),
            ),
            fill=color,
        )
        draw.text((text_x + 4 - left, text_y + 4 - top), name, fill='#172336', font=font)
        shown += 1

    print(f'Detected {len(crops)} strawberries; displayed {shown}.')
    return result


def save_result(image, output):
    """결과 이미지를 지정된 경로에 저장합니다(상위 폴더 자동 생성)."""
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='이미지에서 딸기 위치와 성숙도를 추론해 표시합니다.')
    parser.add_argument('--image', required=True, help='입력 이미지 경로')
    parser.add_argument('--det_weights', required=True, help='탐지 모델 가중치 경로')
    parser.add_argument('--cls_weights', required=True, help='분류 모델 가중치 경로')
    parser.add_argument('--output', default='output.jpg', help='결과 이미지 저장 경로')
    parser.add_argument('--threshold', type=float, default=0.5, help='탐지 신뢰도 임계값')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector, classifier = load_models(args.det_weights, args.cls_weights, device)

    annotated = run_inference(args.image, detector, classifier, device, args.threshold)
    save_result(annotated, args.output)
    print(f'Result saved: {args.output}')
