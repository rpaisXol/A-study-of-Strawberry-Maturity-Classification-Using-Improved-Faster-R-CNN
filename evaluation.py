"""탐지(Detection), GT 패치 분류, End-to-End 7클래스 탐지 성능 평가 모듈.

평가 기준:
- 101-point 보간 AP (IoU 0.50:0.05:0.95, 이미지당 최대 탐지 수 100개)
- COCO 전체 API의 crowd/ignore/면적 구간 필터링은 포함하지 않습니다.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou
from tqdm import tqdm

from dataset import (
    StrawberryDetectionDataset,
    get_classification_transform,
    get_detection_transform,
)
from training_utils import load_splits, load_state


def classification_metrics(truth, predicted):
    """7클래스 분류 예측에 대해 정확도, Macro Precision/Recall/F1, 혼동행렬을 계산합니다."""
    matrix = np.zeros((7, 7), dtype=int)
    for actual, pred in zip(truth, predicted):
        matrix[actual, pred] += 1

    tp = matrix.diagonal()
    precision = tp / np.maximum(matrix.sum(0), 1)
    recall = tp / np.maximum(matrix.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    return dict(
        accuracy=float(tp.sum() / max(matrix.sum(), 1)),
        macro_f1=float(f1.mean()),
        macro_precision=float(precision.mean()),
        macro_recall=float(recall.mean()),
        per_class_f1=f1.tolist(),
        confusion_matrix=matrix.tolist(),
    )


def detection_metrics(predictions, targets, num_classes=1, threshold=0.5, include_curves=False):
    """객체 탐지 예측에 대해 101-point 보간 mAP50, mAP50:95 및 지정 임계값 기준 F1을 계산합니다.

    Args:
        predictions: 각 이미지별 {'boxes', 'labels', 'scores'} 딕셔너리 리스트.
        targets: 각 이미지별 {'boxes', 'labels'} 정답 딕셔너리 리스트.
        num_classes: 평가할 클래스 수 (단일 탐지=1, End-to-End 성숙도=7).
        threshold: Precision/Recall/F1 계산에 사용할 점수 임계값.
        include_curves: True이면 IoU=0.5 PR 곡선과 IoU별 AP 표를 결과에 포함합니다.
    """
    aps = []
    precisions = []
    recalls = []
    curves = []

    for cls in range(1, num_classes + 1):
        # 이미지별 해당 클래스의 정답 박스 수집
        gt_boxes = {
            img_idx: target['boxes'][target['labels'] == cls].float()
            for img_idx, target in enumerate(targets)
        }
        n_gt = sum(len(boxes) for boxes in gt_boxes.values())

        # 이미지당 상위 100개 예측 중 현재 클래스에 해당하는 박스를 점수 내림차순으로 정렬
        detections = []
        for img_idx, pred in enumerate(predictions):
            top_indices = torch.argsort(pred['scores'], descending=True)[:100].tolist()
            for j in top_indices:
                if int(pred['labels'][j]) == cls:
                    detections.append(
                        (float(pred['scores'][j]), img_idx, pred['boxes'][j].float())
                    )
        detections.sort(key=lambda item: -item[0])

        # IoU 임계값 10개를 반복할 때 매번 box_iou를 다시 계산하지 않도록 캐싱
        overlaps_cache = [
            box_iou(box.reshape(1, 4), gt_boxes[img_idx])[0].tolist()
            for _, img_idx, box in detections
        ]

        class_aps = []
        for iou_threshold in np.linspace(0.5, 0.95, 10):
            used_gt = {img_idx: set() for img_idx in gt_boxes}
            tp = []
            fp = []

            # 점수가 높은 예측부터 아직 매칭되지 않은 최고 IoU 정답 박스와 1:1 매칭
            for (_, img_idx, _), overlaps in zip(detections, overlaps_cache):
                candidates = [
                    (float(iou_val), gt_j)
                    for gt_j, iou_val in enumerate(overlaps)
                    if gt_j not in used_gt[img_idx] and float(iou_val) >= iou_threshold
                ]
                match = max(candidates, default=None)

                if match is not None:
                    used_gt[img_idx].add(match[1])

                tp.append(int(match is not None))
                fp.append(int(match is None))

            # 누적 Precision-Recall 곡선 및 101-point 보간 AP 계산
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recall = cum_tp / max(n_gt, 1)
            precision = cum_tp / np.maximum(cum_tp + cum_fp, 1)

            ap = np.mean([
                precision[recall >= r].max(initial=0.0)
                for r in np.linspace(0, 1, 101)
            ])
            class_aps.append(float(ap) if n_gt else None)

            # IoU=0.50 기준에서 threshold 이상 예측의 Precision/Recall과 PR 곡선 데이터 저장
            if iou_threshold == 0.5:
                keep = np.array([score >= threshold for score, _, _ in detections], dtype=bool)
                true_count = np.array(tp, dtype=int)[keep].sum()

                precisions.append(float(true_count / max(keep.sum(), 1)))
                recalls.append(float(true_count / max(n_gt, 1)))

                if include_curves:
                    curves.append(dict(
                        class_id=cls,
                        support=n_gt,
                        scores=[score for score, _, _ in detections],
                        tp=tp,
                        fp=fp,
                        precision=precision.tolist(),
                        recall=recall.tolist(),
                    ))

        aps.append(class_aps)

    # 정답이 존재하는 클래스만으로 mAP 집계
    valid_aps = np.array([row for row in aps if row[0] is not None])
    p = np.array(precisions)
    r = np.array(recalls)
    macro_f1 = float((2 * p * r / np.maximum(p + r, 1e-12)).mean())

    result = dict(
        map50=float(valid_aps[:, 0].mean()) if len(valid_aps) else 0.0,
        map50_95=float(valid_aps.mean()) if len(valid_aps) else 0.0,
        macro_precision=float(p.mean()),
        macro_recall=float(r.mean()),
        macro_f1=macro_f1,
        per_class_ap50=[row[0] for row in aps],
        score_threshold=threshold,
    )

    if include_curves:
        result['pr_curves_iou50'] = curves
        result['per_class_ap_by_iou'] = aps

    return result


def end_to_end_confusion(predictions, targets, threshold=0.5):
    """End-to-End 오탐/미탐/오분류 진단용 8×8 공간 매칭 혼동행렬을 생성합니다.

    - 행(row): 실제 클래스 (0~6: 성숙도, 7: 배경/오탐)
    - 열(col): 예측 클래스 (0~6: 성숙도, 7: 배경/미탐)
    - 클래스와 무관하게 IoU >= 0.5 기준으로 점수 내림차순 탐욕 매칭합니다.
      (주의: 클래스별 AP 매칭 알고리즘과는 목적이 다릅니다.)
    """
    matrix = np.zeros((8, 8), dtype=int)

    for pred, target in zip(predictions, targets):
        matched_gt = set()
        order = torch.argsort(pred['scores'], descending=True).tolist()

        for j in order:
            if pred['scores'][j] < threshold:
                continue

            overlaps = box_iou(pred['boxes'][j:j + 1].float(), target['boxes'].float())[0]
            candidates = [
                (float(iou_val), k)
                for k, iou_val in enumerate(overlaps)
                if k not in matched_gt and iou_val >= 0.5
            ]
            match = max(candidates, default=None)
            pred_cls = int(pred['labels'][j]) - 1

            if match is None:
                # 정답 박스 없이 탐지됨 → 배경(오탐) 행에 기록
                matrix[7, pred_cls] += 1
            else:
                matched_gt.add(match[1])
                true_cls = int(target['labels'][match[1]]) - 1
                matrix[true_cls, pred_cls] += 1

        # 어떤 예측과도 매칭되지 않은 정답 박스 → 배경(미탐) 열에 기록
        for k, label in enumerate(target['labels']):
            if k not in matched_gt:
                matrix[int(label) - 1, 7] += 1

    return matrix.tolist()


@torch.inference_mode()
def evaluate_detector(model, dataset, device):
    """학습 도중 검증 세트에서 탐지 모델의 AP 지표를 계산합니다."""
    model.eval()

    # PR 곡선 전체를 정확히 계산하기 위해 평가 중에는 score_thresh를 0.001로 낮춤
    old_threshold = model.roi_heads.score_thresh
    model.roi_heads.score_thresh = 0.001

    predictions = []
    targets = []

    try:
        for image, target in tqdm(dataset, desc='Detection validation'):
            out = model([image.to(device)])[0]
            predictions.append({k: v.cpu() for k, v in out.items()})
            targets.append(target)
    finally:
        # 예외 발생 여부와 관계없이 원래 threshold 복원
        model.roi_heads.score_thresh = old_threshold

    return detection_metrics(predictions, targets)


@torch.inference_mode()
def evaluate_pipeline(
    annotation_file,
    data_dir,
    det_weights,
    cls_weights=None,
    split_name='test',
    seed=42,
    threshold=0.5,
    output='evaluation.json',
    cls_tta=False,
    det_min_size=None,
):
    """저장된 가중치로 탐지, GT 패치 분류, End-to-End 7클래스 성능을 일괄 평가하고 JSON으로 저장합니다."""
    from inference import classify_boxes
    from models import get_densenet121_classifier, get_improved_faster_rcnn

    # 1. 데이터셋 및 디바이스 준비
    split = load_splits(annotation_file, seed)
    dataset = StrawberryDetectionDataset(
        data_dir,
        annotation_file,
        transforms=get_detection_transform(),
        image_ids=split[split_name],
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 탐지 모델 로드 및 옵션 적용
    detector = get_improved_faster_rcnn(pretrained=False).to(device).eval()
    detector.load_state_dict(load_state(det_weights))
    detector.roi_heads.score_thresh = 0.001

    if det_min_size is not None:
        detector.transform.min_size = (det_min_size,)
        detector.transform.max_size = max(1333, round(det_min_size * 1.67))

    # 3. 분류 모델 로드 (지정된 경우)
    classifier = None
    if cls_weights:
        classifier = get_densenet121_classifier(pretrained=False).to(device).eval()
        classifier.load_state_dict(load_state(cls_weights))

    cls_transform = get_classification_transform()

    predictions = []
    targets = []
    end_predictions = []
    end_targets = []
    gt_truth = []
    gt_predicted = []
    gt_probabilities = []

    # 4. 분할 내 모든 이미지에 대해 탐지 + 분류 추론 실행
    for index in tqdm(range(len(dataset)), desc=f'Evaluate {split_name}'):
        original, target = dataset.load_sample(index)
        image = dataset.transforms(original)

        out = {k: v.cpu() for k, v in detector([image.to(device)])[0].items()}
        predictions.append(out)
        targets.append(target)

        if classifier is None:
            continue

        # End-to-End 평가: 탐지된 박스를 크롭해 분류하고 (탐지 점수 × 분류 확률)을 결합 점수로 사용
        image_id = dataset.image_ids[index]
        _, probs = classify_boxes(
            original,
            out['boxes'],
            classifier,
            device,
            cls_transform,
            cls_tta,
        )
        conf, labels = probs.max(1)
        end_predictions.append(dict(
            boxes=out['boxes'],
            labels=labels + 1,
            scores=out['scores'] * conf,
        ))

        # 정답 성숙도 라벨(0~6)을 1~7로 변환해 7클래스 탐지 타겟 구성
        labels_gt = torch.tensor(
            [ann['maturity_class'] for ann in dataset.image_annotations.get(image_id, [])],
            dtype=torch.long,
        )
        end_targets.append(dict(boxes=target['boxes'], labels=labels_gt + 1))

        # 순수 분류기 성능 평가: 정답 박스(GT)를 직접 크롭해 분류
        gt_truth.extend(labels_gt.tolist())
        _, gt_probs = classify_boxes(
            original,
            target['boxes'],
            classifier,
            device,
            cls_transform,
            cls_tta,
        )
        gt_predicted.extend(gt_probs.argmax(1).tolist())
        gt_probabilities.extend(gt_probs.tolist())

    # 5. 결과 집계 및 JSON 저장
    result = dict(
        split=split_name,
        images=len(dataset),
        fingerprint=split['fingerprint'],
        protocol='101-point AP, IoU .50:.05:.95, maxDet=100; no crowd/ignore/area ranges',
        det_weights=str(det_weights),
        cls_weights=str(cls_weights),
        cls_tta=cls_tta,
        det_min_size=list(detector.transform.min_size),
        detection=detection_metrics(
            predictions,
            targets,
            threshold=threshold,
            include_curves=True,
        ),
    )

    if classifier is not None:
        result['end_to_end'] = detection_metrics(
            end_predictions,
            end_targets,
            num_classes=7,
            threshold=threshold,
            include_curves=True,
        )
        result['end_to_end']['confusion_matrix'] = end_to_end_confusion(
            end_predictions,
            end_targets,
            threshold,
        )
        result['end_to_end']['confusion_protocol'] = (
            'IoU50 score-greedy spatial match; rows true, columns predicted; last class background'
        )
        result['gt_patch_classification'] = classification_metrics(gt_truth, gt_predicted)
        result['gt_patch_predictions'] = dict(
            labels=gt_truth,
            probabilities=gt_probabilities,
        )
        result['end_to_end_score'] = 'detector confidence * maximum classifier probability'

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding='utf-8')

    # 콘솔에 핵심 스칼라 지표만 요약 출력
    summary = {
        scope: {
            metric: value
            for metric, value in result[scope].items()
            if isinstance(value, (int, float))
        }
        for scope in ('detection', 'end_to_end', 'gt_patch_classification')
        if scope in result
    }
    print(summary)

    return result
