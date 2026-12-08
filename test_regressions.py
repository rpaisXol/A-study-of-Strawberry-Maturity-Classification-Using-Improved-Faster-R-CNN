"""핵심 버그 수정 사항이 다시 깨지지 않도록 검증하는 회귀 테스트 모음."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from data_prepare import MATURITY_LABEL_MAP, convert_single_dataset, parse_label
from evaluation import detection_metrics
from training_utils import make_scaler, optimizer_step


class Regressions(unittest.TestCase):
    """전처리, AP 계산, 그래디언트 누적, 추론 크롭, 학습/평가 진입점 회귀 테스트."""

    def test_small_g_and_clipped_boxes(self):
        """'small g' 별칭 매핑, 경계 밖 박스 클리핑, 알 수 없는 라벨 예외 처리를 검증합니다."""
        self.assertEqual(MATURITY_LABEL_MAP[parse_label('small g, 11.5, -1')], 1)

        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            Image.new('RGB', (20, 20)).save(p / 'image.jpg')

            data = dict(
                imagePath='image.jpg',
                shapes=[
                    dict(
                        label='small g',
                        shape_type='rectangle',
                        points=[[-4, 1], [25, 30]],
                    )
                ],
            )
            (p / 'image.json').write_text(json.dumps(data))

            # 좌표가 이미지 범위 [0, 20] 안으로 잘리고 maturity_class=1로 매핑되는지 확인
            images, anns, _, _ = convert_single_dataset(folder)
            self.assertEqual(anns[0]['maturity_class'], 1)
            self.assertEqual(anns[0]['bbox'], [0, 1, 20, 19])

            # convert_to_coco 보조 CLI 경로에서도 image_id와 maturity_class가 보존되는지 확인
            from convert_to_coco import convert_labelme_to_coco, extract_patches_csv

            output = p / 'single' / 'annotations.json'
            convert_labelme_to_coco(p, output)

            csv_path = p / 'single' / 'labels.csv'
            extract_patches_csv(output, p, p / 'single' / 'patches', csv_path)

            with csv_path.open(newline='', encoding='utf-8') as rows:
                row = next(csv.DictReader(rows))
            self.assertEqual((row['maturity_class'], row['image_id']), ('1', '1'))

            # 정의되지 않은 라벨은 조용히 무시하지 않고 ValueError를 발생시켜야 함
            data['shapes'][0]['label'] = 'unknown'
            (p / 'image.json').write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                convert_single_dataset(folder)

    def test_ap_perfect_empty_duplicate_and_wrong_class(self):
        """완벽 예측, 빈 예측, 중복 탐지, 오분류, 고신뢰도 오탐 시 AP 계산 정확성을 검증합니다."""
        target = dict(
            boxes=torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
            labels=torch.tensor([1]),
        )

        # 완벽 일치 → mAP50:95 = 1.0
        perfect = dict(**target, scores=torch.tensor([0.9]))
        self.assertAlmostEqual(detection_metrics([perfect], [target])['map50_95'], 1.0)

        # 탐지 없음 → mAP50 = 0.0
        empty = dict(
            boxes=torch.empty(0, 4),
            labels=torch.empty(0, dtype=torch.long),
            scores=torch.empty(0),
        )
        self.assertEqual(detection_metrics([empty], [target])['map50'], 0.0)

        # 같은 위치 중복 탐지 2개 → 1개 TP, 1개 FP이므로 precision = 0.5
        duplicate = dict(
            boxes=target['boxes'].repeat(2, 1),
            labels=torch.tensor([1, 1]),
            scores=torch.tensor([0.9, 0.8]),
        )
        self.assertEqual(detection_metrics([duplicate], [target])['macro_precision'], 0.5)

        # 박스는 맞지만 클래스가 틀림 → mAP50 = 0.0
        wrong = dict(perfect, labels=torch.tensor([2]))
        self.assertEqual(detection_metrics([wrong], [target], 2)['map50'], 0.0)

        # 점수가 더 높은 오탐(FP)이 정답(TP) 위에 있으면 AP50이 0.5로 하락해야 함
        fp_first = dict(
            duplicate,
            boxes=torch.tensor([[20.0, 20.0, 30.0, 30.0], [0.0, 0.0, 10.0, 10.0]]),
        )
        self.assertAlmostEqual(detection_metrics([fp_first], [target])['map50'], 0.5)

    def test_accumulation_short_window_matches_full_batch(self):
        """마지막 미니배치 크기가 달라도 샘플 가중 누적이 풀배치 업데이트와 동일한지 검증합니다."""
        torch.manual_seed(12)
        first = torch.nn.Linear(2, 1)
        second = torch.nn.Linear(2, 1)
        second.load_state_dict(first.state_dict())

        x = torch.randn(5, 2)
        y = torch.randn(5, 1)

        # 5개 샘플을 2 + 2 + 1로 나누어 누적 업데이트
        opt = torch.optim.SGD(first.parameters(), lr=0.01)
        scaler = make_scaler(False)

        for indices in (slice(0, 2), slice(2, 4), slice(4, 5)):
            loss = torch.nn.functional.mse_loss(first(x[indices]), y[indices])
            scaler.scale(loss * len(x[indices])).backward()

        optimizer_step(first, opt, scaler, 5)

        # 5개 샘플을 한 번의 풀배치로 업데이트
        opt2 = torch.optim.SGD(second.parameters(), lr=0.01)
        torch.nn.functional.mse_loss(second(x), y).backward()
        torch.nn.utils.clip_grad_norm_(second.parameters(), 10.0)
        opt2.step()

        for param_a, param_b in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(param_a, param_b)

    def test_inference_crops_original_pixels(self):
        """겹치는 박스를 그릴 때 분류기 입력 패치가 먼저 그린 박스 선에 오염되지 않는지 검증합니다."""
        from inference import run_inference

        class Detector:
            def __call__(self, inputs):
                return [
                    dict(
                        boxes=torch.tensor([[0.0, 0.0, 20.0, 20.0], [0.0, 0.0, 20.0, 20.0]]),
                        scores=torch.tensor([0.9, 0.8]),
                    )
                ]

        class Classifier:
            def __init__(self):
                self.inputs = []

            def __call__(self, inputs):
                self.inputs.extend(inputs.clone().unbind(0))
                return torch.zeros(len(inputs), 7)

        with tempfile.TemporaryDirectory() as folder:
            img_path = Path(folder) / 'image.png'
            Image.new('RGB', (32, 32), 'black').save(img_path)

            classifier = Classifier()
            run_inference(img_path, Detector(), classifier, torch.device('cpu'))

            # 동일한 위치의 두 번째 크롭도 첫 번째 크롭과 픽셀이 완전히 같아야 함
            torch.testing.assert_close(classifier.inputs[0], classifier.inputs[1])

    def test_training_entrypoints_complete_on_fixture(self):
        """초소형 더미 모델과 임시 데이터셋으로 분할·탐지학습·분류학습·평가가 끝까지 동작하는지 검증합니다."""
        import train_classification as cls
        import train_detection as det
        from training_utils import load_splits

        class TinyDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))
                self.roi_heads = SimpleNamespace(score_thresh=0.05)
                self.transform = SimpleNamespace(min_size=(800,))

            def forward(self, images, targets=None):
                if not self.training:
                    dev = images[0].device
                    return [
                        dict(
                            boxes=torch.tensor([[0.0, 0.0, 16.0, 16.0]], device=dev),
                            labels=torch.tensor([1], device=dev),
                            scores=torch.tensor([0.9], device=dev),
                        )
                    ]
                return {'loss': self.weight.square()}

        class TinyClassifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(3, 7)

            def forward(self, x):
                return self.layer(x.mean((2, 3)))

        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            images = []
            anns = []
            rows = []

            # 서로 다른 21장의 이미지와 각 이미지별 7개 클래스 어노테이션 생성
            for i in range(21):
                name = f'{i}.png'
                Image.new('RGB', (16, 16), (i * 10, 10, 20)).save(p / name)
                images.append(dict(id=i, file_name=name, _source_dir=folder, width=16, height=16))

                for label in range(7):
                    anns.append(
                        dict(id=len(anns), image_id=i, bbox=[0, 0, 16, 16], maturity_class=label)
                    )
                    rows.append(dict(filename=name, maturity_class=label, image_id=i))

            anno = p / 'combined_annotations.json'
            anno.write_text(json.dumps(dict(images=images, annotations=anns)))

            with (p / 'labels.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['filename', 'maturity_class', 'image_id'])
                writer.writeheader()
                writer.writerows(rows)

            # 분할 간 이미지 ID 중복이 없는지 확인
            split = load_splits(anno)
            self.assertFalse(set(split['train']) & set(split['val']))
            self.assertFalse(set(split['train']) & set(split['test']))

            # 탐지 1에폭 학습
            with (
                patch.object(det, 'get_improved_faster_rcnn', return_value=TinyDetector()),
                patch('evaluation.evaluate_detector', return_value={'map50_95': 0.2}),
            ):
                det.train_detection(
                    folder,
                    str(anno),
                    epochs=1,
                    save_dir=str(p / 'det'),
                    batch_size=3,
                    accum_steps=3,
                    use_amp=False,
                )

            # 분류 1에폭 학습 (label_smoothing, crop_jitter, patience 옵션 포함)
            with patch.object(cls, 'get_densenet121_classifier', return_value=TinyClassifier()):
                history = cls.train_classification(
                    folder,
                    str(p / 'labels.csv'),
                    epochs=1,
                    save_dir=str(p / 'cls'),
                    batch_size=16,
                    accum_steps=3,
                    use_amp=False,
                    label_smoothing=0.05,
                    crop_jitter=True,
                    patience=2,
                )
                self.assertGreater(history[0]['val_loss'], 0)
                self.assertGreater(history[0]['val_cross_entropy'], 0)
                self.assertTrue(0 <= history[0]['train_accuracy'] <= 1)

            self.assertTrue((p / 'det/best_detection_model.pth').exists())
            self.assertTrue((p / 'cls/best_classification_model.pth').exists())

            # 전체 파이프라인 평가 실행 및 주요 결과 키 확인
            from evaluation import evaluate_pipeline

            with (
                patch('models.get_improved_faster_rcnn', return_value=TinyDetector()),
                patch('models.get_densenet121_classifier', return_value=TinyClassifier()),
            ):
                result = evaluate_pipeline(
                    str(anno),
                    folder,
                    str(p / 'det/best_detection_model.pth'),
                    str(p / 'cls/best_classification_model.pth'),
                    split_name='val',
                    output=str(p / 'metrics.json'),
                )
            self.assertIn('end_to_end', result)
            self.assertIn('gt_patch_classification', result)

    def test_spatial_confusion_counts_wrong_class_and_misses(self):
        """End-to-End 8×8 공간 혼동행렬이 오분류, 오탐(배경 행), 미탐(배경 열)을 정확히 세는지 검증합니다."""
        from evaluation import end_to_end_confusion

        pred = dict(
            boxes=torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
            labels=torch.tensor([2, 3]),
            scores=torch.tensor([0.9, 0.8]),
        )
        target = dict(
            boxes=torch.tensor([[0.0, 0.0, 10.0, 10.0], [40.0, 40.0, 50.0, 50.0]]),
            labels=torch.tensor([1, 4]),
        )

        matrix = end_to_end_confusion([pred], [target])

        # (0,0)-(10,10): 실제 0(label 1)을 1(label 2)로 오분류
        self.assertEqual(matrix[0][1], 1)
        # (20,20)-(30,30): 정답 없는 위치에 2(label 3) 예측 → 배경(7) 행
        self.assertEqual(matrix[7][2], 1)
        # (40,40)-(50,50): 실제 3(label 4)을 놓침 → 배경(7) 열
        self.assertEqual(matrix[3][7], 1)


if __name__ == '__main__':
    unittest.main()
