"""탐지(Detection) 및 분류(Classification) 모델 학습·평가용 PyTorch Dataset과 전처리 정의."""

import json
import os

import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset


class StrawberryDetectionDataset(Dataset):
    """원본 이미지와 딸기 바운딩 박스를 반환하는 탐지용 데이터셋.

    1단계 탐지 모델은 '딸기 위치'만 찾으므로 모든 객체 라벨을 1(딸기)로 통일합니다.
    실제 7단계 성숙도 분류는 2단계 패치 분류 모델이 담당합니다.
    """

    def __init__(self, root_dir, annotation_file, transforms=None, image_ids=None, augment=False):
        self.root_dir = root_dir
        self.transforms = transforms
        self.augment = augment

        # COCO 형식 어노테이션 JSON 로드
        with open(annotation_file, 'r', encoding='utf-8') as f:
            self.coco_data = json.load(f)

        self.images = {img['id']: img for img in self.coco_data['images']}
        self.annotations = self.coco_data['annotations']

        # 이미지 ID별로 어노테이션 목록을 미리 묶어 조회 속도를 높임
        self.image_annotations = {}
        for ann in self.annotations:
            img_id = ann['image_id']
            if img_id not in self.image_annotations:
                self.image_annotations[img_id] = []
            self.image_annotations[img_id].append(ann)

        # 특정 분할(train/val/test)의 image_ids가 주어지면 해당 이미지만 필터링
        self.image_ids = list(self.images.keys())
        if image_ids is not None:
            allowed_ids = set(image_ids)
            self.image_ids = [i for i in self.image_ids if i in allowed_ids]

    def __len__(self):
        return len(self.image_ids)

    def load_sample(self, idx):
        """원본 PIL 이미지와 탐지 타겟 딕셔너리를 불러옵니다.

        평가 단계에서는 원본 이미지를 한 번만 읽어 탐지와 패치 크롭 분류에 재사용합니다.
        """
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]

        # 병합된 데이터셋은 각 이미지의 _source_dir(원본 폴더)을 우선 참조하고, 없으면 root_dir 폴백
        source_dir = img_info.get('_source_dir', self.root_dir)
        img_path = os.path.join(source_dir, img_info['file_name'])
        if not os.path.exists(img_path):
            img_path = os.path.join(self.root_dir, img_info['file_name'])

        with Image.open(img_path) as source:
            img = source.convert('RGB')

        anns = self.image_annotations.get(img_id, [])
        boxes = []

        for ann in anns:
            # COCO 형식 [x, y, w, h]를 torchvision Faster R-CNN 형식 [x1, y1, x2, y2]로 변환
            x, y, w, h = ann['bbox']
            x1 = max(0, min(x, img.width))
            y1 = max(0, min(y, img.height))
            x2 = max(0, min(x + w, img.width))
            y2 = max(0, min(y + h, img.height))

            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid bbox for image {img_id}: {ann['bbox']}")

            boxes.append([x1, y1, x2, y2])

        # 객체가 없는 이미지도 (0, 4) 형태를 유지하도록 reshape
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        areas = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])

        target = {
            'boxes': boxes,
            'labels': torch.ones(len(boxes), dtype=torch.int64),  # 0은 배경, 1은 딸기
            'image_id': torch.tensor([img_id]),
            'area': areas,
            'iscrowd': torch.zeros(len(boxes), dtype=torch.int64),
        }
        return img, target

    def __getitem__(self, idx):
        img, target = self.load_sample(idx)

        # 학습 시 50% 확률로 좌우 반전 증강 적용 (바운딩 박스 x 좌표도 함께 반전)
        if self.augment and torch.rand(()) < 0.5:
            img = T.functional.hflip(img)
            target['boxes'][:, [0, 2]] = img.width - target['boxes'][:, [2, 0]]

        if self.transforms is not None:
            img = self.transforms(img)

        return img, target


class StrawberryPatchDataset(Dataset):
    """labels.csv에 기록된 크롭 패치 이미지와 7단계 성숙도 라벨을 반환하는 분류용 데이터셋."""

    def __init__(self, root_dir, csv_file, transform=None):
        self.root_dir = root_dir
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        patch_path = os.path.join(self.root_dir, row['filename'])

        with Image.open(patch_path) as source:
            image = source.convert('RGB')

        label = int(row['maturity_class'])

        if self.transform:
            image = self.transform(image)

        return image, label


def get_classification_transform(train=False, crop_jitter=False):
    """DenseNet-121 분류기용 이미지 전처리 파이프라인을 반환합니다.

    Args:
        train: True이면 좌우/상하 반전 등 학습용 데이터 증강을 포함합니다.
        crop_jitter: True이면 학습 시 약간의 회전·이동·스케일 변형(Affine)을 추가합니다.
    """
    ops = [T.Resize((224, 224))]

    if train:
        ops.extend([
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
        ])
        if crop_jitter:
            # 탐지 박스가 실제보다 살짝 어긋나게 크롭되는 상황을 학습 시 모사
            ops.append(
                T.RandomAffine(
                    degrees=8,
                    translate=(0.03, 0.03),
                    scale=(0.95, 1.05),
                    interpolation=T.InterpolationMode.BILINEAR,
                )
            )

    # ImageNet 사전학습 가중치와 동일한 평균/표준편차로 정규화
    ops.extend([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return T.Compose(ops)


def get_detection_transform():
    """Faster R-CNN 탐지기용 전처리를 반환합니다.

    이미지 리사이즈와 픽셀 정규화는 torchvision Faster R-CNN 내부 Transform이 자동 수행합니다.
    """
    return T.ToTensor()
