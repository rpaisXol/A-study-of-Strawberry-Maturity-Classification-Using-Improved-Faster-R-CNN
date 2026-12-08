"""탐지·분류 학습에서 공통으로 사용하는 유틸리티 모듈.

시드 고정, AMP(혼합 정밀도) GradScaler 생성, 샘플 수 기반 그래디언트 누적 업데이트,
원본 이미지 단위 70/15/15 데이터 분할(splits.json) 생성 및 검증 기능을 제공합니다.
"""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed):
    """Python, NumPy, PyTorch(CPU/GPU)의 난수 시드를 동일하게 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_scaler(enabled):
    """PyTorch 버전에 맞춰 AMP용 GradScaler를 생성합니다."""
    if hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', enabled=enabled)

    return torch.cuda.amp.GradScaler(enabled=enabled)


def optimizer_step(model, optimizer, scaler, sample_count):
    """누적된 그래디언트를 실제 샘플 수로 평균 내고 파라미터를 한 스텝 업데이트합니다.

    마지막 미니배치 누적 구간이 설정된 accum_steps보다 짧을 때도
    실제 누적된 샘플 수(sample_count)로 나누어 전체 배치 평균과 동일한 기울기를 유지합니다.
    """
    scaler.unscale_(optimizer)

    for param in model.parameters():
        if param.grad is not None:
            param.grad.div_(sample_count)

    # 그래디언트 폭발 방지를 위한 L2 norm 클리핑
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)

    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)


def load_splits(annotation_file, seed=42, *, allow_incomplete=False):
    """탐지기와 분류기가 공유하는 원본 이미지 단위 70/15/15 분할을 불러오거나 새로 생성합니다.

    - 같은 이미지에서 나온 패치가 train과 val/test에 동시에 들어가는 데이터 누수(leakage)를 방지합니다.
    - 내용이 완전히 동일한 중복 이미지 파일은 SHA-256 해시로 묶어 같은 분할에 배치합니다.
    - 주의: 개체(plant)나 촬영 날짜 기준 분할이 아니라 이미지 파일 기준 분할입니다.
    """
    path = Path(annotation_file)

    # prepare가 중간에 끊긴 데이터셋으로 학습/평가하는 사고를 방지
    if not allow_incomplete and path.with_name('.prepare_incomplete').exists():
        raise ValueError(
            f'Incomplete preparation in {path.parent}. '
            'Run prepare again before training or evaluation.'
        )

    raw = path.read_bytes()
    data = json.loads(raw)
    fingerprint = hashlib.sha256(raw).hexdigest()
    split_path = path.with_name('splits.json')

    # 이미 생성된 splits.json이 있다면 데이터 지문(fingerprint)과 시드가 일치하는지 검증 후 재사용
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding='utf-8'))
        if split['fingerprint'] != fingerprint or split['seed'] != seed:
            raise ValueError(f'{split_path} differs from data/seed. Use a new prepared directory.')
        return split

    # 각 이미지에 포함된 성숙도 클래스 집합 수집
    by_image = {img['id']: set() for img in data['images']}
    for ann in data['annotations']:
        by_image[ann['image_id']].add(ann['maturity_class'])

    # 전체 데이터에 0~6번(7개) 클래스가 모두 존재하는지 확인
    if set.union(set(), *by_image.values()) != set(range(7)):
        raise ValueError('Missing maturity class. Re-run prepare (small g must map to class 1).')

    # 파일 바이트 해시가 동일한 중복 이미지는 하나의 그룹으로 묶어 분할 간 누수 차단
    groups_by_hash = {}
    for img in data['images']:
        image_path = Path(img.get('_source_dir', path.parent)) / img['file_name']
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        groups_by_hash.setdefault(digest, []).append(img['id'])

    groups = list(groups_by_hash.values())
    if len(groups) < 7:
        raise ValueError('Too few independent images for train/val/test.')

    # train / val / test 모두 7개 클래스를 최소 1개 이상 포함할 때까지 시드 기반으로 셔플 탐색
    rng = random.Random(seed)
    for _ in range(1000):
        rng.shuffle(groups)
        train_end = int(len(groups) * 0.7)
        val_end = int(len(groups) * 0.85)

        partitions = {
            name: sorted(img_id for group in part for img_id in group)
            for name, part in zip(
                ('train', 'val', 'test'),
                (groups[:train_end], groups[train_end:val_end], groups[val_end:]),
            )
        }

        all_classes_present = all(
            set.union(set(), *(by_image[i] for i in ids)) == set(range(7))
            for ids in partitions.values()
        )
        if all_classes_present:
            break
    else:
        raise ValueError('Cannot obtain all 7 classes in every image split.')

    split = dict(
        partitions,
        seed=seed,
        fingerprint=fingerprint,
        protocol='70/15/15 source-image groups, identical files grouped',
    )
    split_path.write_text(json.dumps(split, indent=2), encoding='utf-8')

    return split


def load_state(path, device='cpu'):
    """체크포인트 파일에서 모델 가중치(state_dict)만 안전하게 추출해 반환합니다."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    return checkpoint.get('model_state_dict', checkpoint)


def validate_options(epochs, batch_size, accum_steps):
    """학습 하이퍼파라미터(에폭, 배치 크기, 누적 스텝)가 모두 양수인지 검증합니다."""
    if min(epochs, batch_size, accum_steps) < 1:
        raise ValueError('epochs, batch_size and accum_steps must be positive')
