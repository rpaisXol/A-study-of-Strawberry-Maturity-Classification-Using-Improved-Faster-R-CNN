"""1단계 딸기 탐지 모델(Faster R-CNN) 학습 스크립트."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import StrawberryDetectionDataset, get_detection_transform
from models import get_improved_faster_rcnn
from training_utils import (
    load_splits,
    make_scaler,
    optimizer_step,
    seed_everything,
    validate_options,
)


def collate_fn(batch):
    """이미지마다 바운딩 박스 개수가 다르므로 배치의 이미지/타겟을 튜플 리스트로 묶습니다."""
    return tuple(zip(*batch))


def train_detection(
    data_dir,
    annotation_file,
    epochs=30,
    batch_size=2,
    lr=0.005,
    save_dir='checkpoints',
    accum_steps=4,
    use_amp=True,
    num_workers=0,
    seed=42,
):
    """Faster R-CNN 탐지 모델을 학습하고 검증 AP(map50_95) 기준 최고 가중치를 저장합니다.

    Args:
        data_dir: 원본 이미지 기본 폴더 (JSON 내 _source_dir 없을 때 폴백).
        annotation_file: COCO 형식 통합 어노테이션 JSON 경로.
        epochs: 총 학습 에폭 수.
        batch_size: 미니배치당 이미지 수.
        lr: 초기 학습률 (SGD).
        save_dir: 체크포인트와 학습 로그를 저장할 폴더.
        accum_steps: 그래디언트 누적 스텝 수 (실질 배치 = batch_size * accum_steps).
        use_amp: CUDA 환경에서 FP16 혼합 정밀도 학습 사용 여부.
        num_workers: DataLoader 워커 수.
        seed: 재현성을 위한 난수 시드.
    """
    from evaluation import evaluate_detector

    # 1. 옵션 검증 및 시드/디바이스 설정
    validate_options(epochs, batch_size, accum_steps)
    seed_everything(seed)

    split = load_splits(annotation_file, seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = use_amp and device.type == 'cuda'

    # 2. 탐지용 학습/검증 데이터셋 및 DataLoader 구성
    train_dataset = StrawberryDetectionDataset(
        data_dir,
        annotation_file,
        transforms=get_detection_transform(),
        image_ids=split['train'],
        augment=True,
    )
    val_dataset = StrawberryDetectionDataset(
        data_dir,
        annotation_file,
        transforms=get_detection_transform(),
        image_ids=split['val'],
    )
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == 'cuda'),
    )

    # 3. 모델, 옵티마이저(SGD), 웜업+스텝 감쇠 스케줄러, AMP 스케일러 초기화
    model = get_improved_faster_rcnn().to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        trainable_params,
        lr=lr,
        momentum=0.9,
        weight_decay=0.0005,
    )

    steps_per_epoch = (len(loader) + accum_steps - 1) // accum_steps
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(500, max(1, total_steps // 20))

    def schedule(step):
        """초반 선형 웜업 후 전체 스텝의 2/3, 8/9 지점에서 학습률을 1/10씩 감쇠합니다."""
        decay_stages = int(step >= total_steps * 2 / 3) + int(step >= total_steps * 8 / 9)
        decay = 0.1 ** decay_stages
        warmup_factor = min(1.0, 0.01 + 0.99 * step / warmup_steps)
        return warmup_factor * decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = make_scaler(use_amp)

    output = Path(save_dir)
    output.mkdir(parents=True, exist_ok=True)

    history = []
    best_map = -1.0

    print(
        f'Detection: {device}, AMP={use_amp}, '
        f'train={len(train_dataset)}, val={len(val_dataset)}'
    )

    # 4. 에폭별 학습 및 검증 루프
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        seen_samples = 0
        window_samples = 0
        component_sums = {}

        progress = tqdm(loader, desc=f'Detection {epoch + 1}/{epochs}')
        for step, (images, targets) in enumerate(progress):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Faster R-CNN은 train 모드에서 4종 손실(분류/박스/RPN 객체성/RPN 박스) 딕셔너리를 반환
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss_components = model(images, targets)
                loss = sum(loss_components.values())

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f'Non-finite detection loss, epoch {epoch + 1}, step {step}'
                )

            # 손실 구성 요소별 및 전체 손실을 이미지 수 가중치로 누적 기록
            count = len(images)
            for key, value in loss_components.items():
                component_sums[key] = component_sums.get(key, 0.0) + value.item() * count

            # 샘플 수만큼 스케일해 역전파하고, optimizer_step에서 window_samples로 나눔
            scaler.scale(loss * count).backward()
            total_loss += loss.item() * count
            seen_samples += count
            window_samples += count

            is_update_step = ((step + 1) % accum_steps == 0) or (step + 1 == len(loader))
            if is_update_step:
                previous_scale = scaler.get_scale()
                optimizer_step(model, optimizer, scaler, window_samples)

                # AMP 오버플로로 옵티마이저 스텝이 건너뛰어진 경우에는 스케줄러도 진행하지 않음
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()

                window_samples = 0

        # 5. 검증 세트 평가 및 에폭 로그 기록
        metrics = evaluate_detector(model, val_dataset, device)

        row = dict(
            epoch=epoch + 1,
            loss=total_loss / seen_samples,
            lr=optimizer.param_groups[0]['lr'],
            **metrics,
        )
        row.update({
            key: value / seen_samples
            for key, value in component_sums.items()
            if key != 'loss'
        })
        history.append(row)
        print(row)

        # 6. 최신 체크포인트 및 최고 성능(map50_95) 체크포인트 저장
        checkpoint = dict(
            epoch=epoch + 1,
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
            scaler_state_dict=scaler.state_dict(),
            split=split,
            metrics=metrics,
        )
        torch.save(checkpoint, output / 'detection_model_last.pth')

        if metrics['map50_95'] > best_map:
            best_map = metrics['map50_95']
            torch.save(checkpoint, output / 'best_detection_model.pth')

        history_path = output / 'detection_history.json'
        history_path.write_text(json.dumps(history, indent=2), encoding='utf-8')

    # 마지막 에폭의 순수 가중치(state_dict)를 별도 저장
    torch.save(model.state_dict(), output / 'detection_model_final.pt')

    return history
