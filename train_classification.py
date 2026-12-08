"""2단계 딸기 성숙도 패치 분류 모델(DenseNet-121) 학습 스크립트."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import StrawberryPatchDataset, get_classification_transform
from models import get_densenet121_classifier
from training_utils import (
    load_splits,
    load_state,
    make_scaler,
    optimizer_step,
    seed_everything,
    validate_options,
)


def train_classification(
    data_dir,
    csv_file,
    epochs=30,
    batch_size=16,
    lr=0.0001,
    save_dir='checkpoints',
    accum_steps=2,
    use_amp=True,
    num_workers=0,
    seed=42,
    annotation_file=None,
    init_weights=None,
    label_smoothing=0.0,
    crop_jitter=False,
    patience=0,
):
    """DenseNet-121 7클래스 분류기를 학습하고 검증 macro-F1 기준 최고 가중치를 저장합니다.

    Args:
        data_dir: 크롭된 패치 이미지 폴더.
        csv_file: 패치 파일명과 성숙도 라벨이 기록된 labels.csv 경로.
        epochs: 총 학습 에폭 수.
        batch_size: 미니배치당 패치 수.
        lr: 초기 학습률 (AdamW).
        save_dir: 체크포인트와 학습 로그를 저장할 폴더.
        accum_steps: 그래디언트 누적 스텝 수.
        use_amp: CUDA 환경에서 FP16 혼합 정밀도 학습 사용 여부.
        num_workers: DataLoader 워커 수.
        seed: 재현성을 위한 난수 시드.
        annotation_file: splits.json을 찾기 위한 combined_annotations.json 경로.
        init_weights: 파인튜닝 시작 가중치 경로 (지정 시 기존 폴더 덮어쓰기 방지).
        label_smoothing: CrossEntropyLoss 라벨 스무딩 값 ([0, 1)).
        crop_jitter: 학습 시 Affine 위치/회전 흔들림 증강 적용 여부.
        patience: 조기 종료(Early Stopping) 허용 에폭 수 (0이면 비활성화).
    """
    from evaluation import classification_metrics

    # 1. 하이퍼파라미터 및 파인튜닝 저장 경로 검증
    validate_options(epochs, batch_size, accum_steps)

    if not 0 <= label_smoothing < 1 or patience < 0:
        raise ValueError('label_smoothing must be in [0,1); patience must be nonnegative')

    if init_weights and Path(init_weights).resolve().parent == Path(save_dir).resolve():
        raise ValueError('Use a separate save_dir for fine-tuning to preserve the baseline.')

    seed_everything(seed)

    # 2. 탐지 모델과 동일한 이미지 단위 분할(splits.json)을 불러와 패치 누수 방지
    annotation_file = annotation_file or str(Path(csv_file).with_name('combined_annotations.json'))
    split = load_splits(annotation_file, seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = use_amp and device.type == 'cuda'

    train_transform = get_classification_transform(train=True, crop_jitter=crop_jitter)
    val_transform = get_classification_transform(train=False)

    train_base = StrawberryPatchDataset(data_dir, csv_file, transform=train_transform)
    val_base = StrawberryPatchDataset(data_dir, csv_file, transform=val_transform)

    if 'image_id' not in train_base.data:
        raise ValueError('labels.csv has no image_id. Re-run prepare to prevent patch split leakage.')

    # 분할된 원본 image_id에 속한 패치 인덱스만 각각 train / val로 선택
    train_idx = train_base.data.index[train_base.data.image_id.isin(split['train'])].tolist()
    val_idx = val_base.data.index[val_base.data.image_id.isin(split['val'])].tolist()

    train_subset = Subset(train_base, train_idx)
    val_subset = Subset(val_base, val_idx)

    # 3. 학습 세트 클래스 분포 확인 및 불균형 보정용 역빈도 제곱근 가중치 계산
    train_labels = torch.tensor(train_base.data.iloc[train_idx].maturity_class.values)
    counts = torch.bincount(train_labels, minlength=7)

    if (counts == 0).any():
        raise ValueError(f'Train split is missing classes: {counts.tolist()}')
    if not len(val_subset):
        raise ValueError('Empty validation split')

    class_weights = (counts.sum() / counts.float()).sqrt()
    class_weights /= class_weights.mean()

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda'),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    # 4. 모델, 손실 함수, 옵티마이저(AdamW), 스케줄러, AMP 스케일러 초기화
    model = get_densenet121_classifier(pretrained=not bool(init_weights)).to(device)
    if init_weights:
        model.load_state_dict(load_state(init_weights))

    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        reduction='none',
        label_smoothing=label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=3,
    )
    scaler = make_scaler(use_amp)

    output = Path(save_dir)
    output.mkdir(parents=True, exist_ok=True)

    # 재현 및 실험 비교를 위해 분류 학습 설정 저장
    config = dict(
        init_weights=init_weights,
        label_smoothing=label_smoothing,
        crop_jitter=crop_jitter,
        patience=patience,
        seed=seed,
        lr=lr,
    )
    (output / 'classification_config.json').write_text(
        json.dumps(config, indent=2),
        encoding='utf-8',
    )

    history = []
    best_macro_f1 = -1.0
    stale_epochs = 0

    print(
        f'Classification: {device}, AMP={use_amp}, '
        f'train={len(train_subset)}, val={len(val_subset)}, counts={counts.tolist()}'
    )

    # 5. 에폭별 학습 및 검증 루프
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        seen_samples = 0
        window_samples = 0
        train_correct = 0

        progress = tqdm(train_loader, desc=f'Classification {epoch + 1}/{epochs}')
        for step, (inputs, labels) in enumerate(progress):
            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, labels).mean()

            train_correct += (logits.argmax(1) == labels).sum().item()

            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite classification loss at epoch {epoch + 1}')

            # 샘플 수 가중 역전파 후 누적 주기마다 평균 그래디언트로 업데이트
            batch_count = len(labels)
            scaler.scale(loss * batch_count).backward()

            total_loss += loss.item() * batch_count
            seen_samples += batch_count
            window_samples += batch_count

            is_update_step = ((step + 1) % accum_steps == 0) or (step + 1 == len(train_loader))
            if is_update_step:
                optimizer_step(model, optimizer, scaler, window_samples)
                window_samples = 0

        # 6. 검증 세트 평가 (학습용 가중 손실과 순수 CrossEntropy 손실을 모두 기록)
        model.eval()
        truth = []
        predictions = []
        val_loss_sum = 0.0
        val_ce_sum = 0.0

        with torch.inference_mode():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels_dev = labels.to(device)

                logits = model(inputs)
                val_loss_sum += criterion(logits, labels_dev).sum().item()
                val_ce_sum += torch.nn.functional.cross_entropy(
                    logits,
                    labels_dev,
                    reduction='sum',
                ).item()

                predictions.extend(logits.argmax(1).cpu().tolist())
                truth.extend(labels.tolist())

        metrics = classification_metrics(truth, predictions)
        scheduler.step(metrics['macro_f1'])

        row = dict(
            epoch=epoch + 1,
            loss=total_loss / seen_samples,
            train_accuracy=train_correct / seen_samples,
            val_loss=val_loss_sum / len(truth),
            val_cross_entropy=val_ce_sum / len(truth),
            lr=optimizer.param_groups[0]['lr'],
            **metrics,
        )
        history.append(row)
        print(row)

        # 7. 최신 체크포인트 및 최고 macro-F1 모델 저장
        checkpoint = dict(
            epoch=epoch + 1,
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
            scaler_state_dict=scaler.state_dict(),
            split=split,
            metrics=metrics,
        )
        torch.save(checkpoint, output / 'classification_model_last.pth')

        if metrics['macro_f1'] > best_macro_f1:
            stale_epochs = 0
            best_macro_f1 = metrics['macro_f1']
            torch.save(model.state_dict(), output / 'best_classification_model.pth')

            best_meta = dict(epoch=epoch + 1, split=split, metrics=metrics)
            (output / 'classification_best_metadata.json').write_text(
                json.dumps(best_meta, indent=2),
                encoding='utf-8',
            )
        else:
            stale_epochs += 1

        (output / 'classification_history.json').write_text(
            json.dumps(history, indent=2),
            encoding='utf-8',
        )

        # 설정된 patience 동안 macro-F1 개선이 없으면 조기 종료
        if patience and stale_epochs >= patience:
            print(f'Early stopping after {patience} epochs without macro-F1 improvement')
            break

    return history
