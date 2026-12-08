"""저장된 학습 히스토리와 평가 JSON으로 시각화 리포트(PNG/SVG/CSV/XLSX)를 생성하는 모듈.

모델을 재학습하지 않고 기존 로그 파일만으로 그래프와 요약 표를 내보냅니다.
과거 로그에 기록되지 않은 검증 손실(val_loss) 등은 임의로 채우지 않고 빈 값으로 유지합니다.
"""

import csv
import json
import os
import subprocess
from pathlib import Path

import matplotlib

# 화면(GUI)이 없는 환경에서도 그래프를 파일로 저장할 수 있도록 Agg 백엔드 사용
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np


# 리포트 그래프 및 표에 표시할 7개 성숙도 클래스 이름
CLASSES = ['Flower', 'Small green', 'Green', 'White', 'Turning red', 'Red', 'Overripe']


def read_json(path, default):
    """JSON 파일이 존재하면 읽어 반환하고, 없으면 기본값을 반환합니다."""
    file_path = Path(path)
    if file_path.exists():
        return json.loads(file_path.read_text(encoding='utf-8-sig'))
    return default


def save_plot(fig, output, name):
    """Matplotlib Figure를 고해상도 PNG와 벡터 SVG 두 형식으로 저장하고 메모리를 해제합니다."""
    fig.savefig(output / f'{name}.png', dpi=180, bbox_inches='tight')
    fig.savefig(output / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def write_csv(path, rows):
    """딕셔너리 리스트를 UTF-8 BOM 포함 CSV 파일로 저장합니다(Excel 한글/기호 깨짐 방지)."""
    if not rows:
        return

    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def flat_history(history):
    """CSV/엑셀 표로 내보내기 위해 히스토리에서 중첩 dict/list 항목을 제외한 평탄 행을 만듭니다."""
    return [
        {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
        for row in history
    ]


def confusion_plot(matrix, names, title, output, name):
    """혼동행렬의 개수(Count)와 행 정규화 비율(Row-normalized)을 나란히 시각화해 저장합니다."""
    matrix = np.asarray(matrix)
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout='constrained')

    for ax, data, subtitle in zip(axes, [matrix, normalized], ['Count', 'Row-normalized']):
        ax.imshow(data, cmap='Blues', vmin=0, vmax=None if subtitle == 'Count' else 1)
        ax.set(
            xticks=range(len(names)),
            yticks=range(len(names)),
            xticklabels=names,
            yticklabels=names,
            xlabel='Predicted',
            ylabel='True',
            title=subtitle,
        )
        plt.setp(ax.get_xticklabels(), rotation=40, ha='right')

        for i in range(len(names)):
            for j in range(len(names)):
                value = str(int(data[i, j])) if subtitle == 'Count' else f'{data[i, j]:.0%}'
                text_color = 'white' if data[i, j] > data.max() * 0.55 else '#202c3b'
                ax.text(j, i, value, ha='center', va='center', color=text_color, fontsize=9)

    fig.suptitle(title, fontsize=14)
    save_plot(fig, output, name)


def generate_report(
    checkpoint_dir='checkpoints',
    output_dir=None,
    evaluation_file=None,
    classification_dir=None,
    export_xlsx=True,
    comparison_file=None,
):
    """학습 히스토리와 평가 결과를 종합해 그래프, CSV, Excel 워크북을 생성합니다."""
    source = Path(checkpoint_dir)
    cls_source = Path(classification_dir or checkpoint_dir)
    output = Path(output_dir or source / 'reports')
    output.mkdir(parents=True, exist_ok=True)

    # 1. 저장된 학습 로그, 평가 JSON, 실험 비교 JSON 로드
    det = read_json(source / 'detection_history.json', [])
    cls = read_json(cls_source / 'classification_history.json', [])
    evaluation = (
        json.loads(Path(evaluation_file).read_text(encoding='utf-8-sig'))
        if evaluation_file
        else {}
    )
    comparisons = (
        json.loads(Path(comparison_file).read_text(encoding='utf-8-sig'))
        if comparison_file
        else []
    )

    if not det and not cls and not evaluation:
        raise ValueError('No training history or evaluation found; nothing to report.')

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    # 2. 학습/검증 곡선 (손실, 검증 지표, 학습률) 시각화
    history_groups = [
        group
        for group in [
            (det, 'Detection', ['map50', 'map50_95', 'macro_f1']),
            (cls, 'GT-patch classification', ['accuracy', 'macro_f1']),
        ]
        if group[0]
    ]

    num_rows = max(1, len(history_groups))
    fig, axes = plt.subplots(
        num_rows,
        3,
        figsize=(16, 4 * num_rows),
        layout='constrained',
        squeeze=False,
    )

    if not history_groups:
        for ax in axes.flat:
            ax.set_axis_off()
        axes[0, 1].text(0.5, 0.5, 'Training history not supplied', ha='center')

    for row_index, (history, label, keys) in enumerate(history_groups):
        epochs = [r['epoch'] for r in history]

        # 왼쪽 패널: 학습/검증 손실 곡선
        ax = axes[row_index, 0]
        ax.plot(epochs, [r['loss'] for r in history], label='Train objective', color='#ab304b')
        if any('val_loss' in r for r in history):
            ax.plot(
                epochs,
                [r.get('val_loss', np.nan) for r in history],
                label='Validation objective',
            )
        else:
            ax.text(
                0.98,
                0.95,
                'Validation loss was not logged',
                ha='right',
                va='top',
                transform=ax.transAxes,
                fontsize=9,
            )
        ax.set(title=f'{label}: loss', xlabel='Epoch', ylabel='Loss')
        ax.legend()

        # 가운데 패널: 검증 성능 지표 및 선택된 best 에폭 표시선
        ax = axes[row_index, 1]
        for key in keys:
            ax.plot(epochs, [r[key] for r in history], label=key)
        if any('train_accuracy' in r for r in history):
            ax.plot(
                epochs,
                [r.get('train_accuracy', np.nan) for r in history],
                label='Train accuracy',
                ls='--',
            )

        best_key = 'map50_95' if label == 'Detection' else 'macro_f1'
        best = max(history, key=lambda r: r[best_key])
        ax.axvline(
            best['epoch'],
            ls=':',
            color='#6c757d',
            label=f"Selected epoch {best['epoch']}",
        )
        ax.set(title=f'{label}: validation', xlabel='Epoch', ylabel='Score', ylim=(0, 1))
        ax.legend(fontsize=8)

        # 오른쪽 패널: 학습률(LR) 변화 (로그 스케일)
        ax = axes[row_index, 2]
        ax.plot(epochs, [r['lr'] for r in history], color='#2769a0')
        ax.set(title=f'{label}: learning rate', xlabel='Epoch', ylabel='LR', yscale='log')

    fig.suptitle('Training and validation history', fontsize=16)
    save_plot(fig, output, 'training_curves')

    # 평탄화한 학습 로그를 CSV로 저장
    det_flat = flat_history(det)
    cls_flat = flat_history(cls)
    write_csv(output / 'detection_history.csv', det_flat)
    write_csv(output / 'classification_history.csv', cls_flat)

    # 3. Faster R-CNN 세부 손실 항목(분류/박스/RPN) 추이 그래프
    loss_component_keys = [
        key
        for key in ('loss_classifier', 'loss_box_reg', 'loss_objectness', 'loss_rpn_box_reg')
        if any(key in r for r in det)
    ]
    if loss_component_keys:
        fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
        det_epochs = [r['epoch'] for r in det]
        for key in loss_component_keys:
            ax.plot(det_epochs, [r.get(key, np.nan) for r in det], label=key)
        ax.set(title='Detection training loss components', xlabel='Epoch', ylabel='Loss')
        ax.legend()
        save_plot(fig, output, 'detection_loss_components')

    # 4. 학습 히스토리 기준 Best/Last 요약표 및 분류 혼동행렬·클래스별 F1 그래프 생성
    matrices = []
    summary = []
    per_class = []
    scalar_metrics = (
        'map50',
        'map50_95',
        'accuracy',
        'macro_precision',
        'macro_recall',
        'macro_f1',
    )

    for history, label, key in [
        (det, 'Detection validation', 'map50_95'),
        (cls, 'GT-patch validation', 'macro_f1'),
    ]:
        if not history:
            continue

        best = max(history, key=lambda r: r[key])

        for selection, row in [('Best', best), ('Last', history[-1])]:
            for metric in scalar_metrics:
                if metric in row:
                    summary.append(dict(
                        scope=label,
                        selection=selection,
                        epoch=row['epoch'],
                        metric=metric,
                        value=row[metric],
                    ))

        if label.startswith('GT'):
            for selection, row in [('best', best), ('last', history[-1])]:
                title = f"GT-patch validation, {selection} epoch {row['epoch']}"
                matrices.append(dict(
                    title=title,
                    labels=CLASSES,
                    values=row['confusion_matrix'],
                ))
                confusion_plot(
                    row['confusion_matrix'],
                    CLASSES,
                    title,
                    output,
                    f'confusion_classification_{selection}',
                )

            # 선택된 best 에폭의 클래스별 정밀도/재현율/F1 표와 막대 그래프 생성
            matrix = np.array(best['confusion_matrix'])
            for i, name in enumerate(CLASSES):
                per_class.append(dict(
                    scope='Best GT-patch validation',
                    class_name=name,
                    support=int(matrix[i].sum()),
                    precision=float(matrix[i, i] / max(matrix[:, i].sum(), 1)),
                    recall=float(matrix[i, i] / max(matrix[i].sum(), 1)),
                    f1=best['per_class_f1'][i],
                ))

            fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
            ax.bar(CLASSES, best['per_class_f1'], color='#3576a5')
            ax.set(
                ylabel='F1',
                ylim=(0, 1),
                title=f"Class F1: selected validation epoch {best['epoch']}",
            )
            plt.setp(ax.get_xticklabels(), rotation=20, ha='right')
            save_plot(fig, output, 'class_f1')

    # 5. 평가 JSON(evaluation_*.json) 기반 PR 곡선, 임계값 스윕, 혼동행렬 생성
    for scope in ('detection', 'end_to_end', 'gt_patch_classification'):
        if scope not in evaluation:
            continue

        metrics = evaluation[scope]
        split_label = evaluation['split']

        for metric in scalar_metrics:
            if metric in metrics:
                summary.append(dict(
                    scope=f'{scope} ({split_label})',
                    selection='Evaluated weights',
                    epoch=None,
                    metric=metric,
                    value=metrics[metric],
                ))

        if 'confusion_matrix' in metrics:
            names = CLASSES + ['Background'] if scope == 'end_to_end' else CLASSES
            score_th = metrics.get('score_threshold', 'n/a')
            title = f'{scope}, split={split_label}, score={score_th}'
            matrices.append(dict(
                title=title,
                labels=names,
                values=metrics['confusion_matrix'],
            ))
            confusion_plot(metrics['confusion_matrix'], names, title, output, f'confusion_{scope}')

        curves = metrics.get('pr_curves_iou50', [])
        if curves:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
            grid = np.linspace(0, 1, 101)
            f1_all = []
            curve_rows = []

            for curve in curves:
                class_name = (
                    CLASSES[curve['class_id'] - 1]
                    if scope == 'end_to_end'
                    else 'Strawberry'
                )
                axes[0].plot(curve['recall'], curve['precision'], label=class_name, lw=1.5)

                scores = np.array(curve['scores'])
                tp = np.array(curve['tp'])
                f1s = []

                # 점수 임계값을 0.00~1.00까지 0.01 간격으로 스윕하며 F1 변화 계산
                for threshold in grid:
                    kept = scores >= threshold
                    true_count = tp[kept].sum()
                    precision = true_count / max(kept.sum(), 1)
                    recall = true_count / max(curve['support'], 1)
                    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

                    f1s.append(f1)
                    curve_rows.append(dict(
                        class_name=class_name,
                        threshold=threshold,
                        precision=precision,
                        recall=recall,
                        f1=f1,
                    ))

                f1_all.append(f1s)
                axes[1].plot(grid, f1s, label=class_name, alpha=0.65)

            macro_f1_curve = np.array(f1_all).mean(0)
            axes[1].plot(grid, macro_f1_curve, color='black', lw=2, label='Macro F1')

            axes[0].set(
                xlabel='Recall',
                ylabel='Precision',
                xlim=(0, 1),
                ylim=(0, 1),
                title=f'{scope}: PR at IoU=.5',
            )
            axes[1].set(
                xlabel='Score threshold',
                ylabel='F1',
                xlim=(0, 1),
                ylim=(0, 1),
                title=f'Threshold sweep ({split_label})',
            )
            for ax in axes:
                ax.legend(fontsize=8)

            save_plot(fig, output, f'{scope}_pr_threshold')
            write_csv(output / f'{scope}_thresholds.csv', curve_rows)

            for i, ap in enumerate(metrics['per_class_ap50']):
                per_class.append(dict(
                    scope=f'{scope} ({split_label})',
                    class_name=CLASSES[i] if scope == 'end_to_end' else 'Strawberry',
                    ap50=ap,
                ))

    write_csv(output / 'metrics_summary.csv', summary)

    # 6. GT 패치 분류 확률이 있으면 클래스별 One-vs-Rest ROC 곡선 및 AUC 계산
    if 'gt_patch_predictions' in evaluation:
        from sklearn.metrics import auc, roc_curve

        truth = np.array(evaluation['gt_patch_predictions']['labels'])
        probs = np.array(evaluation['gt_patch_predictions']['probabilities'])

        fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
        for i, name in enumerate(CLASSES):
            y_binary = truth == i
            if not y_binary.any() or y_binary.all():
                continue

            fpr, tpr, _ = roc_curve(y_binary, probs[:, i])
            roc_score = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f'{name} ({roc_score:.3f})')

            per_class.append(dict(
                scope=f"GT-patch ROC ({evaluation['split']})",
                class_name=name,
                roc_auc=float(roc_score),
            ))

        ax.plot([0, 1], [0, 1], ls=':', color='gray')
        ax.set(
            xlabel='False positive rate',
            ylabel='True positive rate',
            title='GT-patch ROC (one-vs-rest); not detection AP',
            xlim=(0, 1),
            ylim=(0, 1),
        )
        ax.legend(fontsize=8)
        save_plot(fig, output, 'classification_roc')

    write_csv(output / 'class_metrics.csv', per_class)

    # 7. 여러 실험(baseline, finetune, TTA 등) 비교 막대 그래프 생성
    if comparisons:
        write_csv(output / 'experiment_comparison.csv', comparisons)

        fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
        x = np.arange(len(comparisons))
        ax.bar(x - 0.18, [r['map50'] for r in comparisons], width=0.36, label='End-to-end AP50')
        ax.bar(
            x + 0.18,
            [r['map50_95'] for r in comparisons],
            width=0.36,
            label='End-to-end AP50:95',
        )
        ax.set(
            xticks=x,
            xticklabels=[r['experiment'] for r in comparisons],
            ylim=(0, 1),
            ylabel='AP',
            title='Validation experiments (same split)',
        )
        ax.legend()
        save_plot(fig, output, 'experiment_comparison')

    # 8. 혼동행렬별 CSV 및 Excel 워크북 생성용 JSON 데이터 저장
    for i, matrix_info in enumerate(matrices):
        rows = [
            dict(true_class=name, **dict(zip(matrix_info['labels'], row)))
            for name, row in zip(matrix_info['labels'], matrix_info['values'])
        ]
        write_csv(output / f'confusion_{i + 1}.csv', rows)

    payload = dict(
        summary=summary,
        detection_history=det_flat,
        classification_history=cls_flat,
        matrices=matrices,
        per_class=per_class,
        comparisons=comparisons,
        sources=dict(
            detection=str(source / 'detection_history.json'),
            classification=str(cls_source / 'classification_history.json'),
            evaluation=str(evaluation_file or 'not supplied'),
        ),
        notes=[
            'Detection AP is binary; end-to-end AP includes maturity errors.',
            'Historic validation losses are unavailable; blank cells are not zeros.',
            'GT-patch training history uses JPEG patches; evaluation crops original images.',
            'Background in end-to-end confusion indicates missed or spurious detections.',
            'Threshold selection must use validation data, not test data.',
        ],
    )

    data_path = output / 'workbook_data.json'
    data_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')

    # 9. 옵션이 켜져 있으면 Node 스크립트(reporting/build_workbook.mjs)로 Excel(.xlsx) 생성
    if export_xlsx:
        runtime = Path.home() / '.cache/codex-runtimes/codex-primary-runtime/dependencies'
        node = os.environ.get('CODEX_NODE', str(runtime / 'node/bin/node.exe'))
        builder = Path(__file__).parent / 'reporting/build_workbook.mjs'
        subprocess.run(
            [node, str(builder), str(data_path.resolve()), str(output.resolve())],
            check=True,
        )

    print(f'Report saved: {output.resolve()}')
    return payload


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='저장된 학습/평가 로그로 리포트 생성')
    parser.add_argument('--checkpoint_dir', default='checkpoints')
    parser.add_argument('--classification_dir')
    parser.add_argument('--output_dir')
    parser.add_argument('--evaluation_file')
    parser.add_argument('--no_xlsx', action='store_true')
    parser.add_argument('--comparison_file')
    args = parser.parse_args()

    generate_report(
        args.checkpoint_dir,
        args.output_dir,
        args.evaluation_file,
        args.classification_dir,
        not args.no_xlsx,
        args.comparison_file,
    )
