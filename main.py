"""딸기 성숙도 분류 프레임워크 - 통합 CLI 진입점.

사용 가능한 커맨드:
  1. prepare    : 두 원본 데이터셋을 병합하고 학습용 COCO JSON·패치·분할을 준비합니다.
  2. train_det  : 1단계 Faster R-CNN 탐지 모델을 학습합니다.
  3. train_cls  : 2단계 DenseNet-121 성숙도 분류 모델을 학습합니다.
  4. train_all  : prepare → train_det → train_cls 를 순서대로 실행합니다.
  5. evaluate   : 저장된 가중치로 탐지/분류/End-to-End 성능을 평가합니다.
  6. report     : 저장된 로그에서 그래프·CSV·Excel 리포트를 생성합니다.
  7. inference  : 학습된 모델로 이미지 1장을 추론하고 결과를 저장합니다.

권장 실행 예시:
  python main.py train_all
  python main.py evaluate --det_weights checkpoints/best_detection_model.pth --cls_weights checkpoints/best_classification_model.pth
  python main.py inference --image test.jpg --det_weights checkpoints/best_detection_model.pth --cls_weights checkpoints/best_classification_model.pth
"""

import argparse
import os

import torch

from data_prepare import prepare_dataset
from train_classification import train_classification
from train_detection import train_detection


# 프로젝트 기본 경로 상수 (최신 기준선 데이터 및 체크포인트)
DEFAULT_PREPARED_DIR = "dataset_prepared"
DEFAULT_RANDOM_DIR = os.path.join("strawberry_img_random", "strawberry_img_random")
DEFAULT_TAGGED_DIR = os.path.join("strawberry_img_tagged", "strawberry_img_tagged")
DEFAULT_ANNO_FILE = os.path.join(DEFAULT_PREPARED_DIR, "combined_annotations.json")
DEFAULT_PATCH_DIR = os.path.join(DEFAULT_PREPARED_DIR, "patches")
DEFAULT_CSV_FILE = os.path.join(DEFAULT_PREPARED_DIR, "labels.csv")
DEFAULT_CHECKPOINT_DIR = "checkpoints"


def cmd_prepare(args):
    """1단계: 두 LabelMe 원본 데이터셋 병합, 패치 추출, 분할 파일 생성."""
    print("=" * 55)
    print("  [1단계] 데이터셋 준비")
    print("=" * 55)

    prepare_dataset(
        random_dir=args.random_dir,
        tagged_dir=args.tagged_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )


def cmd_train_det(args):
    """2단계: Faster R-CNN 탐지 모델 단독 학습."""
    anno_file = args.anno_file
    data_dir = args.data_dir

    if not os.path.exists(anno_file):
        raise FileNotFoundError(f'{anno_file}: run python main.py prepare first')

    print("=" * 55)
    print("  [2단계] Detection 모델 학습 (Faster R-CNN)")
    print("=" * 55)

    train_detection(
        data_dir=data_dir,
        annotation_file=anno_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.save_dir,
        accum_steps=args.accum_steps,
        use_amp=not args.no_amp,
        num_workers=args.num_workers,
        seed=args.seed,
    )


def cmd_train_cls(args):
    """3단계: DenseNet-121 성숙도 분류 모델 단독 학습."""
    csv_file = args.csv_file
    patch_dir = args.data_dir

    if not os.path.exists(csv_file):
        raise FileNotFoundError(f'{csv_file}: run python main.py prepare first')

    print("=" * 55)
    print("  [3단계] Classification 모델 학습 (DenseNet-121)")
    print("=" * 55)

    train_classification(
        data_dir=patch_dir,
        csv_file=csv_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.save_dir,
        accum_steps=args.accum_steps,
        use_amp=not args.no_amp,
        num_workers=args.num_workers,
        seed=args.seed,
        init_weights=args.init_weights,
        label_smoothing=args.label_smoothing,
        crop_jitter=args.crop_jitter,
        patience=args.patience,
    )


def cmd_train_all(args):
    """전체 파이프라인: (필요 시 prepare →) train_det → train_cls 순차 실행."""
    output_dir = args.output_dir
    anno_file = os.path.join(output_dir, "combined_annotations.json")
    patch_dir = os.path.join(output_dir, "patches")
    csv_file = os.path.join(output_dir, "labels.csv")

    already_prepared = (
        os.path.exists(anno_file)
        and os.path.exists(csv_file)
        and os.path.isdir(patch_dir)
        and not os.path.exists(os.path.join(output_dir, '.prepare_incomplete'))
    )

    print("\n" + "=" * 55)
    print("  전체 파이프라인 시작: prepare → train_det → train_cls")
    print("=" * 55 + "\n")

    # 1단계: 이미 준비된 데이터가 있으면 건너뛰고, 없거나 --force_prepare 시 재실행
    if already_prepared and not args.force_prepare:
        print("[1단계] 데이터셋이 이미 준비되어 있습니다. prepare를 건너뜁니다.")
        print(f"  어노테이션 : {anno_file}")
        print(f"  패치 폴더  : {patch_dir}")
        print(f"  CSV 파일   : {csv_file}")
        print("  (강제로 다시 실행하려면 --force_prepare 옵션을 추가하세요)\n")
    else:
        if args.force_prepare:
            print("[1단계] --force_prepare 옵션: 데이터셋을 처음부터 다시 준비합니다.\n")

        anno_file, patch_dir, csv_file = prepare_dataset(
            random_dir=args.random_dir,
            tagged_dir=args.tagged_dir,
            output_dir=output_dir,
            seed=args.seed,
        )
        print("\n")

    # 2단계: Faster R-CNN 탐지 모델 학습
    print("=" * 55)
    print("  [2단계] Detection 모델 학습 (Faster R-CNN)")
    print(f"  배치 크기: {args.det_batch}, 축적 스텝: {args.det_accum}, AMP: {not args.no_amp}")
    print("=" * 55)

    # _source_dir 필드가 JSON에 포함되어 있으므로 data_dir는 폴백용으로만 사용됩니다.
    train_detection(
        data_dir=output_dir,
        annotation_file=anno_file,
        epochs=args.det_epochs,
        batch_size=args.det_batch,
        lr=args.det_lr,
        save_dir=args.save_dir,
        accum_steps=args.det_accum,
        use_amp=not args.no_amp,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print("\n")

    # 3단계: DenseNet-121 성숙도 분류 모델 학습
    print("=" * 55)
    print("  [3단계] Classification 모델 학습 (DenseNet-121)")
    print(f"  배치 크기: {args.cls_batch}, 축적 스텝: {args.cls_accum}, AMP: {not args.no_amp}")
    print("=" * 55)

    train_classification(
        data_dir=patch_dir,
        csv_file=csv_file,
        epochs=args.cls_epochs,
        batch_size=args.cls_batch,
        lr=args.cls_lr,
        save_dir=args.save_dir,
        accum_steps=args.cls_accum,
        use_amp=not args.no_amp,
        num_workers=args.num_workers,
        seed=args.seed,
        annotation_file=anno_file,
    )

    print("\n" + "=" * 55)
    print("  ✅ 전체 파이프라인 완료!")
    print(f"  Detection 가중치     : {args.save_dir}/best_detection_model.pth")
    print(f"  Classification 가중치: {args.save_dir}/best_classification_model.pth")
    print("=" * 55)


def cmd_inference(args):
    """추론: 학습된 두 모델을 연결해 입력 이미지의 딸기 위치와 성숙도를 시각화."""
    from inference import load_models, run_inference, save_result

    print("=" * 55)
    print("  [추론] Detection + Classification 파이프라인")
    print("=" * 55)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"사용 디바이스: {device}")

    det_model, cls_model = load_models(args.det_weights, args.cls_weights, device)

    # 탐지기 입력 최소 해상도 변경 실험 옵션 적용
    if args.det_min_size:
        det_model.transform.min_size = (args.det_min_size,)
        det_model.transform.max_size = max(1333, round(args.det_min_size * 1.67))

    result_image = run_inference(
        args.image,
        det_model,
        cls_model,
        device,
        args.threshold,
        cls_tta=args.cls_tta,
        maturity_threshold=args.maturity_threshold,
    )
    save_result(result_image, args.output)
    print(f"추론 완료. 결과 이미지 저장: {args.output}")


def main():
    """CLI 인자를 파싱하고 선택한 서브커맨드를 실행합니다."""
    parser = argparse.ArgumentParser(
        description="🍓 딸기 성숙도 분류 프레임워크",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  # 전체 파이프라인 한 번에 실행 (권장)
  python main.py train_all

  # 단계별 실행
  python main.py prepare
  python main.py train_det
  python main.py train_cls
  python main.py inference --image test.jpg --det_weights checkpoints/best_detection_model.pth --cls_weights checkpoints/best_classification_model.pth
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="실행할 커맨드 선택")

    # 1) prepare: 데이터 병합 및 패치 추출
    p_prep = subparsers.add_parser("prepare", help="두 데이터셋 병합 및 학습 데이터 준비")
    p_prep.add_argument('--seed', type=int, default=42)
    p_prep.add_argument(
        "--random_dir",
        default=DEFAULT_RANDOM_DIR,
        help=f"strawberry_img_random 폴더 경로 (기본값: {DEFAULT_RANDOM_DIR})",
    )
    p_prep.add_argument(
        "--tagged_dir",
        default=DEFAULT_TAGGED_DIR,
        help=f"strawberry_img_tagged 폴더 경로 (기본값: {DEFAULT_TAGGED_DIR})",
    )
    p_prep.add_argument(
        "--output_dir",
        default=DEFAULT_PREPARED_DIR,
        help=f"결과물 저장 폴더 (기본값: {DEFAULT_PREPARED_DIR})",
    )

    # 2) train_det: 탐지 모델 학습
    p_det = subparsers.add_parser("train_det", help="Detection 모델(Faster R-CNN) 학습")
    p_det.add_argument(
        "--data_dir",
        default=DEFAULT_RANDOM_DIR,
        help=f"원본 이미지 폴더 (기본값: {DEFAULT_RANDOM_DIR})",
    )
    p_det.add_argument(
        "--anno_file",
        default=DEFAULT_ANNO_FILE,
        help=f"COCO JSON 어노테이션 파일 (기본값: {DEFAULT_ANNO_FILE})",
    )
    p_det.add_argument("--epochs", type=int, default=30)
    p_det.add_argument("--batch_size", type=int, default=2)
    p_det.add_argument("--lr", type=float, default=0.005)
    p_det.add_argument("--save_dir", default=DEFAULT_CHECKPOINT_DIR)

    # 3) train_cls: 분류 모델 학습
    p_cls = subparsers.add_parser("train_cls", help="Classification 모델(DenseNet-121) 학습")
    p_cls.add_argument(
        "--data_dir",
        default=DEFAULT_PATCH_DIR,
        help=f"패치 이미지 폴더 (기본값: {DEFAULT_PATCH_DIR})",
    )
    p_cls.add_argument(
        "--csv_file",
        default=DEFAULT_CSV_FILE,
        help=f"라벨 CSV 파일 (기본값: {DEFAULT_CSV_FILE})",
    )
    p_cls.add_argument("--epochs", type=int, default=30)
    p_cls.add_argument("--batch_size", type=int, default=16)
    p_cls.add_argument("--lr", type=float, default=0.0001)
    p_cls.add_argument("--save_dir", default=DEFAULT_CHECKPOINT_DIR)
    p_cls.add_argument('--init_weights', help='파인튜닝 시작 가중치 (별도 save_dir 지정 필요)')
    p_cls.add_argument('--label_smoothing', type=float, default=0.0)
    p_cls.add_argument('--crop_jitter', action='store_true')
    p_cls.add_argument('--patience', type=int, default=0, help='조기 종료 허용 에폭 (0이면 비활성화)')

    # 4) train_all: 전체 파이프라인 실행
    p_all = subparsers.add_parser(
        "train_all",
        help="전체 파이프라인 (prepare → train_det → train_cls) 자동 실행",
    )
    p_all.add_argument("--random_dir", default=DEFAULT_RANDOM_DIR)
    p_all.add_argument("--tagged_dir", default=DEFAULT_TAGGED_DIR)
    p_all.add_argument("--output_dir", default=DEFAULT_PREPARED_DIR)
    p_all.add_argument("--save_dir", default=DEFAULT_CHECKPOINT_DIR)
    p_all.add_argument(
        "--force_prepare",
        action="store_true",
        help="이미 준비된 데이터셋이 있어도 강제로 다시 prepare를 실행합니다.",
    )
    p_all.add_argument(
        "--no_amp",
        action="store_true",
        help="AMP(FP16 혼합 정밀도)를 비활성화합니다. GPU 메모리가 충분할 때 사용",
    )
    p_all.add_argument(
        "--det_accum",
        type=int,
        default=4,
        help="Detection 그래디언트 축적 스텝 수 (실질 배치 = det_batch × det_accum)",
    )
    p_all.add_argument(
        "--cls_accum",
        type=int,
        default=2,
        help="Classification 그래디언트 축적 스텝 수",
    )
    p_all.add_argument("--det_epochs", type=int, default=30)
    p_all.add_argument("--det_batch", type=int, default=2, help="OOM 발생 시 1로 줄이세요")
    p_all.add_argument("--det_lr", type=float, default=0.005)
    p_all.add_argument("--cls_epochs", type=int, default=30)
    p_all.add_argument("--cls_batch", type=int, default=16, help="OOM 발생 시 8로 줄이세요")
    p_all.add_argument("--cls_lr", type=float, default=0.0001)

    # 학습 커맨드 공통 옵션 일괄 등록
    for training_parser in (p_det, p_cls, p_all):
        training_parser.add_argument('--no_xlsx', action='store_true')
        training_parser.add_argument('--seed', type=int, default=42)
        training_parser.add_argument('--num_workers', type=int, default=0)

    for training_parser, accumulation in ((p_det, 4), (p_cls, 2)):
        training_parser.add_argument('--accum_steps', type=int, default=accumulation)
        training_parser.add_argument('--no_amp', action='store_true')

    # 5) evaluate: 검증/테스트 분할 성능 평가
    p_eval = subparsers.add_parser(
        'evaluate',
        help='검증/테스트 분할에서 탐지 및 End-to-End 성숙도 성능 평가',
    )
    p_eval.add_argument('--anno_file', default=DEFAULT_ANNO_FILE)
    p_eval.add_argument('--data_dir', default=DEFAULT_PREPARED_DIR)
    p_eval.add_argument('--det_weights', required=True)
    p_eval.add_argument('--cls_weights', default=None)
    p_eval.add_argument('--split', choices=['val', 'test'], default='test')
    p_eval.add_argument('--seed', type=int, default=42)
    p_eval.add_argument('--threshold', type=float, default=0.5)
    p_eval.add_argument('--output', default='checkpoints/evaluation_test.json')
    p_eval.add_argument('--cls_tta', action='store_true')
    p_eval.add_argument('--det_min_size', type=int)
    p_eval.add_argument('--report_dir', default=None)
    p_eval.add_argument('--no_xlsx', action='store_true')

    # 6) report: 저장된 로그에서 리포트 생성
    p_report = subparsers.add_parser(
        'report',
        help='저장된 학습/평가 로그에서 PNG/SVG/CSV/XLSX 리포트 생성',
    )
    p_report.add_argument('--checkpoint_dir', default=DEFAULT_CHECKPOINT_DIR)
    p_report.add_argument('--classification_dir')
    p_report.add_argument('--evaluation_file')
    p_report.add_argument('--output_dir', default=None)
    p_report.add_argument('--no_xlsx', action='store_true')
    p_report.add_argument('--comparison_file')

    # 7) inference: 단일 이미지 추론
    p_inf = subparsers.add_parser("inference", help="학습된 모델로 이미지 추론")
    p_inf.add_argument("--image", type=str, required=True, help="입력 이미지 경로")
    p_inf.add_argument("--det_weights", type=str, default="", help="Detection 모델 가중치 경로")
    p_inf.add_argument("--cls_weights", type=str, default="", help="Classification 모델 가중치 경로")
    p_inf.add_argument("--output", type=str, default="output.jpg", help="결과 이미지 저장 경로")
    p_inf.add_argument("--threshold", type=float, default=0.5, help="탐지 신뢰도 임계값")
    p_inf.add_argument('--cls_tta', action='store_true')
    p_inf.add_argument('--det_min_size', type=int)
    p_inf.add_argument(
        '--maturity_threshold',
        type=float,
        help='결합 점수(탐지 점수 × 분류 확률) 필터링 임계값',
    )

    args = parser.parse_args()

    # 선택된 커맨드 실행
    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "train_det":
        cmd_train_det(args)
    elif args.command == "train_cls":
        cmd_train_cls(args)
    elif args.command == "train_all":
        cmd_train_all(args)
    elif args.command == 'evaluate':
        from evaluation import evaluate_pipeline
        from report_metrics import generate_report

        evaluate_pipeline(
            args.anno_file,
            args.data_dir,
            args.det_weights,
            args.cls_weights,
            args.split,
            args.seed,
            args.threshold,
            args.output,
            cls_tta=args.cls_tta,
            det_min_size=args.det_min_size,
        )

        # 평가가 끝나면 해당 평가 결과로 리포트도 자동 생성
        det_dir = os.path.dirname(args.det_weights) or '.'
        report_dir = args.report_dir or os.path.join(os.path.dirname(args.output), 'reports')
        cls_dir = os.path.dirname(args.cls_weights) if args.cls_weights else None
        generate_report(
            det_dir,
            report_dir,
            args.output,
            cls_dir,
            export_xlsx=not args.no_xlsx,
        )
    elif args.command == 'report':
        from report_metrics import generate_report

        generate_report(
            args.checkpoint_dir,
            args.output_dir,
            args.evaluation_file,
            args.classification_dir,
            not args.no_xlsx,
            args.comparison_file,
        )
    elif args.command == "inference":
        cmd_inference(args)
    else:
        parser.print_help()

    # 학습 커맨드 완료 후 체크포인트 폴더에 학습 곡선/요약 리포트 자동 생성
    if args.command in ('train_det', 'train_cls', 'train_all'):
        from report_metrics import generate_report

        generate_report(args.save_dir, export_xlsx=not args.no_xlsx)


if __name__ == "__main__":
    main()
