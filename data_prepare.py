"""데이터셋 준비 모듈 (LabelMe → COCO 변환, 두 데이터셋 병합 및 패치 추출).

두 가지 원본 데이터셋을 통합해 학습용 파일을 생성합니다:
- strawberry_img_random: 라벨 형식 = "red", "green" 등 (단순 클래스명)
- strawberry_img_tagged: 라벨 형식 = "green, 11.5, -1, 0.4" (클래스명 + 측정 수치)
"""

import csv
import json
import os
from glob import glob
from pathlib import Path

from PIL import Image


# 성숙도 문자열(오타/표기 변형 포함)을 0~6 클래스 ID로 매핑
# 별칭도 동일한 ID를 사용해야 기존 가중치와 클래스 순서가 일치합니다.
MATURITY_LABEL_MAP = {
    "flower": 0,
    "small_green": 1,
    "smallgreen": 1,
    "small green": 1,
    "small g": 1,
    "green": 2,
    "white": 3,
    "turning_red": 4,
    "turningred": 4,
    "turning red": 4,
    "red": 5,
    "overripe": 6,
    "over_ripe": 6,
    "over ripe": 6,
}


def parse_label(label_str):
    """라벨 문자열에서 성숙도 클래스명만 정규화해 추출합니다.

    예: tagged 데이터셋의 "green, 11.5, -1, 0.4" → "green"
    """
    return label_str.split(",")[0].strip().lower()


def convert_single_dataset(data_dir, start_image_id=1, start_ann_id=1):
    """하나의 LabelMe 데이터셋 폴더를 COCO 형식 리스트로 변환합니다.

    여러 데이터셋을 병합할 때 ID가 겹치지 않도록 시작 image_id와 ann_id를 인자로 받습니다.

    Returns:
        (images, annotations, next_image_id, next_ann_id) 튜플.
    """
    json_files = sorted(glob(os.path.join(data_dir, "*.json")))
    if not json_files:
        raise FileNotFoundError(f'No LabelMe JSON files in {data_dir}')

    images = []
    annotations = []
    image_id = start_image_id
    ann_id = start_ann_id

    for json_path in json_files:
        with open(json_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as error:
                raise ValueError(f'Invalid LabelMe JSON: {json_path}') from error

        # Windows/Linux 경로 구분자에 상관없이 파일명만 추출
        default_name = os.path.basename(json_path).replace(".json", ".jpg")
        image_filename = data.get("imagePath", default_name)
        image_filename = image_filename.replace("\\", "/").split("/")[-1]

        # LabelMe JSON의 크기 메타데이터가 실제 파일과 다를 수 있어 원본 이미지에서 직접 크기 확인
        with Image.open(os.path.join(data_dir, image_filename)) as source:
            image_width, image_height = source.size

        images.append({
            "id": image_id,
            "file_name": image_filename,
            "height": image_height,
            "width": image_width,
            "_source_dir": os.fspath(data_dir),
        })

        for shape in data.get("shapes", []):
            # 사각형(rectangle) 바운딩 박스 어노테이션만 사용
            if shape.get("shape_type") != "rectangle":
                continue

            raw_label = shape.get("label", "")
            class_name = parse_label(raw_label)

            # 매핑표에 없는 알 수 없는 라벨은 조용히 버리지 않고 즉시 예외 발생
            if class_name not in MATURITY_LABEL_MAP:
                raise ValueError(
                    f"Unknown maturity label {raw_label!r} in {json_path}; "
                    "refusing to silently discard objects"
                )

            # LabelMe 두 꼭짓점 좌표를 이미지 경계 안으로 클리핑한 뒤 COCO [x, y, w, h]로 변환
            points = shape["points"]
            x1 = min(points[0][0], points[1][0])
            y1 = min(points[0][1], points[1][1])
            x2 = max(points[0][0], points[1][0])
            y2 = max(points[0][1], points[1][1])

            x1 = max(0, min(x1, image_width))
            x2 = max(0, min(x2, image_width))
            y1 = max(0, min(y1, image_height))
            y2 = max(0, min(y2, image_height))

            w = x2 - x1
            h = y2 - y1

            if w <= 0 or h <= 0:
                print(f"  [경고] 이미지 경계 적용 후 면적 0인 박스 제외: {json_path}, {points}")
                continue

            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": 1,  # 탐지 모델에서 딸기는 단일 클래스(1)로 취급
                "bbox": [x1, y1, w, h],
                "area": w * h,
                "iscrowd": 0,
                "maturity_class": MATURITY_LABEL_MAP[class_name],
                "maturity_name": class_name,
            })
            ann_id += 1

        image_id += 1

    print(f"  → 이미지 {len(images)}장, 어노테이션 {len(annotations)}개 변환 완료")

    return images, annotations, image_id, ann_id


def merge_and_save_coco(datasets_info, output_json):
    """여러 LabelMe 데이터셋을 ID 충돌 없이 하나로 병합해 COCO JSON으로 저장합니다."""
    all_images = []
    all_annotations = []
    current_image_id = 1
    current_ann_id = 1

    for data_dir, name in datasets_info:
        print(f"\n[{name}] 변환 중: {data_dir}")
        images, annotations, current_image_id, current_ann_id = convert_single_dataset(
            data_dir,
            current_image_id,
            current_ann_id,
        )
        all_images.extend(images)
        all_annotations.extend(annotations)

    categories = [{"id": 1, "name": "strawberry", "supercategory": "fruit"}]
    coco_with_source = {
        "images": all_images,
        "annotations": all_annotations,
        "categories": categories,
    }

    parent_dir = os.path.dirname(output_json) if os.path.dirname(output_json) else "."
    os.makedirs(parent_dir, exist_ok=True)

    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(coco_with_source, f, ensure_ascii=False, indent=2)

    print(f"\n✅ COCO JSON 병합 완료: {output_json}")
    print(f"   총 이미지: {len(all_images)}장 / 총 어노테이션: {len(all_annotations)}개")

    return all_images, all_annotations


def extract_patches(all_images, all_annotations, patch_dir, csv_output):
    """각 바운딩 박스 영역을 크롭해 분류용 패치 이미지와 labels.csv를 생성합니다.

    이미지 단위 데이터 분할(누수 방지)에 활용할 수 있도록 CSV에 image_id를 함께 기록합니다.
    """
    os.makedirs(patch_dir, exist_ok=True)

    id_to_image = {img['id']: img for img in all_images}
    rows = []
    errors = 0
    cached_path = None
    cached_image = None

    for ann in all_annotations:
        img_info = id_to_image[ann['image_id']]
        source_dir = img_info.get('_source_dir', '')
        img_path = os.path.join(source_dir, img_info['file_name'])

        if not os.path.exists(img_path):
            print(f"  [경고] 이미지 없음: {img_path}")
            errors += 1
            continue

        x, y, w, h = ann['bbox']
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)

        try:
            # 같은 이미지 안에 딸기가 여러 개 있을 때 JPEG를 반복 디코딩하지 않도록 캐싱
            if img_path != cached_path:
                with Image.open(img_path) as opened:
                    cached_image = opened.convert("RGB")
                cached_path = img_path

            patch = cached_image.crop((x1, y1, x2, y2))
            patch_filename = f"patch_{ann['id']}.jpg"
            patch.save(os.path.join(patch_dir, patch_filename))

            rows.append({
                "filename": patch_filename,
                "maturity_class": ann['maturity_class'],
                "image_id": ann['image_id'],
                "annotation_id": ann['id'],
            })
        except (OSError, ValueError, KeyError) as e:
            print(f"  [오류] {img_path} 처리 중: {e}")
            errors += 1

    if errors:
        raise RuntimeError(f'{errors} patches failed. Fix image paths/data before training.')

    Path(csv_output).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filename", "maturity_class", "image_id", "annotation_id"]

    with open(csv_output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n✅ 패치 추출 완료!")
    print(f"   저장된 패치: {len(rows)}개")
    print(f"   오류: {errors}개")
    print(f"   패치 폴더: {patch_dir}")
    print(f"   CSV 파일: {csv_output}")


def prepare_dataset(
    random_dir,
    tagged_dir,
    output_dir="dataset_prepared",
    seed=42,
):
    """두 원본 데이터셋을 병합하고 탐지·분류 학습에 필요한 모든 산출물을 생성합니다.

    생성 결과물:
        {output_dir}/combined_annotations.json  ← 탐지(Detection) 학습용 COCO JSON
        {output_dir}/patches/                   ← 분류(Classification) 패치 이미지 폴더
        {output_dir}/labels.csv                 ← 분류(Classification) 라벨 CSV
        {output_dir}/splits.json                ← 이미지 단위 70/15/15 분할 정보

    Args:
        random_dir: strawberry_img_random 폴더 경로.
        tagged_dir: strawberry_img_tagged 폴더 경로.
        output_dir: 전처리 결과물 저장 폴더.
        seed: train/val/test 분할용 난수 시드.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 전처리 도중 중단되었는지 감지하기 위한 임시 마커 파일 생성
    interrupted = Path(output_dir) / '.prepare_incomplete'
    interrupted.touch()

    output_json = os.path.join(output_dir, "combined_annotations.json")
    patch_dir = os.path.join(output_dir, "patches")
    csv_output = os.path.join(output_dir, "labels.csv")

    datasets = [
        (random_dir, "strawberry_img_random"),
        (tagged_dir, "strawberry_img_tagged"),
    ]
    all_images, all_annotations = merge_and_save_coco(datasets, output_json)

    print("\n[패치 추출 중...]")
    extract_patches(all_images, all_annotations, patch_dir, csv_output)

    # 탐지와 분류가 공유할 splits.json을 미리 생성해 확정
    from training_utils import load_splits

    split = load_splits(output_json, seed, allow_incomplete=True)

    # 모든 단계가 정상 완료되었으므로 미완료 마커 삭제
    interrupted.unlink()

    split_counts = {k: len(split[k]) for k in ('train', 'val', 'test')}
    print('Image splits:', split_counts)

    print(f"\n{'=' * 50}")
    print("데이터셋 준비가 모두 완료되었습니다!")
    print(f"  Detection 어노테이션 : {output_json}")
    print(f"  Classification 패치  : {patch_dir}/")
    print(f"  Classification CSV   : {csv_output}")
    print(f"{'=' * 50}")

    return output_json, patch_dir, csv_output
