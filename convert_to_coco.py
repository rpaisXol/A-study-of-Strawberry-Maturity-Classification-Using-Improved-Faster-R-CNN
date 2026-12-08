"""단일 LabelMe 폴더를 COCO JSON으로 변환하거나 패치를 추출하는 보조 CLI 도구.

핵심 변환·패치 추출 규칙은 data_prepare.py(train_all 파이프라인)와 동일하게 공유합니다.
"""

import argparse
import json
from pathlib import Path

from data_prepare import extract_patches, merge_and_save_coco


def convert_labelme_to_coco(data_dir, output_file):
    """단일 LabelMe 폴더를 COCO JSON 파일로 변환합니다."""
    merge_and_save_coco([(data_dir, Path(data_dir).name)], output_file)


def extract_patches_csv(coco_json_file, image_dir, patch_dir, csv_output_file):
    """COCO JSON의 바운딩 박스를 기준으로 패치 이미지를 크롭하고 labels.csv를 생성합니다."""
    with open(coco_json_file, encoding='utf-8') as source:
        coco = json.load(source)

    # _source_dir 정보가 없는 단일 COCO JSON이라면 지정된 image_dir를 기본 경로로 채움
    for image in coco['images']:
        image.setdefault('_source_dir', image_dir)

    extract_patches(coco['images'], coco['annotations'], patch_dir, csv_output_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='단일 폴더 LabelMe → COCO 변환 및 패치 추출')
    commands = parser.add_subparsers(dest='command', required=True)

    # 서브커맨드 1: LabelMe → COCO 변환
    convert = commands.add_parser('convert', help='LabelMe JSON 폴더를 COCO JSON으로 변환')
    convert.add_argument('--data_dir', required=True)
    convert.add_argument('--output', default='annotations_coco.json')

    # 서브커맨드 2: COCO JSON에서 패치 추출 및 CSV 생성
    extract = commands.add_parser('extract_patches', help='COCO JSON 기준으로 딸기 패치와 CSV 생성')
    extract.add_argument('--coco_json', required=True)
    extract.add_argument('--image_dir', required=True)
    extract.add_argument('--patch_dir', default='patches')
    extract.add_argument('--csv_output', default='labels.csv')

    args = parser.parse_args()

    if args.command == 'convert':
        convert_labelme_to_coco(args.data_dir, args.output)
    else:
        extract_patches_csv(args.coco_json, args.image_dir, args.patch_dir, args.csv_output)
