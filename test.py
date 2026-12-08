"""현재 Python 환경에서 PyTorch CUDA(GPU)가 정상 인식되는지 확인하는 간단 스크립트."""

import torch


def main():
    available = torch.cuda.is_available()

    print(available)
    print(torch.cuda.device_count())

    if available:
        print(torch.cuda.get_device_name(0))
    else:
        print("CUDA is not available")


if __name__ == "__main__":
    main()
