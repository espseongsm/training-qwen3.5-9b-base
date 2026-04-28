from src.config import parse_args
from src.train import run_training


def main() -> None:
    config = parse_args()
    run_training(config)


if __name__ == "__main__":
    main()
