import argparse


def parse_args_record():
    parser = argparse.ArgumentParser()

    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser.add_argument(
        "--ground_material_usd", type=str, default=None, help="ground material usd path"
    )
    # Do not force object_name, fallback to "Book1" if not provided
    parser.add_argument(
        "--object_name", type=str, default="Book1", help="object name, e.g., Book1"
    )
    parser.add_argument(
        "--data_collection_flag",
        type=str2bool,
        default=False,
        help="data collection flag",
    )
    parser.add_argument(
        "--record_video_flag", type=str2bool, default=False, help="record video flag"
    )
    parser.add_argument(
        "--object_random_init",
        type=str2bool,
        default=False,
        help="randomly initialize object's pose",
    )

    return parser.parse_args()
