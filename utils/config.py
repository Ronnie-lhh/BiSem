from pathlib import Path

import yaml


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_args_with_config(parser, required=()):
    parser.add_argument("--config", type=str, default=None)
    config_args, _ = parser.parse_known_args()

    if config_args.config:
        config = load_config(config_args.config)
        valid_keys = {action.dest for action in parser._actions}
        unknown_keys = sorted(set(config) - valid_keys)
        if unknown_keys:
            raise ValueError(f"unknown config keys in {config_args.config}: {unknown_keys}")
        parser.set_defaults(**config)

    args = parser.parse_args()
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        parser.error("missing required arguments: " + ", ".join(f"--{name.replace('_', '-')}" for name in missing))
    return args


def save_config(config, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(vars(config), f, sort_keys=True)
