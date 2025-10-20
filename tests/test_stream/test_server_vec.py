#!/usr/bin/env python3
"""
gRPC server for ArmEnv streaming service
"""

import argparse
import logging
from pathlib import Path

from parnassus.commands.app import serve as cli_serve


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="ArmEnv Vector gRPC Streaming Server")
    parser.add_argument(
        "--port", type=int, default=50051, help="Server port (default: 50051)"
    )
    parser.add_argument(
        "--max-workers", type=int, default=10, help="Max worker threads (default: 10)"
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Log level (default: INFO)",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=4,
        help="Number of vectorized environments",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML configuration path",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    config_path = Path(args.config) if args.config is not None else None

    cli_serve(
        port=args.port,
        max_workers=args.max_workers,
        log_level=args.log_level,
        config_path=config_path,
        vectorized=True,
        num_envs=args.num_envs,
    )


if __name__ == "__main__":
    main()
