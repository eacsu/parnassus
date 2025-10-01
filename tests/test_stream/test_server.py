#!/usr/bin/env python3
"""
gRPC server for ArmEnv streaming service
"""

import argparse
import logging
import signal
import sys
from concurrent import futures

import grpc

from parnassus.protos.arm_stream import arm_stream_pb2_grpc
from parnassus.servers.arm_stream.servicer import ArmEnvServicer


def setup_logging(level: str = "INFO"):
    """设置日志"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def serve(port: int = 50051, max_workers: int = 10):
    """启动 gRPC 服务器"""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))

    # 添加服务
    servicer = ArmEnvServicer()
    arm_stream_pb2_grpc.add_ArmEnvServicer_to_server(servicer, server)

    # 监听端口
    listen_addr = f"[::]:{port}"
    server.add_insecure_port(listen_addr)

    # 启动服务器
    server.start()
    logging.info(f"ArmEnv gRPC server started on {listen_addr}")

    # 优雅关闭处理
    def signal_handler(signum, frame):
        logging.info("Received shutdown signal")
        server.stop(grace=5)
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logging.info("Server interrupted")
    finally:
        server.stop(grace=5)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="ArmEnv gRPC Streaming Server")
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

    args = parser.parse_args()

    setup_logging(args.log_level)

    logging.info(f"Starting ArmEnv gRPC server with config:")
    logging.info(f"  Port: {args.port}")
    logging.info(f"  Max workers: {args.max_workers}")
    logging.info(f"  Log level: {args.log_level}")

    serve(port=args.port, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
