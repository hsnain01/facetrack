"""Main entry point for the Face Recognition Attendance System."""

import os

# Configure a writable Matplotlib cache directory before importing ML modules
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_BASE_DIR, "data", ".mplcache"))

import argparse
import importlib
import inspect
import logging
import signal
import sys
import threading

from config import Config
from utils.crypto import generate_key, load_key

logger = logging.getLogger("face_attendance")
_server_instance = None
_shutdown_started = threading.Event()


def parse_args():
    """Parse command-line arguments for running the Flask server."""
    parser = argparse.ArgumentParser(
        description="Run the Face Recognition Attendance System server."
    )
    parser.add_argument(
        "--host",
        type=str,
        default=Config.HOST,
        help=f"Host address to bind the server to (default: {Config.HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=Config.PORT,
        help=f"Port number to listen on (default: {Config.PORT})",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Flask debug mode",
    )
    return parser.parse_args()


def setup_logging(log_file: str, debug: bool = False) -> None:
    """Configure console and file logging."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if not root_logger.handlers:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


def ensure_directories(config_cls=Config) -> None:
    """Create all required data, model, upload, and log directories if missing."""
    directories = [
        os.path.join(config_cls.BASE_DIR, "data"),
        os.path.join(config_cls.BASE_DIR, "data", ".mplcache"),
        config_cls.ENROLLMENT_DIR,
        config_cls.EMBEDDING_DIR,
        os.path.join(config_cls.BASE_DIR, "data", "test"),
        os.path.join(config_cls.BASE_DIR, "data", "spoof"),
        config_cls.UPLOAD_FOLDER,
        config_cls.ENROLLMENT_FOLDER,
        config_cls.ATTENDANCE_UPLOAD_FOLDER,
        config_cls.FLAGGED_UPLOAD_FOLDER,
        config_cls.MEDIAPIPE_MODEL_DIR,
        os.path.dirname(config_cls.DATABASE_PATH),
        os.path.dirname(config_cls.ENCRYPTION_KEY_PATH),
        os.path.dirname(config_cls.LOG_FILE),
    ]
    for directory in directories:
        if directory:
            os.makedirs(directory, exist_ok=True)


def ensure_encryption_key(key_path: str) -> bytes:
    """Load an existing Fernet encryption key or generate a new one."""
    if os.path.exists(key_path):
        try:
            key = load_key(key_path)
            logger.info("Loaded existing encryption key from %s.", key_path)
            return key
        except ValueError:
            pass
    key = generate_key(key_path)
    logger.info("Generated new encryption key at %s.", key_path)
    return key


def create_flask_app(config_cls=Config):
    """Create and return the configured Flask application instance."""
    app_module = importlib.import_module("app")
    create_app_fn = getattr(app_module, "create_app", None)
    if callable(create_app_fn):
        sig = inspect.signature(create_app_fn)
        if sig.parameters:
            return create_app_fn(config_cls)
        return create_app_fn()
    raise RuntimeError("Could not locate create_app() in the 'app' package.")


def _handle_shutdown_signal(signum, _frame) -> None:
    sig_name = signal.Signals(signum).name
    logger.info("Received %s signal. Initiating graceful shutdown...", sig_name)

    if _server_instance is not None:
        if not _shutdown_started.is_set():
            _shutdown_started.set()
            threading.Thread(
                target=_server_instance.shutdown,
                daemon=True,
                name="server-shutdown",
            ).start()
        return
    raise SystemExit(0)


def register_signal_handlers() -> None:
    signal.signal(signal.SIGINT, _handle_shutdown_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_shutdown_signal)


def main() -> int:
    args = parse_args()

    ensure_directories(Config)
    setup_logging(Config.LOG_FILE, debug=args.debug)
    register_signal_handlers()

    ensure_encryption_key(Config.ENCRYPTION_KEY_PATH)

    flask_app = create_flask_app(Config)
    logger.info(
        "Starting Face Recognition Attendance System on http://%s:%d (debug=%s)",
        args.host,
        args.port,
        args.debug,
    )

    if args.debug:
        flask_app.run(
            host=args.host,
            port=args.port,
            debug=True,
            use_reloader=False,  # Avoid double-loading ONNX/MediaPipe models in debug mode
        )
    else:
        from werkzeug.serving import make_server

        global _server_instance
        _server_instance = make_server(
            args.host,
            args.port,
            flask_app,
            threaded=True,
        )
        try:
            _server_instance.serve_forever()
        except (SystemExit, KeyboardInterrupt):
            logger.info("Shutting down server...")
        finally:
            if _server_instance is not None:
                _server_instance.server_close()
                _server_instance = None
            logger.info("Server stopped cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
