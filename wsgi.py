"""Production WSGI entrypoint for Gunicorn / cloud container deployments."""

import os

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_BASE_DIR, "data", ".mplcache"))

from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config
from run import create_flask_app, ensure_directories, ensure_encryption_key, setup_logging

ensure_directories(Config)
setup_logging(Config.LOG_FILE, debug=False)
ensure_encryption_key(Config.ENCRYPTION_KEY_PATH)

app = create_flask_app(Config)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)  # type: ignore[method-assign]
