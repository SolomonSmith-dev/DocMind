import os

# Same as tests/__init__.py: the suite runs with the built-in dev secrets.
os.environ.setdefault("DOCMIND_ALLOW_INSECURE_DEFAULTS", "true")
