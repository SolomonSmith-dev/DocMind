"""Settings stay strict: an unknown DOCMIND_ key in `.env` stops boot and names
the key. After ticket 48 that includes the removed DOCMIND_ADMIN_PASSWORD and
DOCMIND_DEMO_PASSWORD, so an upgrade must delete those two lines."""

import pytest
from pydantic import ValidationError

from docmind.config import Settings


def test_a_stale_env_file_with_the_removed_passwords_names_them(tmp_path):
    env_file = tmp_path / "old.env"
    env_file.write_text(
        "DOCMIND_ADMIN_PASSWORD=old-admin\nDOCMIND_DEMO_PASSWORD=old-demo\n", "utf-8"
    )
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=env_file)
    text = str(caught.value)
    assert "docmind_admin_password" in text and "docmind_demo_password" in text


def test_an_env_file_without_them_loads(tmp_path):
    env_file = tmp_path / "new.env"
    env_file.write_text("DOCMIND_JWT_SECRET_KEY=" + "k" * 40 + "\n", "utf-8")
    assert Settings(_env_file=env_file).jwt_secret_key == "k" * 40
