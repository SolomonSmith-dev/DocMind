"""T12: static checks of the field deploy files. No Docker daemon is needed."""

import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "field" / "deploy" / "keycloak"
COMPOSE = "docker-compose.field.yml"
INGEST_DOCKERFILE = "field/deploy/Dockerfile.ingest"
# The local demo on one Mac: an override, a demo env file and a start script.
LOCAL_COMPOSE = "docker-compose.field.local.yml"
LOCAL_ENV = "field/deploy/local/demo.env"
LOCAL_SCRIPT = "field/deploy/local/demo.sh"
LOCAL_URL = "http://localhost:8080"
# Design Part 1 Section 7: the mem_limit of each standing service, in MB.
STANDING = {"web": 128, "api": 1536, "chromadb": 768, "keycloak": 1024}
EXACT_TAG = re.compile(r":\d+\.\d+\.\d+(-[a-z]+)?$")
API_ENV = {
    "DOCMIND_FIELD_MODE": "true",
    "DOCMIND_CHROMA_HOST": "chromadb",
    "DOCMIND_CHROMA_PORT": "8000",
    "DOCMIND_CHROMA_PERSIST_DIR": "",
    "DOCMIND_INGEST_REPORT_PATH": "/app/field_data/ingest-report.json",
    "DOCMIND_CORPUS_MANIFEST_PATH": "/app/field_data/manifest.json",
    "DOCMIND_OIDC_ISSUER_URL": "https://${TAILSCALE_FQDN}/auth/realms/harbor-ridge",
    "DOCMIND_OIDC_JWKS_URL": (
        "http://keycloak:8080/auth/realms/harbor-ridge/protocol/openid-connect/certs"
    ),
    "DOCMIND_OIDC_AUDIENCE": "docmind-api",
    "DOCMIND_OIDC_CLIENT_ID": "docmind-web",
    "DOCMIND_OIDC_REDIRECT_PATH": "/oidc/callback",
    "DOCMIND_ENABLE_RERANK": "false",
    "DOCMIND_OLLAMA_BASE_URL": "http://${MAC_MINI_TAILSCALE_IP}:11434",
    "DOCMIND_OLLAMA_MODEL": "qwen3:14b",
    "DOCMIND_CORS_ORIGINS": '["https://${TAILSCALE_FQDN}"]',
}


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _rules(rel: str) -> list[str]:
    """The lines of a file that are not blank and not a comment."""
    lines = (line.strip() for line in _text(rel).splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def _plain(value: str) -> str:
    """Turn ``${NAME:?message}`` into ``${NAME}``."""
    return re.sub(r"\$\{(\w+):\?[^}]*\}", r"${\1}", value)


@pytest.fixture(scope="module")
def services() -> dict:
    return yaml.safe_load(_text(COMPOSE))["services"]


def test_compose_field_pins_all_images_and_exposes_only_loopback_web(services):
    images = [service["image"] for service in services.values() if "image" in service]
    for dockerfile in ("Dockerfile", "web/Dockerfile", INGEST_DOCKERFILE):
        images += re.findall(r"^FROM (\S+)", _text(dockerfile), re.MULTILINE)
    assert len(images) == 6
    for image in images:
        assert EXACT_TAG.search(image), f"{image} has no exact version tag"

    dependencies = tomllib.loads(_text("pyproject.toml"))["project"]["dependencies"]
    client_pin = next(d for d in dependencies if d.startswith("chromadb=="))
    server_tag = services["chromadb"]["image"].split(":")[1]
    assert server_tag == client_pin.split("==")[1]

    ports = {name: s["ports"] for name, s in services.items() if "ports" in s}
    assert ports == {"web": ["127.0.0.1:8080:80"]}
    assert "0.0.0.0" not in _text(COMPOSE)


def test_compose_field_omits_ollama_and_uses_chroma_v2_heartbeat(services):
    assert set(services) == {*STANDING, "ingest"}
    assert "ollama/ollama" not in _text(COMPOSE)

    probes = {
        "chromadb": ("/dev/tcp/127.0.0.1/8000", "GET /api/v2/heartbeat "),
        # The management port takes the /auth prefix of --http-relative-path.
        "keycloak": ("/dev/tcp/127.0.0.1/9000", "GET /auth/health/ready "),
    }
    for name, (socket, request) in probes.items():
        test = services[name]["healthcheck"]["test"]
        assert test[:3] == ["CMD", "bash", "-c"]
        assert socket in test[3]
        assert request in test[3]
        # A single "$" is filled in by Compose, and the probe then tests nothing.
        assert "$" not in test[3].replace("$$status", "")
    # Chroma 1.x keeps its data in /data. Another path loses it on "down".
    assert services["chromadb"]["volumes"] == ["chroma_data:/data"]


def test_compose_field_sets_http_enabled_bootstrap_admin_and_nonsecret_api_env_vars(
    services,
):
    keycloak = services["keycloak"]
    for flag in (
        "start",
        "--import-realm",
        "--http-enabled=true",
        "--http-relative-path=/auth",
        "--proxy-headers=xforwarded",
        "--hostname=https://${TAILSCALE_FQDN}/auth",
    ):
        assert flag in keycloak["command"]
    keycloak_env = {k: _plain(v) for k, v in keycloak["environment"].items()}
    assert keycloak_env == {
        "KC_BOOTSTRAP_ADMIN_USERNAME": "${KC_BOOTSTRAP_ADMIN_USERNAME}",
        "KC_BOOTSTRAP_ADMIN_PASSWORD": "${KC_BOOTSTRAP_ADMIN_PASSWORD}",
        "KC_DB": "dev-file",
        "KC_HEALTH_ENABLED": "true",
        "JAVA_OPTS_APPEND": "-Xms256m -Xmx512m -XX:MaxMetaspaceSize=192m",
    }
    assert keycloak["volumes"] == [
        "keycloak_data:/opt/keycloak/data",
        "./field/deploy/keycloak/.rendered/harbor-ridge-realm.json"
        ":/opt/keycloak/data/import/harbor-ridge-realm.json:ro",
    ]

    api_env = services["api"]["environment"]
    assert {k: _plain(v) for k, v in api_env.items()} == API_ENV
    secret = re.compile("PASSWORD|SECRET|DOCTOR|KC_|API_KEY")
    assert not [k for k, v in api_env.items() if secret.search(k + v)]
    # Without --env-file the two host values are empty, so both are required.
    assert "${TAILSCALE_FQDN:?" in api_env["DOCMIND_OIDC_ISSUER_URL"]
    assert "${MAC_MINI_TAILSCALE_IP:?" in api_env["DOCMIND_OLLAMA_BASE_URL"]


def test_compose_field_defines_ingest_profile_and_nginx_read_timeout(services):
    ingest = services["ingest"]
    assert ingest["profiles"] == ["ingest"]
    assert ingest["build"] == {"context": ".", "dockerfile": INGEST_DOCKERFILE}
    # Writable: the corpus is built inside this container, not on the host.
    assert ingest["volumes"] == ["./field_data:/out"]
    assert services["api"]["volumes"] == ["./field_data:/app/field_data:ro"]

    nginx = _text("field/deploy/nginx.field.conf")
    api_block = re.search(r"location /api/ \{(.*?)\}", nginx, re.DOTALL).group(1)
    assert "proxy_read_timeout 120s;" in api_block


def test_compose_field_mounts_field_nginx_leaving_default_nginx_intact(services):
    mount = "./field/deploy/nginx.field.conf:/etc/nginx/conf.d/default.conf:ro"
    assert services["web"]["volumes"] == [mount]

    field_conf = _text("field/deploy/nginx.field.conf")
    for line in (
        "try_files $uri $uri/ /index.html;",
        "proxy_pass http://keycloak:8080/auth/;",
        "proxy_set_header X-Forwarded-Proto https;",
        "proxy_set_header X-Forwarded-Host $host;",
        "proxy_buffer_size 128k;",
        "proxy_buffers 4 256k;",
    ):
        assert line in field_conf
    assert field_conf.count("proxy_pass http://api:8000;") == 2  # /api/ and /health

    # The default files still start with no Keycloak.
    assert "keycloak" not in _text("web/nginx.conf")
    assert "keycloak" not in _text("docker-compose.yml")
    assert "COPY nginx.conf /etc/nginx/conf.d/default.conf" in _text("web/Dockerfile")


def test_compose_field_memory_limits_under_ceiling(services):
    limits = {
        name: int(service["mem_limit"].removesuffix("m"))
        for name, service in services.items()
    }
    assert {name: limits[name] for name in STANDING} == STANDING
    assert limits["ingest"] == 1536
    # 700 MB is the design estimate for Debian, Docker and Tailscale.
    assert 700 + sum(limits[name] for name in STANDING) < 5500


def test_dockerfile_uses_cpu_index_url_and_copies_field_before_install():
    for rel in ("Dockerfile", INGEST_DOCKERFILE):
        code = "\n".join(_rules(rel))
        assert "--index-url https://download.pytorch.org/whl/cpu torch" in code
        assert "--extra-index-url" not in code
        assert code.count("pip install") == 2  # torch, then the project
        for copy in ("COPY pyproject.toml .", "COPY src/ src/", "COPY field/ field/"):
            assert -1 < code.find(copy) < code.index("pip install")
        for setting in (
            "HF_HOME=/app/.cache/huggingface",
            "HF_HUB_OFFLINE=1",
            "TRANSFORMERS_OFFLINE=1",
            "SentenceTransformer('all-MiniLM-L6-v2')",
        ):
            assert setting in code

    api = "\n".join(_rules("Dockerfile"))
    assert re.search(r"pip install --no-cache-dir \.$", api, re.MULTILINE)
    assert not re.search(r"\[(ocr|anthropic|dev)\]", api)
    assert "tesseract" not in api
    assert "ghostscript" not in api
    assert '"--workers", "1"' in api
    assert 'pip install --no-cache-dir ".[ocr]"' in _text(INGEST_DOCKERFILE)

    web = _text("web/Dockerfile")
    assert "COPY package.json package-lock.json ./" in web
    assert "RUN npm ci" in web


def test_field_api_and_ingest_do_not_run_as_root(services):
    # Review round 2. Both images hold the user docmind with uid 1000.
    for rel in ("Dockerfile", INGEST_DOCKERFILE):
        assert "RUN useradd --create-home --uid 1000 docmind \\" in _rules(rel)
    # The api image ends as docmind too (issue 46), so the default compose file
    # runs it as non-root. The field compose file names the user as well.
    api_users = [rule for rule in _rules("Dockerfile") if rule.startswith("USER")]
    assert api_users == ["USER docmind"]
    assert services["api"]["user"] == "docmind"
    # The ingest image switches before it stores the model, so the user owns it.
    ingest = _rules(INGEST_DOCKERFILE)
    model = next(i for i, rule in enumerate(ingest) if "SentenceTransformer(" in rule)
    assert ingest.index("USER docmind") < model
    # The ingest user writes to ./field_data, so both guides make it first.
    for rel in ("field/SOLOMON.md", "field/handover/RUNBOOK.md"):
        assert "`mkdir -p field_data`" in _text(rel)
        assert "`sudo chown 1000:1000 field_data`" in _text(rel)


def test_dockerfile_ingest_installs_ocr_system_packages():
    # F2: ocrmypdf needs the ghostscript binary and the English tesseract data.
    code = "\n".join(_rules(INGEST_DOCKERFILE))
    packages = re.search(r"apt-get install(.*?)&&", code, re.DOTALL).group(1).split()
    for package in ("libmagic1", "tesseract-ocr", "tesseract-ocr-eng", "ghostscript"):
        assert package in packages


def test_every_field_compose_command_passes_env_file():
    # F1: without --env-file, Compose fills the host name and the model address
    # with empty strings.
    env_file = re.compile(r'--env-file (\.env\.field|"\$env_field")(\s|$)')
    for rel in (
        "field/SOLOMON.md",
        "field/deploy/keycloak/bootstrap-credentials.sh",
        COMPOSE,
    ):
        commands = [
            line
            for line in _text(rel).splitlines()
            if "docker compose" in line and "docker-compose.field.yml" in line
        ]
        assert commands, f"{rel} has no field compose command"
        for command in commands:
            assert env_file.search(command), f"{rel}: {command}"


def test_solomon_builds_the_corpus_inside_the_ingest_container():
    # F4: the server has no Python packages for make_corpus.py.
    solomon = _text("field/SOLOMON.md")
    run = "--profile ingest run --rm ingest "
    assert (
        run + "python /app/field/corpus/make_corpus.py --seed 42"
        " --output-dir /out/files --vendored-dir /app/field/corpus/vendored"
    ) in solomon
    assert (
        run + "field-ingest --corpus-dir /out/files --manifest /out/manifest.json"
        " --rules /app/field/access-rules.yaml --report /out/ingest-report.json"
        " --chroma-host chromadb --chroma-port 8000 --reset-collection"
    ) in solomon
    # The image must hold the 3 public PDFs that the generator reads.
    assert not [rule for rule in _rules(".dockerignore") if "vendored" in rule]


def test_ignore_files_keep_secrets_and_generated_data_out():
    generated = ["field/deploy/keycloak/.rendered/", "field_data/"]
    assert set(generated + [".env.field", ".env.doctor"]) <= set(_rules(".gitignore"))
    assert set(
        generated + ["**/.env*", ".git/", "field/corpus/files/", "field/.chroma_local/"]
    ) <= set(_rules(".dockerignore"))


def test_render_realm_replaces_every_placeholder(tmp_path):
    # F10: the placeholder in the realm file is __TAILSCALE_FQDN__.
    realm = _text("field/deploy/keycloak/harbor-ridge-realm.json")
    assert realm.count("__TAILSCALE_FQDN__") == 3
    assert "${TAILSCALE_FQDN}" not in realm
    assert "/oidc/callback" in realm
    assert "post.logout.redirect.uris" in realm

    for name in ("render-realm.sh", "harbor-ridge-realm.json"):
        shutil.copy(SCRIPTS / name, tmp_path / name)
    env_file = tmp_path / "field.env"
    command = ["sh", str(tmp_path / "render-realm.sh"), str(env_file)]

    env_file.write_text("TAILSCALE_FQDN=field.example.test\n", encoding="utf-8")
    subprocess.run(command, check=True, capture_output=True)
    rendered = (tmp_path / ".rendered" / "harbor-ridge-realm.json").read_text()
    assert rendered == realm.replace("__TAILSCALE_FQDN__", "field.example.test")
    assert json.loads(rendered)["realm"] == "harbor-ridge"

    # A value that is not a bare host name must not reach sed.
    env_file.write_text("TAILSCALE_FQDN=https://field.example.test/\n")
    assert subprocess.run(command, capture_output=True).returncode == 1


def _bootstrap(folder: Path, probe_password: str) -> tuple[int, str, str]:
    """Run bootstrap-credentials.sh with a fake docker. Return code, output, argv."""
    (folder / "bin").mkdir(parents=True)
    argv_log = folder / "docker-argv.log"
    fake_docker = folder / "bin" / "docker"
    fake_docker.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > '{argv_log}'\n")
    fake_docker.chmod(0o755)
    field_env = folder / "field.env"
    field_env.write_text(
        "HARBOR_RIDGE_MAYA_PASSWORD=dummy-maya\n"
        "HARBOR_RIDGE_DEVON_PASSWORD=dummy-devon\n"
        "HARBOR_RIDGE_CARLOS_PASSWORD=dummy-carlos\n"
    )
    doctor_env = folder / "doctor.env"
    doctor_env.write_text(
        "DOCMIND_DOCTOR_CLIENT_SECRET=dummy-client\n"
        f"DOCMIND_DOCTOR_PROBE_PASSWORD={probe_password}\n"
    )
    result = subprocess.run(
        ["sh", str(SCRIPTS / "bootstrap-credentials.sh"), field_env, doctor_env],
        env={"PATH": f"{folder / 'bin'}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    argv = argv_log.read_text() if argv_log.exists() else ""
    return result.returncode, result.stdout + result.stderr, argv


def test_bootstrap_credentials_stops_when_the_two_devon_passwords_differ(tmp_path):
    # F6: Devon's password is in both secret files, under two names.
    code, output, argv = _bootstrap(tmp_path / "differ", "dummy-other")
    assert code == 1
    assert "HARBOR_RIDGE_DEVON_PASSWORD" in output
    assert "DOCMIND_DOCTOR_PROBE_PASSWORD" in output
    assert argv == ""  # docker did not run, so Keycloak was not changed
    assert "dummy-" not in output

    code, output, argv = _bootstrap(tmp_path / "same", "dummy-devon")
    assert code == 0, output
    for word in ("compose", "--env-file", "exec", "-T", "keycloak"):
        assert word in argv.splitlines()
    # Each secret goes by name. No value is printed or put on the command line.
    assert "dummy-" not in output + argv

    for name in ("bootstrap-credentials.sh", "render-realm.sh"):
        script = _rules(f"field/deploy/keycloak/{name}")
        assert "set -eu" in script
        assert "set -x" not in script


def test_local_demo_override_binds_loopback_only_and_marks_demo_values(services):
    local = yaml.safe_load(_text(LOCAL_COMPOSE))["services"]
    # The override opens no port and no host network. So the one host port of
    # the base file, on 127.0.0.1, is the only way in.
    assert set(local) == {"api", "keycloak", "ingest"}
    for service in local.values():
        assert not {"ports", "network_mode", "expose"} & set(service)
    ports = [port for service in services.values() for port in service.get("ports", [])]
    assert ports == ["127.0.0.1:8080:80"]
    for rel in (LOCAL_COMPOSE, LOCAL_ENV, LOCAL_SCRIPT):
        assert "0.0.0.0" not in _text(rel)

    # The browser, the api and Keycloak use one address.
    assert local["api"]["environment"] == {
        "DOCMIND_OIDC_ISSUER_URL": f"{LOCAL_URL}/auth/realms/harbor-ridge",
        "DOCMIND_CORS_ORIGINS": f'["{LOCAL_URL}"]',
    }
    base_command = services["keycloak"]["command"]
    assert local["keycloak"]["command"] == [
        *base_command[:-1],
        f"--hostname={LOCAL_URL}/auth",
    ]
    import_path = ":/opt/keycloak/data/import/harbor-ridge-realm.json:ro"
    assert local["keycloak"]["volumes"] == [
        "./field/deploy/keycloak/.rendered/harbor-ridge-realm.local.json" + import_path
    ]
    # The demo has its own data folder. It and a server stack in the same
    # folder never read each other's manifest or ingest report.
    assert local["api"]["volumes"] == ["./field_data/local-demo:/app/field_data:ro"]
    assert local["ingest"] == {"volumes": ["./field_data/local-demo:/out"]}

    # Each password in the demo file is marked as a demo value, and the file
    # says so. The server path never names the demo file.
    env = dict(line.split("=", 1) for line in _rules(LOCAL_ENV))
    assert env["TAILSCALE_FQDN"] == "localhost"
    secret = re.compile("PASSWORD|SECRET")
    values = [value for key, value in env.items() if secret.search(key)]
    assert len(values) == 6
    assert all(value.startswith("demo-") for value in values)
    assert _text(LOCAL_ENV).startswith("# DEMO VALUES ONLY")
    for rel in (COMPOSE, "field/SOLOMON.md", "field/handover/RUNBOOK.md"):
        assert "demo.env" not in _text(rel)
        assert LOCAL_COMPOSE not in _text(rel)


def test_local_demo_script_renders_a_localhost_realm_and_passes_both_files(tmp_path):
    for rel in (
        LOCAL_SCRIPT,
        LOCAL_ENV,
        "field/deploy/keycloak/harbor-ridge-realm.json",
        "field/deploy/keycloak/bootstrap-credentials.sh",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    log = tmp_path / "docker.log"
    (tmp_path / "bin").mkdir()
    fake_docker = tmp_path / "bin" / "docker"
    # One log line for each call: the Compose project name, then the arguments.
    # The kcadm script of the password step has many lines, and only its first
    # line is kept. A call whose arguments hold $FAKE_DOCKER_FAIL fails.
    fake_docker.write_text(
        "#!/bin/sh\n"
        'printf \'%s %s\\n\' "${COMPOSE_PROJECT_NAME:-none}" "$*"'
        f" | head -n 1 >> '{log}'\n"
        'case "$*" in *"${FAKE_DOCKER_FAIL:-@never@}"*) exit 2 ;; esac\n'
    )
    fake_docker.chmod(0o755)
    path = {"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"}

    def run(script: str, *args: str, **env: str) -> tuple[int, list[str]]:
        log.write_text("")
        result = subprocess.run(
            ["sh", str(tmp_path / script), *args],
            env={**path, **env},
            capture_output=True,
            text=True,
        )
        # demo.sh first asks which Compose form this machine has.
        calls = log.read_text().splitlines()
        return result.returncode, [
            call for call in calls if not call.endswith(" compose version")
        ]

    def demo(*args: str, **env: str) -> tuple[int, list[str]]:
        return run(LOCAL_SCRIPT, *args, **env)

    # A folder with a server secret file is a server: nothing starts there.
    server_file = tmp_path / ".env.doctor"
    server_file.write_text("")
    assert demo("up") == (1, [])
    server_file.unlink()

    # A failed ingest leaves no marker, so the next "up" runs the ingest again.
    marker = tmp_path / "field_data" / "local-demo" / ".ingest-ok"
    code, calls = demo("up", FAKE_DOCKER_FAIL="field-ingest")
    assert code == 2 and len(calls) == 4
    assert not marker.exists()

    code, calls = demo("up")
    assert code == 0
    assert marker.is_file()
    # Every call runs in the demo's own Compose project, so the demo users and
    # the demo admin never go into the volumes of a server stack.
    project = "docmind-field-local compose "
    both = (
        f"{project}-f {tmp_path}/{COMPOSE} -f {tmp_path}/{LOCAL_COMPOSE}"
        f" --env-file {tmp_path}/{LOCAL_ENV} "
    )
    # up, the passwords, then the corpus and the ingest.
    assert len(calls) == 4
    assert calls[0] == both + "up -d --build --wait"
    assert calls[1].startswith(
        f"{project}-f {tmp_path}/{COMPOSE} --env-file {tmp_path}/{LOCAL_ENV} exec -T "
    )
    assert calls[2].startswith(both + "--profile ingest run --rm ingest python ")
    assert calls[3].startswith(both + "--profile ingest run --rm ingest field-ingest ")
    assert calls[3].endswith(
        "--chroma-host chromadb --chroma-port 8000 --reset-collection"
    )

    rendered = (
        tmp_path / "field/deploy/keycloak/.rendered/harbor-ridge-realm.local.json"
    )
    client = json.loads(rendered.read_text())["clients"][0]
    assert f"{LOCAL_URL}/oidc/callback" in client["redirectUris"]
    assert LOCAL_URL in client["webOrigins"]
    assert "__TAILSCALE_FQDN__" not in rendered.read_text()
    assert "https://" not in rendered.read_text()

    # The marker means that the index is loaded: no second ingest.
    code, calls = demo("up")
    assert code == 0 and len(calls) == 2

    # No -v: the volumes stay. The profile takes a left-over ingest container.
    assert demo("down") == (0, [both + "--profile ingest down"])
    assert demo("restart")[0] == 2

    # The password script runs one of the two Compose forms and nothing else.
    bootstrap = "field/deploy/keycloak/bootstrap-credentials.sh"
    env_file = str(tmp_path / LOCAL_ENV)
    assert run(bootstrap, env_file, env_file, DOCKER_COMPOSE="echo") == (1, [])
    code, calls = run(bootstrap, env_file, env_file)
    assert code == 0 and len(calls) == 1 and calls[0].startswith("none compose -f ")
