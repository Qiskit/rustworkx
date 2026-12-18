from pathlib import Path
import tempfile

import nox

nox.options.reuse_existing_virtualenvs = True
nox.options.stop_on_first_error = True

pyproject = nox.project.load_toml("pyproject.toml")

deps = nox.project.dependency_groups(pyproject, "test")
lint_deps = nox.project.dependency_groups(pyproject, "lint")
stubs_deps = nox.project.dependency_groups(pyproject, "stubs")

def install_rustworkx(session):
    session.install(*deps)
    session.install(".[all]", "-c", "constraints.txt")

# We define a common base such that -e test triggers a test with the current
# Python version of the interpreter and -e test_with_version launches
# a test with the specified version of Python.
def base_test(session):
    install_rustworkx(session)
    session.chdir("tests")
    session.run("stestr", "run", *session.posargs)

@nox.session(python=["3"])
def test(session):
    base_test(session)

@nox.session(python=["3"], reuse_venv=False, default=False)
def sdisttest(session):
    with tempfile.TemporaryDirectory() as tmpdir:
        session.install("maturin>=1.9.0,<2.0", "build")
        session.run("python", "-m", "build", "--sdist", "--outdir", tmpdir)
        sdist = next(Path(tmpdir).glob("rustworkx-*.tar.gz"))
        session.install(*deps)
        session.install(f"{sdist}[all]", "-c", "constraints.txt")
    session.chdir("tests")
    session.run("stestr", "run", *session.posargs)

@nox.session(python=["3.10", "3.11", "3.12", "3.13"])
def test_with_version(session):
    base_test(session)

@nox.session(python=["3"])
def lint(session):
    format(session)
    typos(session)
    session.install(*lint_deps)
    session.run("ruff", "check", "rustworkx", "setup.py")
    session.run("cargo", "fmt", "--all", "--", "--check", external=True)
    session.run("python", "tools/find_stray_release_notes.py")

# For uv environments, we keep the virtualenvs separate to avoid conflicts
@nox.session(python=["3"], venv_backend="uv", reuse_venv=False, default=False)
def docs(session):
    session.env["UV_PROJECT_ENVIRONMENT"] = session.virtualenv.location
    session.env["UV_FROZEN"] = "1"
    session.env["MATURIN_PEP517_ARGS"] = "--profile dev"
    session.run("uv", "sync", "--only-group", "docs")
    session.install(".")
    session.run(
        "uv", "run", "--", "python", "-m", "ipykernel", "install", "--user"
    )
    session.run("uv", "run", "jupyter", "kernelspec", "list")
    session.chdir("docs")
    session.run(
        "uv",
        "run",
        "sphinx-build",
        "-W",
        "-d",
        "build/.doctrees",
        "-b",
        "html",
        "source",
        "build/html",
        *session.posargs,
    )

@nox.session(python=["3"], default=False)
def docs_clean(session):
    session.chdir("docs")
    session.run("rm", "-rf", "build", "source/apiref", external=True)

@nox.session(python=["3"])
def format(session):
    session.install(*[d for d in lint_deps if "ruff" in d])
    session.run("ruff", "format", "rustworkx", "tests", *session.posargs)

@nox.session(python=["3"])
def black(session):
    # Legacy black formatting session is aliased
    format(session)

@nox.session(python=["3"])
def typos(session):
    session.install(*[d for d in lint_deps if "typos" in d])
    session.run("typos", "--exclude", "releasenotes")
    session.run("typos", "--no-check-filenames", "releasenotes")

@nox.session(python=["3"])
def stubs(session):
    install_rustworkx(session)
    session.install(*stubs_deps)
    session.chdir("tests")
    session.run("python", "-m", "mypy.stubtest", "--concise", "rustworkx", "--allowlist", "stubs_allowlist.txt")
