"""One-time reorganization of the repo into folders. Run from the repo folder:

    python migrate.py

    rbml/      the library: config, env, observation*, model*, buffer, ppo
    scripts/   train, check, match_agents, profile_training
    web/       relay, sync_test
    tests/     test_env, test_board_units

Files are moved with `git mv` (history is kept) and their import lines are
rewritten in place (`from config import Config` → `from rbml.config import
Config`), so your own edits stay. Also adds pyproject.toml (so `pip install -e .`
makes `rbml` importable from anywhere) and fixes the few paths that assumed
everything was in one folder. Afterwards: check `git diff`, run
`./setup.sh --no-apt`, commit, and delete this file.
"""
import os
import re
import subprocess
import sys

MOVES = {
    "rbml": ["config.py", "env.py", "observation.py", "observation_layout.py", "model.py",
             "model_flat.py", "model_tokens.py", "buffer.py", "ppo.py"],
    "scripts": ["train.py", "check.py", "match_agents.py", "profile_training.py"],
    "web": ["relay.py", "sync_test.py"],
    "tests": ["test_env.py", "test_board_units.py"],
}
# Modules that now live in the rbml package (riftbound_py: setup.sh links it into rbml/)
LIBRARY_MODULES = [os.path.splitext(name)[0] for name in MOVES["rbml"]] + ["riftbound_py"]
NAMES = "|".join(LIBRARY_MODULES)

PYPROJECT = """\
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "rbml"
version = "0.1.0"
description = "PPO agent for the Riftbound TCG on the alpharune engine"
requires-python = ">=3.10"

[tool.setuptools]
packages = ["rbml"]
"""

# Paths that pointed at "this file's folder" and now need "the repo folder".
PATH_FIXES = {
    "rbml/config.py": [
        ('os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "alpharune")',
         'os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "alpharune")'),
    ],
    "web/relay.py": [
        ("sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # the project folder\n", ""),
        ('    project_folder = os.path.dirname(os.path.abspath(__file__))',
         '    project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))'),
        ("    python relay.py --run", "    python web/relay.py --run"),
    ],
    "web/sync_test.py": [
        ('    project_folder = os.path.dirname(os.path.abspath(__file__))',
         '    project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))'),
        ("    python sync_test.py", "    python web/sync_test.py"),
    ],
}


def run(*command):
    subprocess.run(command, check=True)


def rewrite_imports(path):
    """import env as x → from rbml import env as x;  from env import y → from rbml.env import y"""
    with open(path) as source_file:
        text = source_file.read()
    text = re.sub(rf"^(\s*)import ({NAMES})\b", r"\1from rbml import \2", text, flags=re.M)
    text = re.sub(rf"^(\s*)from ({NAMES}) import ", r"\1from rbml.\2 import ", text, flags=re.M)
    with open(path, "w") as source_file:
        source_file.write(text)


def apply_fixes(path, fixes):
    with open(path) as source_file:
        text = source_file.read()
    for old, new in fixes:
        if old not in text:
            print(f"  note: expected text not found in {path} (fine if you changed it): {old.strip()[:60]}")
        text = text.replace(old, new)
    with open(path, "w") as source_file:
        source_file.write(text)


def main():
    if os.path.isdir("rbml"):
        sys.exit("rbml/ already exists – has the migration already run?")
    if subprocess.run(["git", "diff", "--quiet", "HEAD"]).returncode != 0:
        sys.exit("You have uncommitted changes. Commit them first, so the migration is one clean step.")

    moved = []
    for folder, files in MOVES.items():
        os.makedirs(folder, exist_ok=True)
        for name in files:
            if os.path.exists(name):
                run("git", "mv", name, os.path.join(folder, name))
                moved.append(os.path.join(folder, name))
            else:
                print(f"  skipped {name} (not found)")

    with open("rbml/__init__.py", "w") as init_file:
        init_file.write('"""rbml: the Riftbound RL library (environment, observations, models, PPO)."""\n')
    with open("pyproject.toml", "w") as pyproject_file:
        pyproject_file.write(PYPROJECT)

    for path in moved:
        rewrite_imports(path)
    for path, fixes in PATH_FIXES.items():
        if os.path.exists(path):
            apply_fixes(path, fixes)

    for stale_link in [name for name in os.listdir(".") if name.startswith("riftbound_py") and name.endswith(".so")]:
        os.remove(stale_link)                     # setup.sh now links it into rbml/

    run("git", "add", "rbml/__init__.py", "pyproject.toml", *moved)
    print("\nDone. Next: review with `git diff --cached`, replace setup.sh / README.md with the new "
          "versions, run ./setup.sh --no-apt, then commit.")


if __name__ == "__main__":
    main()
