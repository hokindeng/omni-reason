"""Small accepted shell grammar; uncertainty goes to review, isolation stays in Docker."""

from __future__ import annotations

import ast
import re
import shlex
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal

from .media_safety import MediaScript


@dataclass
class Decision:
    action: Literal["allow", "deny", "review"]
    reason: str
    argv: list[str]


def task_path(value: str, *, writable: bool = False) -> bool:
    path = PurePosixPath(value)
    roots = ("/work",) if writable else ("/input", "/work")
    return (
        path.is_absolute()
        and ".." not in path.parts
        and any(
            path == PurePosixPath(root) or PurePosixPath(root) in path.parents for root in roots
        )
    )


class CommandGuard:
    def __init__(self, policy: dict):
        self.policy = policy

    def check(self, command: str) -> Decision:
        def result(action, reason, argv=None):
            return Decision(action, reason, argv or [])

        if len(command) > 32_000 or "\x00" in command:
            return result("deny", "Command exceeds size limit or contains NUL")
        try:
            lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()")
            lexer.whitespace_split = True
            lexer.commenters = ""
            argv = list(lexer)
        except ValueError as exc:
            return result("deny", str(exc))
        if not argv or any(re.fullmatch(r"[;&|<>()]+", part) for part in argv):
            return result("deny", "Use one executable; shell operators are unsupported")
        executable = argv[0]
        if executable not in {"ffprobe", "ffmpeg", "python", "python3", "ls", "cat", "mkdir"}:
            return result("deny", "Executable is outside the video-analysis toolset", argv)
        if executable in {"python", "python3"}:
            if len(argv) != 3 or argv[1] != "-c":
                return result("deny", "Submit full Python source with python -c for review", argv)
            reason = self.python_denial(argv[2])
            review_reason = MediaScript(self).check(argv[2]) if not reason else None
            return result(
                "deny" if reason else "review" if review_reason else "allow",
                reason or review_reason or "Statically recognized task-local media analysis",
                ["python", "-I", "-c", argv[2]],
            )
        if any(any(c in arg for c in ("$", "`", "\\", "\n", "~")) for arg in argv):
            return result("deny", "Shell expansion/escape syntax is unsupported", argv)
        for arg in argv[1:]:
            if "://" in arg or re.search(r"\b(?:file|pipe|concat|http|https|tcp|udp|crypto):", arg):
                return result("deny", "Agent protocols and network access are prohibited", argv)
            if arg.startswith("/") and not task_path(arg):
                return result("deny", "Path is outside /input and /work", argv)
            if ".." in PurePosixPath(arg).parts:
                return result("deny", "Parent traversal is prohibited", argv)
        if executable in {"ls", "cat", "mkdir"}:
            args = argv[1:]
            allowed_flags = {"ls": {"-l", "-lh", "-la"}, "cat": set(), "mkdir": {"-p"}}
            for arg in args:
                if arg not in allowed_flags[executable] and not task_path(
                    arg, writable=executable == "mkdir"
                ):
                    return result(
                        "deny", "Only explicit task paths and documented flags allowed", argv
                    )
            return result("allow", "Task-local file operation", argv)
        # Secondary-file and protocol-override options never reach review.
        forbidden = {
            "-report",
            "-progress",
            "-filter_script",
            "-filter_complex_script",
            "-vstats",
            "-vstats_file",
            "-passlogfile",
            "-attach",
            "-dump_attachment",
            "-protocol_whitelist",
            "-protocol_blacklist",
            "-f",
        }
        if any(arg.split(":")[0] in forbidden for arg in argv):
            return result(
                "deny", "Option can bypass media/path restrictions or overwrite files", argv
            )
        if any(
            re.search(r"(?:movie|amovie|zmq|azmq|sendcmd|asendcmd|textfile|fontfile|/)", arg)
            for i, arg in enumerate(argv)
            if i and argv[i - 1] in {"-vf", "-filter_complex"}
        ):
            return result(
                "deny", "Filters must not open secondary files or network endpoints", argv
            )
        if executable == "ffprobe":
            if not task_path(argv[-1]):
                return result("deny", "ffprobe requires an explicit task media path", argv)
            flags = {
                "-v",
                "-hide_banner",
                "-show_format",
                "-show_streams",
                "-show_entries",
                "-of",
                "-print_format",
                "-select_streams",
                "-count_frames",
            }
        else:
            if not task_path(argv[-1], writable=True):
                return result("deny", "ffmpeg output must be under /work", argv)
            if "-i" not in argv:
                return result("deny", "ffmpeg must analyze supplied task media", argv)
            for i, arg in enumerate(argv):
                if arg == "-i" and (i + 1 == len(argv) or not task_path(argv[i + 1])):
                    return result("deny", "ffmpeg inputs must be explicit task paths", argv)
            flags = {
                "-v",
                "-hide_banner",
                "-i",
                "-ss",
                "-t",
                "-an",
                "-sn",
                "-dn",
                "-n",
                "-y",
                "-frames:v",
                "-vf",
                "-q:v",
                "-map",
                "-vsync",
                "-fps_mode",
                "-threads",
            }
        unknown = [
            arg
            for arg in argv[1:]
            if arg.startswith("-") and arg not in flags and not re.fullmatch(r"-\d+(?:\.\d+)?", arg)
        ]
        if unknown:
            return result("review", "Uncommon FFmpeg/FFprobe options require review", argv)
        return result("allow", "Task-local media inspection", argv)

    def python_denial(self, source: str) -> str | None:
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return f"Python syntax error at line {exc.lineno}, column {exc.offset}: {exc.msg}"
        modules = set(self.policy["python_modules"])
        json_modules = {"json"}
        json_readers = set()
        subprocess_modules = {"subprocess"}
        subprocess_functions = set()
        string_separators = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"split", "rsplit"}
            ):
                # A slash delimiter is text, not a request to access the filesystem root.
                string_separators.update(
                    arg
                    for arg in [
                        *node.args[:1],
                        *(kw.value for kw in node.keywords if kw.arg == "sep"),
                    ]
                    if isinstance(arg, ast.Constant) and arg.value == "/"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "json":
                        json_modules.add(alias.asname or alias.name)
                    if alias.name == "subprocess":
                        subprocess_modules.add(alias.asname or alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module == "json":
                    json_readers.update(
                        alias.asname or alias.name
                        for alias in node.names
                        if alias.name in {"load", "loads"}
                    )
                if node.module == "subprocess":
                    if any(
                        a.name not in {"run", "check_output", "PIPE", "STDOUT", "DEVNULL"}
                        for a in node.names
                    ):
                        return "Use subprocess.run or check_output for media tools only"
                    subprocess_functions.update(
                        alias.asname or alias.name
                        for alias in node.names
                        if alias.name in {"run", "check_output"}
                    )
        forbidden = {
            "eval",
            "exec",
            "compile",
            "__import__",
            "getattr",
            "setattr",
            "delattr",
            "globals",
            "locals",
            "vars",
            "breakpoint",
            "input",
            "system",
            "popen",
            "unlink",
            "rmdir",
            "rmtree",
            "chmod",
            "chown",
            "symlink",
            "symlink_to",
            "hardlink_to",
            "rename",
            "replace",
            "fork",
            "spawn",
            "load",
            "loads",
        }
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = (
                    [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
                )
                if any(not name or name.split(".")[0] not in modules for name in names):
                    return "Python import outside the preinstalled analysis module allowlist"
            if isinstance(node, ast.Name) and (
                (node.id in forbidden and node.id not in json_readers) or node.id.startswith("__")
            ):
                return "Dynamic execution, destructive operation, or introspection is prohibited"
            json_reader = (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in json_modules
                and node.attr in {"load", "loads"}
            )
            if (
                isinstance(node, ast.Attribute)
                and (node.attr.startswith("_") or node.attr in forbidden)
                and not json_reader
            ):
                return (
                    "Private attributes, destructive operations, and dynamic loading are prohibited"
                )
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in subprocess_modules and node.attr not in {
                    "run",
                    "check_output",
                    "PIPE",
                    "STDOUT",
                    "DEVNULL",
                }:
                    return "Use subprocess.run or check_output for media tools only"
            if isinstance(node, ast.Call) and (
                isinstance(node.func, ast.Name)
                and node.func.id in subprocess_functions
                or isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in subprocess_modules
            ):
                reason = self.subprocess_denial(node)
                if reason:
                    return reason
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if "://" in value or value.startswith(("file:", "pipe:", "tcp:", "udp:")):
                    return "Network/protocol access is prohibited"
                if value.startswith("/") and not task_path(value) and node not in string_separators:
                    return "Absolute Python path outside task directories"
                if ".." in PurePosixPath(value).parts:
                    return "Parent traversal is prohibited"
        return None

    def subprocess_denial(self, call: ast.Call) -> str | None:
        options = {kw.arg: kw.value for kw in call.keywords}
        if set(options) - {
            "args",
            "shell",
            "check",
            "capture_output",
            "text",
            "encoding",
            "errors",
            "stdout",
            "stderr",
            "timeout",
            "universal_newlines",
        }:
            return "Subprocess environment, executable and process overrides are prohibited"
        if "shell" in options and not (
            isinstance(options["shell"], ast.Constant) and options["shell"].value is False
        ):
            return "Subprocess must use shell=False"
        argv = call.args[0] if call.args else options.get("args")
        if len(call.args) > 1 or not isinstance(argv, (ast.List, ast.Tuple)) or not argv.elts:
            return "Subprocess requires an explicit ffmpeg/ffprobe argument list"
        first = argv.elts[0]
        if not isinstance(first, ast.Constant) or first.value not in {"ffmpeg", "ffprobe"}:
            return "Subprocess executable must be ffmpeg or ffprobe"
        if all(isinstance(arg, ast.Constant) and isinstance(arg.value, str) for arg in argv.elts):
            nested = self.check(shlex.join([arg.value for arg in argv.elts]))
            if nested.action == "deny":
                return "Subprocess media command: " + nested.reason
        # Derived paths/arguments are still checked by the independent source reviewer.
        return None
