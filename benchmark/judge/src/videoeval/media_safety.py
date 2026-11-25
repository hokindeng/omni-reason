"""Recognize task-local media scripts without executing/importing their Python source.

Only known media operations are modeled. Unknown syntax, calls or file paths go to
the existing reviewer. Concrete loops track aliases/paths on every iteration; native
image data stays symbolic. Docker remains responsible for runtime resource limits.
"""

from __future__ import annotations

import ast
import operator
import re
import shlex
from dataclasses import dataclass
from pathlib import PurePosixPath


@dataclass(frozen=True)
class Symbol:
    kind: str
    name: str = ""


NUMBER = Symbol("number")
TEXT = Symbol("text")
ARRAY = Symbol("array")
IMAGE = Symbol("image")
JSON = Symbol("json")
UNKNOWN = Symbol("unknown")


class NeedsReview(Exception):
    pass


def numeric(value):
    return type(value) in {int, float, bool} or value == NUMBER


def concrete(value):
    if isinstance(value, (tuple, list)):
        # Nested containers are not needed for numeric/path evaluation. Do not
        # recursively expand aliased containers supplied by untrusted source.
        return all(type(item) in {int, float, bool, str, bytes, type(None)} for item in value)
    return not isinstance(value, Symbol)


def join(left, right):
    if left is right:
        return left
    if isinstance(left, tuple) or isinstance(right, tuple):
        return UNKNOWN
    if left == right:
        return left
    if numeric(left) and numeric(right):
        return NUMBER
    if isinstance(left, str) and isinstance(right, str):
        return TEXT
    return UNKNOWN


class MediaScript:
    def __init__(self, guard):
        self.guard = guard
        self.names = {}
        # Bound the host-side analysis, not the number of agent/reviewer calls.
        self.remaining = 50_000

    def check(self, source: str) -> str | None:
        try:
            self.block(ast.parse(source).body)
        except NeedsReview as exc:
            return str(exc)
        except (
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            ZeroDivisionError,
            OverflowError,
            RecursionError,
        ):
            return "Python expression could not be resolved statically"
        return None

    def budget(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise NeedsReview("Script exceeds the static media analysis budget")

    def bind(self, target, value):
        if isinstance(target, ast.Name):
            self.names[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (tuple, list)):
            if len(target.elts) != len(value):
                raise NeedsReview("Unresolved unpacking")
            for item, part in zip(target.elts, value, strict=True):
                self.bind(item, part)
        else:
            raise NeedsReview("Attribute/container mutation needs review")

    def block(self, statements):
        for node in statements:
            self.budget()
            if isinstance(node, ast.Import):
                for item in node.names:
                    if item.name not in {"cv2", "numpy", "subprocess", "json"}:
                        raise NeedsReview(f"Import {item.name} is outside the media fast path")
                    self.names[item.asname or item.name] = Symbol("module", item.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level or node.module not in {"PIL", "subprocess", "json"}:
                    raise NeedsReview("Import needs source review")
                for item in node.names:
                    name = f"{node.module}.{item.name}"
                    if name not in {
                        "PIL.Image",
                        "PIL.ImageDraw",
                        "PIL.ImageFont",
                        "subprocess.run",
                        "subprocess.check_output",
                        "json.loads",
                    }:
                        raise NeedsReview(f"Import {name} needs review")
                    self.names[item.asname or item.name] = Symbol("module", name)
            elif isinstance(node, ast.Assign):
                value = self.expr(node.value)
                for target in node.targets:
                    self.bind(target, value)
            elif isinstance(node, ast.Expr):
                self.expr(node.value)
            elif isinstance(node, ast.For):
                values = self.expr(node.iter)
                if not isinstance(values, (list, tuple, range)):
                    raise NeedsReview("Loop iterable is not a known finite sequence")
                for value in values:
                    self.bind(node.target, value)
                    self.block(node.body)
                self.block(node.orelse)
            elif isinstance(node, ast.While):
                self.frame_loop(node)
            elif isinstance(node, ast.If):
                condition = self.expr(node.test)
                if not isinstance(condition, Symbol):
                    self.block(node.body if condition else node.orelse)
                else:
                    before = self.names.copy()
                    self.block(node.body)
                    yes = self.names
                    self.names = before.copy()
                    self.block(node.orelse)
                    self.names = {
                        key: join(yes.get(key, UNKNOWN), self.names.get(key, UNKNOWN))
                        for key in yes.keys() | self.names.keys()
                    }
            elif not isinstance(node, ast.Pass):
                raise NeedsReview(f"Python {type(node).__name__} needs source review")

    def frame_loop(self, node):
        # Recognize only sequential local-video reads with an immediate EOF exit.
        # The remaining body may compute/collect numeric or frame data, never seek,
        # reopen the capture, change paths, or perform filesystem operations.
        if (
            not isinstance(node.test, ast.Constant)
            or node.test.value is not True
            or node.orelse
            or len(node.body) < 2
        ):
            raise NeedsReview("While loop is not a sequential video read")
        read, stop, *body = node.body
        if (
            not isinstance(read, ast.Assign)
            or len(read.targets) != 1
            or not isinstance(read.targets[0], (ast.Tuple, ast.List))
            or len(read.targets[0].elts) != 2
            or not all(isinstance(x, ast.Name) for x in read.targets[0].elts)
            or not isinstance(read.value, ast.Call)
            or not isinstance(read.value.func, ast.Attribute)
            or read.value.func.attr != "read"
            or read.value.args
            or read.value.keywords
            or self.expr(read.value.func.value) != Symbol("capture")
        ):
            raise NeedsReview("While loop must read a known local video")
        if (
            not isinstance(stop, ast.If)
            or not isinstance(stop.test, ast.UnaryOp)
            or not isinstance(stop.test.op, ast.Not)
            or not isinstance(stop.test.operand, ast.Name)
            or stop.test.operand.id != read.targets[0].elts[0].id
            or len(stop.body) != 1
            or not isinstance(stop.body[0], ast.Break)
            or stop.orelse
        ):
            raise NeedsReview("Video read loop must exit immediately at EOF")
        self.block([read])
        collected = {}
        for statement in body:
            if isinstance(statement, ast.Assign) and all(
                isinstance(target, ast.Name) for target in statement.targets
            ):
                value = self.expr(statement.value)
                if not (numeric(value) or value == ARRAY):
                    raise NeedsReview("Video loop assignment is not numeric/frame data")
                for target in statement.targets:
                    # Runtime iterations and empty clips must not create concrete path values.
                    self.bind(target, ARRAY if value == ARRAY else NUMBER)
            elif (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute)
                and statement.value.func.attr == "append"
                and isinstance(statement.value.func.value, ast.Name)
                and len(statement.value.args) == 1
                and not statement.value.keywords
            ):
                call = statement.value
                receiver = self.expr(call.func.value)
                value = self.expr(call.args[0])
                if not isinstance(receiver, list) or not (numeric(value) or value == ARRAY):
                    raise NeedsReview("Video loop may only collect numeric/frame data")
                self.method(receiver, "append", [value], {})
                kind = "array_sequence" if value == ARRAY else "number_sequence"
                if id(receiver) in collected and collected[id(receiver)] != kind:
                    raise NeedsReview("Mixed video-loop collection needs review")
                collected[id(receiver)] = kind
            else:
                raise NeedsReview("Video loop contains more than frame statistics/collection")
        # Preserve every alias, without pretending a whole video contains one frame.
        self.names = {
            name: Symbol(collected[id(value)]) if id(value) in collected else value
            for name, value in self.names.items()
        }

    def expr(self, node):
        self.budget()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.names.get(node.id, Symbol("builtin", node.id))
        if isinstance(node, (ast.List, ast.Tuple)):
            values = [self.expr(x) for x in node.elts]
            return values if isinstance(node, ast.List) else tuple(values)
        if isinstance(node, ast.Attribute):
            value = self.expr(node.value)
            if isinstance(value, Symbol):
                if value.kind == "module":
                    return Symbol("module", value.name + "." + node.attr)
                if value.kind == "array" and node.attr == "shape":
                    return (NUMBER, NUMBER, NUMBER)
                if value.kind == "image" and node.attr in {"width", "height"}:
                    return NUMBER
                if value.kind == "image" and node.attr == "size":
                    return (NUMBER, NUMBER)
                if value.kind == "process" and node.attr in {"stdout", "stderr"}:
                    return TEXT
                if value.kind == "process" and node.attr == "returncode":
                    return NUMBER
            raise NeedsReview(f"Attribute {node.attr} is not known media data")
        if isinstance(node, ast.Call):
            if any(isinstance(arg, ast.GeneratorExp) for arg in node.args):
                # Only model an immediately consumed numeric aggregate, not a lazy
                # generator whose path variables could change before consumption.
                function = self.expr(node.func)
                if (
                    function not in (Symbol("builtin", "min"), Symbol("builtin", "max"))
                    or len(node.args) != 1
                    or node.keywords
                ):
                    raise NeedsReview("Deferred generator needs review")
                generator = node.args[0]
                values = self.expr(ast.ListComp(elt=generator.elt, generators=generator.generators))
                if not all(numeric(value) for value in values):
                    raise NeedsReview("Generator aggregate is not numeric")
                return self.call(function.name, [values], {})
            args = [self.expr(arg) for arg in node.args]
            kwargs = {kw.arg: self.expr(kw.value) for kw in node.keywords}
            if None in kwargs:
                raise NeedsReview("Expanded call arguments need review")
            if isinstance(node.func, ast.Attribute):
                receiver = self.expr(node.func.value)
                if isinstance(receiver, Symbol) and receiver.kind == "module":
                    return self.call(receiver.name + "." + node.func.attr, args, kwargs)
                return self.method(receiver, node.func.attr, args, kwargs)
            function = self.expr(node.func)
            if isinstance(function, Symbol) and function.kind in {"module", "builtin"}:
                return self.call(function.name, args, kwargs)
            raise NeedsReview("Dynamic callable needs review")
        if isinstance(node, ast.BinOp):
            left, right = self.expr(node.left), self.expr(node.right)
            if isinstance(left, Symbol) or isinstance(right, Symbol):
                if ARRAY in (left, right) and all(numeric(x) or x == ARRAY for x in (left, right)):
                    return ARRAY
                if numeric(left) and numeric(right):
                    return NUMBER
                if isinstance(node.op, (ast.Add, ast.Mod)) and (
                    isinstance(left, str) or left == TEXT
                ):
                    return TEXT
                raise NeedsReview("Unresolved arithmetic")
            operations = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
                ast.FloorDiv: operator.floordiv,
                ast.Mod: operator.mod,
            }
            if type(node.op) not in operations:
                raise NeedsReview("Unmodeled arithmetic")
            # Do not allocate large repeated strings/sequences in the host analyzer.
            if isinstance(node.op, ast.Mult) and (
                isinstance(left, (str, tuple, list)) or isinstance(right, (str, tuple, list))
            ):
                raise NeedsReview("Repeated sequence construction needs review")
            if isinstance(node.op, ast.Mod) and isinstance(left, str):
                if not concrete(right):
                    return TEXT
                if re.search(r"%[-+ #0]*(?:\*|\d*\.\*)", left):
                    raise NeedsReview("Dynamic format width needs review")
                widths = re.findall(r"%[-+ #0]*(\d*)(?:\.(\d+))?", left)
                if any(int(n) > 1000 for fields in widths for n in fields if n):
                    raise NeedsReview("Large string format needs review")
            return self.small(operations[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp):
            value = self.expr(node.operand)
            if numeric(value):
                if value == NUMBER:
                    return NUMBER
                if isinstance(node.op, ast.USub):
                    return -value
                if isinstance(node.op, ast.UAdd):
                    return value
                if isinstance(node.op, ast.Not):
                    return not value
            raise NeedsReview("Unmodeled unary expression")
        if isinstance(node, ast.JoinedStr):
            parts = [self.expr(part) for part in node.values]
            return self.small("".join(parts)) if all(isinstance(x, str) for x in parts) else TEXT
        if isinstance(node, ast.FormattedValue):
            value = self.expr(node.value)
            spec = self.expr(node.format_spec) if node.format_spec else ""
            if not concrete(value) or not isinstance(spec, str):
                return TEXT
            if not re.fullmatch(r"[.0-9<>=^+\- defgs%]*", spec) or len(spec) > 12:
                raise NeedsReview("Unmodeled string format")
            if any(int(n) > 1000 for n in re.findall(r"\d+", spec)):
                raise NeedsReview("Large string format needs review")
            if node.conversion in {97, 114}:
                value = repr(value)
            elif node.conversion == 115:
                value = str(value)
            return self.small(format(value, spec))
        if isinstance(node, ast.Subscript):
            value, index = self.expr(node.value), self.expr(node.slice)
            if value in (Symbol("array_sequence"), Symbol("number_sequence")) and numeric(index):
                return ARRAY if value.kind == "array_sequence" else NUMBER
            if value in (ARRAY, JSON):
                return value
            if isinstance(value, (tuple, list, str)):
                if index == NUMBER:
                    result = value[0] if value else UNKNOWN
                    for part in value[1:]:
                        result = join(result, part)
                    return result
                return value[index]
            raise NeedsReview("Unresolved indexing")
        if isinstance(node, ast.Slice):
            parts = [self.expr(x) if x else None for x in (node.lower, node.upper, node.step)]
            return slice(*parts) if all(x is None or type(x) is int for x in parts) else UNKNOWN
        if isinstance(node, ast.Compare):
            values = [self.expr(node.left), *(self.expr(item) for item in node.comparators)]
            if ARRAY in values and all(numeric(x) or x == ARRAY for x in values):
                return ARRAY
            if not concrete(values):
                return NUMBER
            operations = {
                ast.Eq: operator.eq,
                ast.NotEq: operator.ne,
                ast.Lt: operator.lt,
                ast.LtE: operator.le,
                ast.Gt: operator.gt,
                ast.GtE: operator.ge,
            }
            if any(type(op) not in operations for op in node.ops):
                raise NeedsReview("Unmodeled comparison")
            return all(
                operations[type(op)](left, right)
                for op, left, right in zip(node.ops, values, values[1:], strict=False)
            )
        if isinstance(node, ast.IfExp):
            condition = self.expr(node.test)
            if not isinstance(condition, Symbol):
                return self.expr(node.body if condition else node.orelse)
            return join(self.expr(node.body), self.expr(node.orelse))
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            generator = node.generators[0]
            if generator.is_async:
                raise NeedsReview("Async comprehension needs review")
            values = self.expr(generator.iter)
            symbolic = values in (ARRAY, JSON)
            if symbolic:
                values = (NUMBER if values == ARRAY else JSON,)
            if not isinstance(values, (tuple, list, range)):
                raise NeedsReview("Unresolved comprehension")
            before = self.names.copy()
            result = []
            for value in values:
                self.bind(generator.target, value)
                for condition in generator.ifs:
                    self.expr(condition)
                result.append(self.expr(node.elt))
            self.names = before
            # Native data has unknown length; never turn it into a concrete path source.
            return JSON if symbolic else result
        raise NeedsReview(f"Expression {type(node).__name__} needs review")

    def small(self, value):
        if isinstance(value, (str, tuple, list)) and len(value) > 32_000:
            raise NeedsReview("Large static value needs review")
        if type(value) in {int, float} and abs(value) > 1_000_000_000:
            raise NeedsReview("Large static number needs review")
        return value

    def path(self, value, *, write=False, image=False):
        from .guard import task_path

        suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
        if not image:
            suffixes |= {".mp4", ".mov", ".avi", ".mkv", ".webm", ".gif"}
        if (
            not isinstance(value, str)
            or not task_path(value, writable=write)
            or PurePosixPath(value).suffix.lower() not in suffixes
            or any(x in value for x in (":", "%", "\x00", "\\"))
        ):
            raise NeedsReview("Media file path is not statically confined to the task")

    def call(self, name, args, kwargs):
        if name == "print" and not (kwargs.keys() - {"sep", "end", "flush"}):
            return None
        if name in {"int", "float", "round", "abs", "min", "max", "len", "str", "chr"}:
            if kwargs:
                raise NeedsReview("Unmodeled builtin arguments")
            if name == "len" and len(args) == 1 and isinstance(args[0], (tuple, list, str, range)):
                return len(args[0])
            if not concrete(args):
                return TEXT if name in {"str", "chr"} else NUMBER
            functions = {
                "int": int,
                "float": float,
                "round": round,
                "abs": abs,
                "min": min,
                "max": max,
                "len": len,
                "str": str,
                "chr": chr,
            }
            return self.small(functions[name](*args))
        if name == "range" and not kwargs and all(type(x) is int for x in args):
            value = range(*args)
            if len(value) > 1000:
                raise NeedsReview("Large loop needs review")
            return value
        if name == "enumerate" and not kwargs and len(args) == 1:
            if isinstance(args[0], (list, tuple, range)):
                return tuple(enumerate(args[0]))
        if name == "zip" and not kwargs:
            if all(isinstance(x, (list, tuple, range)) for x in args):
                return tuple(zip(*args, strict=False))
        if name == "cv2.VideoCapture" and len(args) == 1 and not kwargs:
            self.path(args[0])
            return Symbol("capture")
        if name == "cv2.imread" and len(args) == 1 and not kwargs:
            self.path(args[0], image=True)
            return ARRAY
        if name == "cv2.imwrite" and len(args) == 2 and not kwargs and args[1] == ARRAY:
            self.path(args[0], write=True, image=True)
            return NUMBER
        if name in {"cv2.cvtColor", "cv2.resize"} and args and args[0] == ARRAY and not kwargs:
            return ARRAY
        if name == "PIL.Image.open" and len(args) == 1 and not kwargs:
            self.path(args[0], image=True)
            return IMAGE
        if name == "PIL.Image.new" and 2 <= len(args) <= 3 and not kwargs:
            return IMAGE
        if name == "PIL.Image.fromarray" and args == [ARRAY] and not kwargs:
            return IMAGE
        if name == "PIL.ImageDraw.Draw" and args == [IMAGE] and not kwargs:
            return Symbol("draw")
        if name == "PIL.ImageFont.load_default" and not args and not kwargs:
            return Symbol("font")
        if name in {"subprocess.run", "subprocess.check_output"}:
            if len(args) != 1 or not isinstance(args[0], (tuple, list)):
                raise NeedsReview("Subprocess arguments are not a concrete media command")
            if not all(isinstance(x, str) for x in args[0]):
                raise NeedsReview("Subprocess arguments depend on runtime data")
            if self.guard.check(shlex.join(args[0])).action != "allow":
                raise NeedsReview("Nested media command needs review")
            if kwargs.keys() - {"capture_output", "text", "check", "timeout", "shell"}:
                raise NeedsReview("Unmodeled subprocess options")
            if kwargs.get("shell", False) is not False:
                raise NeedsReview("Subprocess shell must be disabled")
            return Symbol("process") if name.endswith(".run") else TEXT
        if name == "json.loads" and len(args) == 1 and not kwargs:
            return JSON
        if name == "numpy.unique" and args == [ARRAY]:
            if kwargs.keys() <= {"axis", "return_counts"} and kwargs.get("return_counts") is True:
                return (ARRAY, ARRAY)
        if name == "numpy.argsort" and args == [ARRAY] and not kwargs:
            return ARRAY
        if name in {"numpy.minimum", "numpy.maximum"} and not kwargs:
            if all(numeric(x) or x == ARRAY for x in args):
                return ARRAY
        raise NeedsReview(f"Call {name} is outside the media fast path")

    def method(self, receiver, name, args, kwargs):
        if isinstance(receiver, list) and name == "append" and len(args) == 1 and not kwargs:
            value = args[0]
            if all(numeric(x) or x in (ARRAY, Symbol("capture")) for x in [*receiver, value]):
                receiver.append(value)
                self.small(receiver)
                return None
        if receiver == Symbol("capture") and not kwargs:
            if name == "read" and not args:
                return (NUMBER, ARRAY)
            if name == "release" and not args:
                return None
            if name == "get" and len(args) == 1:
                return NUMBER
            if name == "set" and len(args) == 2:
                return NUMBER
        if receiver == IMAGE:
            if name in {"resize", "crop", "convert", "copy"} and not kwargs:
                return IMAGE
            if name in {"thumbnail", "paste"} and not kwargs:
                return None
            if (
                name == "save"
                and len(args) == 1
                and kwargs.keys()
                <= {
                    "quality",
                    "optimize",
                    "compress_level",
                    "progressive",
                    "subsampling",
                    "dpi",
                }
            ):
                self.path(args[0], write=True, image=True)
                return None
        if receiver == Symbol("draw") and name in {"text", "rectangle", "line"}:
            if kwargs.keys() <= {"fill", "font", "stroke_width", "stroke_fill", "width", "anchor"}:
                return None
        if receiver == ARRAY and not kwargs:
            if name in {"reshape", "astype", "copy"}:
                if name == "astype" and (
                    len(args) != 1
                    or args[0]
                    not in {
                        Symbol("module", "numpy.uint8"),
                        Symbol("module", "numpy.uint16"),
                        Symbol("module", "numpy.int16"),
                        Symbol("module", "numpy.float32"),
                        Symbol("module", "numpy.float64"),
                    }
                ):
                    raise NeedsReview("Array dtype is not a known numeric type")
                return ARRAY
            if name == "tolist" and not args:
                return JSON
            if name in {"sum", "min", "max"}:
                if not args:
                    return NUMBER
                if len(args) == 1 and numeric(args[0]):
                    return ARRAY
        if receiver == JSON and name == "get" and not kwargs:
            return JSON
        if receiver == TEXT and name == "decode" and not args and not kwargs:
            return TEXT
        if isinstance(receiver, str) and name in {"split", "rsplit"}:
            return tuple(getattr(receiver, name)(*args, **kwargs))
        raise NeedsReview(f"Method {name} is outside the media fast path")
