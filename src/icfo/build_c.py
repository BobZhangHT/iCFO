"""Build the optional native kernels with the first usable C11 compiler."""
from pathlib import Path
import os
import tempfile
import subprocess
import sys

SOURCE = Path(__file__).with_name("_icfo_c.c")
LIB = SOURCE.with_suffix({"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so"))


def build(output=LIB):
    flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
    if sys.platform != "win32":
        flags.append("-fPIC")
    output = Path(output).resolve()
    failures = []
    probe = ("import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); "
             "lib.icfo_compiler.restype=ctypes.c_char_p; "
             "print(lib.icfo_compiler().decode()); lib.icfo_simulate_batch")
    for cc in (["gcc"], ["clang"], ["cc"], [sys.executable, "-m", "ziglang", "cc"]):
        env = os.environ.copy()
        if "ziglang" in cc:
            env["ZIG_GLOBAL_CACHE_DIR"] = str(Path(tempfile.gettempdir())/"icfo-zig")
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            candidate = Path(tmp)/output.name
            try:
                for command in ([*cc, "-O3", "-Wall", "-Wextra", "-Werror", "-std=c11",
                                 *flags, str(SOURCE.resolve()), "-o", str(candidate), "-lm"],
                                [sys.executable, "-c", probe, str(candidate)]):
                    result = subprocess.run(command, env=env, capture_output=True,
                                            text=True, errors="replace", check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                failures.append(f"{cc}: {getattr(exc, 'stderr', '') or exc}")
                continue
            candidate.replace(output)
            print(" ".join(cc), result.stdout.strip())
            return output
    raise RuntimeError("\n".join(failures))


if __name__ == "__main__":
    print(build())
