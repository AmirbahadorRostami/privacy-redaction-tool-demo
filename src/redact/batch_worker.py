"""Keep detector loads and attempts serial, with an enforceable local deadline."""
from contextlib import suppress
from hashlib import sha256
import multiprocessing
import os
from time import perf_counter

from .contracts import Detection
from .pipeline import analyze


def _elapsed(start):
    return (perf_counter() - start) * 1000


def _local_runtime(spec):
    if spec.detector_id == "rules":
        return None
    if spec.detector_id == "laya-base":
        from .laya_runtime import LocalLayaRuntime

        return LocalLayaRuntime(spec.model, spec.assets, device=spec.backend)
    from .qwen_runtime import LocalQwenRuntime

    return LocalQwenRuntime(spec.model, spec.assets)


def _peak_bytes():
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _serve(connection, spec, policy):
    # Some model libraries write directly to native stdout or stderr.
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)

    runtime = None
    with connection:
        try:
            start = perf_counter()
            runtime = _local_runtime(spec)
            if runtime is not None:
                from .laya_runtime import quiet_runtime

                with quiet_runtime():
                    runtime._load()
            connection.send((None, _elapsed(start), _peak_bytes()))
            while True:
                revision, text = connection.recv()
                start = perf_counter()
                detection, preview = analyze(text, policy, spec.config,
                                             detector_id=spec.detector_id,
                                             input_revision=revision, runtime=runtime)
                connection.send((detection, preview, _elapsed(start), _peak_bytes()))
        except (BrokenPipeError, EOFError):
            pass
        except Exception:
            # The parent records the lost worker without copying third-party diagnostics.
            pass
        finally:
            if runtime is not None and spec.detector_id == "qwen":
                with suppress(Exception):
                    runtime.close()


class DetectorWorker:
    """One reusable detector process, with no inputs beyond revision and text."""

    def __init__(self, spec, policy):
        self.spec = spec
        self.policy = policy
        self.process = None
        self.connection = None

    def _receive(self, timeout):
        if not self.connection.poll(timeout):
            raise TimeoutError
        return self.connection.recv()

    def start(self, timeout):
        start = perf_counter()
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, self.spec, self.policy),
                                       daemon=True)
        try:
            self.process.start()
        except OSError:
            self.close()
            return "RUNTIME_UNAVAILABLE", _elapsed(start), None
        finally:
            child.close()
        try:
            return self._receive(timeout)
        except TimeoutError:
            code = "LOAD_TIMEOUT"
        except (EOFError, OSError):
            code = "RUNTIME_UNAVAILABLE"
        elapsed = _elapsed(start)
        self.close()
        return code, elapsed, None

    def attempt(self, revision, text, timeout):
        start = perf_counter()
        try:
            self.connection.send((revision, text))
            return self._receive(timeout)
        except TimeoutError:
            code = "TIMEOUT"
        except (EOFError, OSError):
            code = "WORKER_FAILURE"
        elapsed = _elapsed(start)
        self.close()
        return self.error(revision, text, code), None, elapsed, None

    def error(self, revision, text, code):
        return Detection(self.spec.detector_id, self.spec.config, revision,
                         sha256(text.encode("utf-8")).hexdigest(), "ERROR", error_code=code)

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            if self.process.pid is not None:
                self.process.join(0.2)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join()
            self.process.close()
            self.process = None
