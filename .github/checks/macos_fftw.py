"""Check the imported double-precision extension from each installed wheel."""

import ctypes
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np


THREAD_SYMBOLS = {"_fftw_cleanup_threads", "_fftw_plan_with_nthreads"}


def loaded_fftw():
    dyld = ctypes.CDLL(None)
    dyld._dyld_image_count.restype = ctypes.c_uint32
    dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    dyld._dyld_get_image_name.restype = ctypes.c_char_p
    images = (dyld._dyld_get_image_name(i) for i in range(dyld._dyld_image_count()))
    return sorted({str(Path(p.decode()).resolve()) for p in images if p and Path(p.decode()).name.startswith("libfftw3")})


def round_trip(fftw, threads):
    samples = np.arange(16, dtype="d") ** 2 - 3
    array = fftw.aligned(samples.shape, dtype="d")
    options = {"threads": threads, "flags": (fftw.FFTW_ESTIMATE,)}
    forward = fftw.rfftn(array, **options)
    array[:] = samples
    spectrum = forward().copy()
    inverse = fftw.irfftn(forward.output_array, **options)
    inverse.input_array[:] = spectrum
    restored = inverse(normalize=True).copy()
    reference = np.fft.rfft(samples)
    np.testing.assert_allclose(spectrum, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(restored, samples, rtol=1e-12, atol=1e-12)
    return {"spectrum_max_error": float(np.max(abs(spectrum - reference))),
            "inverse_max_error": float(np.max(abs(restored - samples)))}


def inspect_wheel(role, layout, site, library_dir, record):
    site = Path(site).resolve()
    library_dir = Path(library_dir).resolve()
    extension, = (site / "mpi4py_fft" / "fftw").glob("fftw_xfftn*.so")
    links = subprocess.check_output(["otool", "-L", str(extension)], text=True)
    dependencies = [line.strip().split(" (", 1)[0] for line in links.splitlines()[1:]]
    fftw_links = [link for link in dependencies if Path(link).name.startswith("libfftw3")]
    undefined = subprocess.check_output(["nm", "-u", str(extension)], text=True)
    thread_refs = THREAD_SYMBOLS.intersection(undefined.split())
    record.update(extension=extension.name, dependencies=fftw_links, thread_references=sorted(thread_refs))
    assert any(re.fullmatch(r"libfftw3(?:\.\d+)*\.dylib", Path(link).name) for link in fftw_links), fftw_links
    sys.path.insert(0, str(site))
    try:
        module = importlib.import_module("mpi4py_fft.fftw.fftw_xfftn")
    except ImportError as error:
        record["import_error"] = str(error)
        diagnostic = str(error).lower()
        assert role != "candidate" and extension.name in str(error), error
        assert "symbol not found" in diagnostic and any(name in diagnostic for name in THREAD_SYMBOLS), error
        assert thread_refs, record
        if role == "base":
            assert layout == "serial", record
        return

    origin = module.__file__
    assert origin and Path(origin).resolve() == extension.resolve()
    from mpi4py_fft import fftw

    record["loaded_libraries"] = loaded_fftw()
    assert record["loaded_libraries"], record
    assert all(Path(p).parent == library_dir for p in record["loaded_libraries"]), record
    has_thread_library = any(Path(p).name.startswith("libfftw3_threads.") for p in record["loaded_libraries"])
    assert has_thread_library == (layout == "threaded"), record
    assert role == "candidate" or has_thread_library, record
    if role == "candidate":
        assert module._has_threads == has_thread_library
        assert bool(thread_refs) == has_thread_library, record
    record["one_thread"] = round_trip(fftw, 1)
    if has_thread_library:
        record["two_threads"] = round_trip(fftw, 2)
    else:
        try:
            round_trip(fftw, 2)
        except ValueError as error:
            assert "threading library" in str(error), error
            record["two_thread_error"] = str(error)
        else:
            raise AssertionError("The serial library accepted a two-thread plan")


if __name__ == "__main__":
    package, configuration, target, prefix = sys.argv[1:]
    result = {"package": package, "layout": configuration}
    try:
        inspect_wheel(package, configuration, target, prefix, result)
    finally:
        print("FFTW_RESULT " + json.dumps(result, sort_keys=True), flush=True)
