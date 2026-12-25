/* The parts of a kernel source that are only needed when setup.py builds it as an extension module: the (empty) Python module, whose C
   functions are called through ctypes, and what the loader (fullsky/_clib.py, library) checks before it uses the build. */
#include <Python.h>
#define QEBIAS_MODULE(name)                                                                       \
    static struct PyModuleDef module_def = {PyModuleDef_HEAD_INIT, #name, NULL, -1, NULL};        \
    PyMODINIT_FUNC PyInit_##name(void) { return PyModule_Create(&module_def); }

/* hash of the source at build time: the loader recompiles when the source has changed since */
const char *qebias_src_hash(void) { return QEBIAS_SRC_HASH; }

/* whether this CPU has the vector instructions that the module was built for */
int qebias_cpu_ok(void) {
    int ok = 1;
#if defined(__x86_64__) && defined(__GNUC__)
    __builtin_cpu_init();
#ifdef __AVX__
    ok = ok && __builtin_cpu_supports("avx");
#endif
#ifdef __AVX2__
    ok = ok && __builtin_cpu_supports("avx2");
#endif
#ifdef __FMA__
    ok = ok && __builtin_cpu_supports("fma");
#endif
#ifdef __AVX512F__
    ok = ok && __builtin_cpu_supports("avx512f");
#endif
#ifdef __AVX512DQ__
    ok = ok && __builtin_cpu_supports("avx512dq");
#endif
#ifdef __AVX512BW__
    ok = ok && __builtin_cpu_supports("avx512bw");
#endif
#ifdef __AVX512VL__
    ok = ok && __builtin_cpu_supports("avx512vl");
#endif
#endif
    return ok;
}
