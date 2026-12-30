/* Linked into the kernels on Windows, with -Wl,--wrap=___w64_mingwthr_add_key_dtor.  Where gcc has the win32 thread model, the
 * static libgcc frees the thread-local variables of a thread that ends before the static libgomp cleans up after the thread,
 * using them: ending a Python thread that has called a kernel then often crashes (also with one OpenMP thread).  This
 * replaces the function that registers the first of the two, so that the variables (< 1 kB per thread) are not freed.  With
 * the posix thread model nothing calls it. */
int __wrap____w64_mingwthr_add_key_dtor(unsigned long key, void (*dtor)(void *));
int __wrap____w64_mingwthr_add_key_dtor(unsigned long key, void (*dtor)(void *)) {
    (void)key; (void)dtor;
    return 0;
}
