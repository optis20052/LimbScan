/* texkeep: the GPU SIFT's texture objects kept until the GPU has finished with them.
 *
 * COLMAP's SiftGPU (CUDA, src/thirdparty/SiftGPU, as in pycolmap-cuda12 4.2.1) destroys two texture objects before
 * the kernel that reads them is even launched: ProgramCU::ComputeOrientation assigns `texObjList = list->
 * BindTexture(...)` and `texObjF4 = key->BindTexture(...)`, and each temporary's destructor calls
 * cudaDestroyTextureObject on the handle there and then (other kernels' textures go at the end of their function,
 * while the kernel may still be queued). When the GPU has caught up by then (an idle GPU, the SIFT thread held up by
 * the photos' SIFT on every core, or CUDA_LAUNCH_BLOCKING=1), the driver hands the freed slot straight to the next
 * texture made (the gradients'), and the orientation kernel reads that instead: one pyramid level's keypoints come
 * out unrefined (x.5, y.5), piled on the image corner, or missing altogether (22 Dec: 1 in 6 runs beside the
 * photos' SIFT, every run when launches block; one such frame moved a scan's size 0.47 %).
 *
 * Preloaded into the GPU SIFT process (LD_PRELOAD, gpusift.py): cudaDestroyTextureObject only notes the handle, and
 * the handles are destroyed for real at the end of the second synchronising call after that (a device-to-host
 * cudaMemcpy or cudaDeviceSynchronize, which SiftGPU makes for every pyramid level), when every kernel launched
 * before it has finished. Handles cudaCreateTextureObject never made (an object left unset, or destroyed twice) are
 * not passed on. Nothing else changes: the same kernels on the same data, the features a clean run gives.
 *
 * Build: cc -O2 -shared -fPIC -o texkeep.so texkeep.c -ldl -lpthread
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdlib.h>

typedef unsigned long long tex_t; /* cudaTextureObject_t */
typedef int cuerr_t;              /* cudaError_t (0: cudaSuccess) */
enum { DEVICE_TO_HOST = 2 };      /* cudaMemcpyDeviceToHost */

typedef struct {
    tex_t *v;
    size_t n, cap;
} list_t;

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static list_t live;  /* made and not destroyed */
static list_t fresh; /* destroyed since the last synchronising call */
static list_t aged;  /* destroyed before it: really destroyed at the end of the next one */

static void *real(const char *name) {
    /* libcudart's own function: it is pycolmap's dependency, loaded by then but not in the global scope */
    void *rt = dlopen("libcudart.so.12", RTLD_NOW | RTLD_NOLOAD);
    void *f = rt ? dlsym(rt, name) : NULL;
    return f ? f : dlsym(RTLD_NEXT, name);
}

static int push(list_t *l, tex_t h) {
    if (l->n == l->cap) {
        size_t c = l->cap ? 2 * l->cap : 256;
        tex_t *v = realloc(l->v, c * sizeof *v);
        if (!v)
            return 0;
        l->v = v;
        l->cap = c;
    }
    l->v[l->n++] = h;
    return 1;
}

static int take(list_t *l, tex_t h) {
    for (size_t i = l->n; i-- > 0;)
        if (l->v[i] == h) {
            l->v[i] = l->v[--l->n];
            return 1;
        }
    return 0;
}

cuerr_t cudaCreateTextureObject(tex_t *h, const void *res, const void *tex, const void *view) {
    static cuerr_t (*f)(tex_t *, const void *, const void *, const void *);
    if (!f)
        f = (cuerr_t (*)(tex_t *, const void *, const void *, const void *))real("cudaCreateTextureObject");
    cuerr_t e = f(h, res, tex, view);
    if (e == 0 && h) {
        pthread_mutex_lock(&mu);
        int ok = push(&live, *h);
        pthread_mutex_unlock(&mu);
        (void)ok; /* (out of memory: the handle is simply never destroyed) */
    }
    return e;
}

cuerr_t cudaDestroyTextureObject(tex_t h) {
    pthread_mutex_lock(&mu);
    if (take(&live, h) && !push(&fresh, h))
        push(&live, h); /* (out of memory: kept for good) */
    pthread_mutex_unlock(&mu);
    return 0;
}

static void synced(void) {
    /* everything launched before the call that just returned has finished */
    static cuerr_t (*destroy)(tex_t);
    if (!destroy)
        destroy = (cuerr_t (*)(tex_t))real("cudaDestroyTextureObject");
    pthread_mutex_lock(&mu);
    list_t old = aged;
    aged = fresh;
    fresh = (list_t){old.v, 0, old.cap};
    size_t n = old.n;
    tex_t *v = n ? malloc(n * sizeof *v) : NULL;
    for (size_t i = 0; i < n && v; i++)
        v[i] = old.v[i];
    pthread_mutex_unlock(&mu);
    for (size_t i = 0; i < n && v; i++)
        destroy(v[i]);
    free(v);
}

cuerr_t cudaMemcpy(void *dst, const void *src, size_t count, int kind) {
    static cuerr_t (*f)(void *, const void *, size_t, int);
    if (!f)
        f = (cuerr_t (*)(void *, const void *, size_t, int))real("cudaMemcpy");
    cuerr_t e = f(dst, src, count, kind);
    if (e == 0 && kind == DEVICE_TO_HOST)
        synced();
    return e;
}

cuerr_t cudaDeviceSynchronize(void) {
    static cuerr_t (*f)(void);
    if (!f)
        f = (cuerr_t (*)(void))real("cudaDeviceSynchronize");
    cuerr_t e = f();
    if (e == 0)
        synced();
    return e;
}
