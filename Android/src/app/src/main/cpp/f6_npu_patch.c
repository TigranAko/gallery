/*
 * Copyright 2026 TigranAko
 * SPDX-License-Identifier: Apache-2.0
 *
 * Enables FP16 capability for SM8635 in the Qualcomm QNN 2.53.0 compiler.
 *
 * QNN 2.53 marks SM8635 (Poco F6, Hexagon V73) as not supporting FP16 in its
 * SocInfo table, so the offline op validator rejects float/INT16 ops and the
 * NPU compiler plugin fails with `The SocModel doesn't support FP16`.
 * The hardware supports FP16; flip the capability byte in the already-loaded
 * libQnnHtpPrepare.so before LiteRT-LM initializes QNN.
 *
 * This runtime patch was validated on SM8635 with LiteRT-LM 0.21.0 + compiler
 * plugin 2.5.0 + QNN 2.53.0 (Gemma3-270M SRQ compiled and executed on NPU).
 *
 * The library is loaded with System.loadLibrary(); its constructor runs once
 * and dlopen()s libQnnHtpPrepare.so from the same nativeLibraryDir.
 */

#define _GNU_SOURCE

#include <android/log.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

#define TAG "F6NpuPatch"
#define LOGI(...)                                  \
  do {                                             \
    __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__); \
    fprintf(stderr, "F6NpuPatch: " __VA_ARGS__);   \
    fputc('\n', stderr);                           \
    fflush(stderr);                                \
  } while (0)
#define LOGE(...)                                  \
  do {                                             \
    __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__); \
    fprintf(stderr, "F6NpuPatch: " __VA_ARGS__);   \
    fputc('\n', stderr);                           \
    fflush(stderr);                                \
  } while (0)

/* Offsets in the uploaded libQnnHtpPrepare.so from qnn-runtime 2.53.0. */
#define QNN253_VERIFY_OFFSET 0xaacdebUL /* ASCII "SM8635" in .rodata */
#define QNN253_GETREG_OFFSET 0x4efb01cUL
#define QNN253_LOOKUP_OFFSET 0x4efb0c4UL
#define QNN253_INDEX_OFFSET 0x4f500c0UL
#define SM8635_SOC_MODEL 68
#define SM8635_ARCH 73
#define SOCINFO_ARCH_OFFSET 0x0c
#define SOCINFO_FP16_OFFSET 0x2d

static char g_self_dir[512];
static uintptr_t g_prepare_base;
static int g_crash_fd = -1;

/*
 * LiteRT-LM 0.21.0 passes a non-null per-run LiteRtOptions object to
 * LiteRtCompiledModel::Run at every invocation, but on Android that object only carries GPU
 * options (if anything). The Qualcomm dispatch runtime 2.5.0 then requires a Qualcomm options
 * payload inside those run options and fails the whole invoke with
 * "Failed to find Qualcomm options in LiteRtOptions" (kLiteRtStatusErrorNotFound = 6) instead of
 * reporting kLiteRtStatusErrorUnsupported (5). LiteRT's dispatch delegate treats Unsupported as
 * "keep the compile-time options", so downgrade NotFound/Unsupported to Unsupported in the
 * dispatch interface table. This is the same workaround validated in Termux (see
 * npu-diag/qnn_dev_soc_preload.c) and must be installed before the first NPU invocation.
 */
#define F6_LITERT_STATUS_ERROR_UNSUPPORTED 5
#define F6_LITERT_STATUS_ERROR_NOT_FOUND 6
#define F6_DISPATCH_INTERFACE_BASIC 0
#define F6_DISPATCH_SET_OPTIONS_INDEX 24

typedef struct {
  int32_t major;
  int32_t minor;
  int32_t patch;
} f6_litert_api_version;

typedef int32_t (*f6_dispatch_query_fn)(int32_t interface_id,
                                         f6_litert_api_version version,
                                         const void **out_interface);
typedef int32_t (*f6_dispatch_set_options_fn)(void *invocation_context, void *options);

static f6_dispatch_set_options_fn g_real_dispatch_set_options;
static int g_dispatch_options_patched;
static int g_dispatch_options_logged;

static int32_t f6_dispatch_set_options_shim(void *invocation_context, void *options) {
  int32_t status = F6_LITERT_STATUS_ERROR_UNSUPPORTED;
  if (g_real_dispatch_set_options != NULL) {
    status = g_real_dispatch_set_options(invocation_context, options);
  }
  if (status == F6_LITERT_STATUS_ERROR_NOT_FOUND ||
      status == F6_LITERT_STATUS_ERROR_UNSUPPORTED) {
    if (!g_dispatch_options_logged) {
      g_dispatch_options_logged = 1;
      LOGI("Qualcomm per-invoke options status %d downgraded to unsupported; "
           "compile-time options stay active", status);
    }
    return F6_LITERT_STATUS_ERROR_UNSUPPORTED;
  }
  return status;
}

/*
 * dlopen()s libLiteRtDispatch_Qualcomm.so from our nativeLibraryDir (or reuses the already
 * loaded copy), asks it for the basic dispatch interface table and replaces the
 * invocation_context_set_options entry with the shim above. Safe to call repeatedly.
 */
static int install_dispatch_options_shim(void) {
  if (g_dispatch_options_patched) return 1;
  if (!g_self_dir[0]) {
    LOGE("cannot install dispatch options shim: nativeLibraryDir is unknown");
    return 0;
  }
  char path[600];
  snprintf(path, sizeof(path), "%s/libLiteRtDispatch_Qualcomm.so", g_self_dir);
  void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    LOGE("dispatch options shim: dlopen %s failed: %s", path, dlerror());
    return 0;
  }
  f6_dispatch_query_fn query =
      (f6_dispatch_query_fn)dlsym(handle, "LiteRtDispatchQueryInterface");
  if (!query) {
    LOGE("dispatch options shim: LiteRtDispatchQueryInterface not found: %s", dlerror());
    return 0;
  }
  const void *iface = NULL;
  f6_litert_api_version version = {1, 0, 0};
  int32_t status = query(F6_DISPATCH_INTERFACE_BASIC, version, &iface);
  if (status != 0 || iface == NULL) {
    LOGE("dispatch options shim: query failed status=%d iface=%p", status, iface);
    return 0;
  }
  const uint16_t *header = (const uint16_t *)iface;
  uint16_t struct_size = header[0];
  uint16_t major_version = header[1];
  size_t slot_offset = 8 + (size_t)F6_DISPATCH_SET_OPTIONS_INDEX * sizeof(void *);
  if (major_version != 1 || struct_size < slot_offset + sizeof(void *)) {
    LOGE("dispatch options shim: unexpected interface layout size=%u major=%u",
         struct_size, major_version);
    return 0;
  }
  void **slot = (void **)((uintptr_t)iface + slot_offset);
  void *original = *slot;
  if (original == NULL) {
    LOGE("dispatch options shim: invocation_context_set_options slot is null");
    return 0;
  }
  if (original == (void *)f6_dispatch_set_options_shim) {
    g_dispatch_options_patched = 1;
    return 1;
  }
  long page_size = sysconf(_SC_PAGESIZE);
  if (page_size <= 0) page_size = 4096;
  void *page = (void *)((uintptr_t)slot & ~((uintptr_t)page_size - 1));
  if (mprotect(page, (size_t)page_size, PROT_READ | PROT_WRITE) != 0) {
    LOGE("dispatch options shim: mprotect failed");
    return 0;
  }
  g_real_dispatch_set_options = (f6_dispatch_set_options_fn)original;
  __atomic_store_n(slot, (void *)f6_dispatch_set_options_shim, __ATOMIC_RELEASE);
  g_dispatch_options_patched = 1;
  LOGI("Qualcomm dispatch per-invoke options shim installed (%p -> %p)", original,
       (void *)f6_dispatch_set_options_shim);
  return 1;
}

/*
 * Called from Kotlin F6NpuPatch.ensureLoaded() after System.loadLibrary(). Kept as a JNI export
 * so the app can retry installation and record whether the shim is active in diagnostics.
 */
__attribute__((visibility("default"))) uint8_t
Java_com_google_ai_edge_gallery_common_F6NpuPatch_nativeInstallDispatchOptionsShim(void *env,
                                                                                   void *thiz) {
  (void)env;
  (void)thiz;
  return install_dispatch_options_shim() ? 1 : 0;
}

/*
 * Crash marker for native aborts/segfaults. The app's in-process logcat writer can be killed
 * together with the process on a fatal signal, so write a tiny async-signal-safe marker straight
 * to the app's cache/diagnostics directory. SIGKILL (e.g. LMK) cannot be intercepted; the Kotlin
 * compile heartbeat file covers that case.
 */
static void open_crash_log(void) {
  char pkg[128];
  pkg[0] = '\0';
  FILE *f = fopen("/proc/self/cmdline", "re");
  if (f) {
    size_t n = fread(pkg, 1, sizeof(pkg) - 1, f);
    fclose(f);
    pkg[n] = '\0';
  }
  if (!pkg[0]) return;
  /* Strip a process suffix such as ":remote"; diagnostics live in the main process data dir. */
  char *colon = strchr(pkg, ':');
  if (colon != NULL) *colon = '\0';
  char path[512];
  snprintf(path, sizeof(path),
           "/data/user/0/%s/cache/diagnostics/native-crash.txt", pkg);
  char dir[512];
  snprintf(dir, sizeof(dir), "/data/user/0/%s/cache/diagnostics", pkg);
  mkdir(dir, 0700);
  int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  if (fd < 0) {
    snprintf(path, sizeof(path),
             "/data/data/%s/cache/diagnostics/native-crash.txt", pkg);
    snprintf(dir, sizeof(dir), "/data/data/%s/cache/diagnostics", pkg);
    mkdir(dir, 0700);
    fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  }
  g_crash_fd = fd;
}

static void f6_crash_handler(int sig, siginfo_t *info, void *ucontext) {
  char buf[384];
  unsigned long pc = 0, lr = 0, sp = 0;
#if defined(__aarch64__)
  if (ucontext != NULL) {
    const ucontext_t *uc = (const ucontext_t *)ucontext;
    pc = (unsigned long)uc->uc_mcontext.pc;
    lr = (unsigned long)uc->uc_mcontext.regs[30];
    sp = (unsigned long)uc->uc_mcontext.sp;
  }
#else
  (void)ucontext;
#endif
  unsigned long addr = info != NULL ? (unsigned long)info->si_addr : 0;
  int code = info != NULL ? info->si_code : 0;
  int n = snprintf(buf, sizeof(buf),
                   "F6NpuPatch fatal signal=%d code=%d tid=%d pid=%d addr=0x%lx "
                   "pc=0x%lx lr=0x%lx sp=0x%lx\n",
                   sig, code, (int)syscall(SYS_gettid), (int)getpid(), addr, pc, lr, sp);
  if (g_crash_fd >= 0 && n > 0) {
    ssize_t ignored = write(g_crash_fd, buf, (size_t)n);
    (void)ignored;
  }
  _exit(128 + sig);
}

static void install_crash_handlers(void) {
  open_crash_log();
  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_sigaction = f6_crash_handler;
  sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGABRT, &sa, NULL);
  sigaction(SIGSEGV, &sa, NULL);
  sigaction(SIGBUS, &sa, NULL);
  sigaction(SIGILL, &sa, NULL);
  sigaction(SIGFPE, &sa, NULL);
}

static int remember_dir_from_path(const char *path) {
  if (!path || !strstr(path, "libf6npu_patch.so")) return 0;
  const char *slash = strrchr(path, '/');
  if (!slash) return 0;
  size_t len = (size_t)(slash - path);
  if (len == 0 || len >= sizeof(g_self_dir)) return 0;
  memcpy(g_self_dir, path, len);
  g_self_dir[len] = '\0';
  return 1;
}

static int find_self_cb(struct dl_phdr_info *info, size_t size, void *data) {
  (void)size;
  (void)data;
  return remember_dir_from_path(info->dlpi_name);
}

static void find_self_dir_from_maps(void) {
  FILE *f = fopen("/proc/self/maps", "re");
  if (!f) return;
  char line[1024];
  while (fgets(line, sizeof(line), f)) {
    const char *path = strchr(line, '/');
    if (!path) continue;
    char path_buf[768];
    size_t i = 0;
    while (path[i] && path[i] != '\n' && path[i] != ' ' && i + 1 < sizeof(path_buf)) {
      path_buf[i] = path[i];
      i++;
    }
    path_buf[i] = '\0';
    if (remember_dir_from_path(path_buf)) break;
  }
  fclose(f);
}

static int find_prepare_cb(struct dl_phdr_info *info, size_t size, void *data) {
  (void)size;
  (void)data;
  if (info->dlpi_name && strstr(info->dlpi_name, "libQnnHtpPrepare.so")) {
    g_prepare_base = (uintptr_t)info->dlpi_addr;
    return 1;
  }
  return 0;
}

__attribute__((constructor)) static void f6_npu_patch_init(void) {
  install_crash_handlers();
  dl_iterate_phdr(find_self_cb, NULL);
  if (!g_self_dir[0]) {
    /* Fallback for linkers that report only the base name in dlpi_name. */
    find_self_dir_from_maps();
  }
  if (!g_self_dir[0]) {
    LOGE("could not locate own nativeLibraryDir");
    return;
  }
  /* Install the dispatch options shim before LiteRT loads/initializes the Qualcomm dispatch
   * library. This is independent of the QNN Prepare FP16 patch below, so do it first. */
  (void)install_dispatch_options_shim();

  char path[600];
  snprintf(path, sizeof(path), "%s/libQnnHtpPrepare.so", g_self_dir);
  void *handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
  if (!handle) {
    LOGE("dlopen %s failed: %s", path, dlerror());
    return;
  }
  dl_iterate_phdr(find_prepare_cb, NULL);
  if (!g_prepare_base) {
    LOGE("could not find libQnnHtpPrepare.so base address");
    return;
  }
  if (strncmp((const char *)(g_prepare_base + QNN253_VERIFY_OFFSET), "SM8635", 6) != 0) {
    LOGE("unexpected libQnnHtpPrepare.so build; refusing to patch");
    return;
  }

  typedef void *(*getreg_fn)(void);
  typedef void *(*lookup_fn)(void *, int);
  typedef void *(*index_fn)(void *, int);
  getreg_fn getreg = (getreg_fn)(g_prepare_base + QNN253_GETREG_OFFSET);
  lookup_fn lookup = (lookup_fn)(g_prepare_base + QNN253_LOOKUP_OFFSET);
  index_fn index = (index_fn)(g_prepare_base + QNN253_INDEX_OFFSET);

  void *reg = getreg();
  if (!reg) {
    LOGE("QNN SocInfo registry is null");
    return;
  }
  void *info = lookup(reg, SM8635_SOC_MODEL);
  if (!info) {
    LOGE("QNN SocInfo for SOC %d not found", SM8635_SOC_MODEL);
    return;
  }
  uint8_t *soc = (uint8_t *)index(info, 0);
  if (!soc) {
    LOGE("QNN SocInfo entry for SOC %d not found", SM8635_SOC_MODEL);
    return;
  }
  uint32_t arch = *(uint32_t *)(soc + SOCINFO_ARCH_OFFSET);
  if (arch != SM8635_ARCH) {
    LOGE("unexpected QNN arch %u (expected %d)", arch, SM8635_ARCH);
    return;
  }
  uint8_t before = soc[SOCINFO_FP16_OFFSET];
  soc[SOCINFO_FP16_OFFSET] = 1;
  LOGI("SM8635 SocInfo FP16 capability %u -> 1 (arch=%u, soc=%s)", before, arch, path);
}
