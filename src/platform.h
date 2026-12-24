/* platform.h: the platform bridge. Every OS-specific call the tools make goes through here, so a tool's source is the
 * same on Linux / WSL (POSIX) and on Windows (MSYS2 UCRT64 gcc: `make windows`). Header-only: include it once per
 * program, before the tool's own code. Nothing else in src/ may call fork, pipe, poll, kill, posix_fadvise, glob,
 * readlink, mkdtemp, ... directly.
 *
 *   time        plat_now (monotonic s), plat_wall (wall-clock s), plat_sleep_ms
 *   files       plat_mkdir, plat_mkdirs, plat_rename, plat_rm_tree, plat_mkdtemp, plat_temp_dir, plat_temp_fd, plat_mtime_ns,
 *               plat_exe_path, plat_realpath, plat_glob / plat_glob_free, plat_getline, plat_pread,
 *               plat_drop_cache / plat_drop_cache_range / plat_drop_cache_path, plat_sync
 *   env         plat_setenv, plat_unsetenv
 *   processes   plat_pid, plat_pid_alive, plat_lower_priority, plat_run / plat_run_io (a tool to the end, its output to files), a child with its
 *               stdin / stdout piped: plat_proc_start, plat_proc_wait, plat_proc_write, plat_proc_read,
 *               plat_proc_alive, plat_proc_close_in, plat_proc_end, plat_proc_kill
 *   strings     plat_strcasecmp
 *   PLAT_EXE    "" or ".exe";  PLAT_HAS_FORK  1 where a process can fork (rank_nn's parallel folds)
 *
 * Linux needs no flags. Windows: -D_FILE_OFFSET_BITS=64 (files past 2 GB); files and stdio are binary, as on Linux. */
#ifndef GORANKS_PLATFORM_H
#define GORANKS_PLATFORM_H
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <io.h>
#include <process.h>
#include <limits.h>
#undef PATH_MAX   /* MinGW's is MAX_PATH (260); the tools' path buffers are sized as on Linux */
#define PATH_MAX 4096
/* windows.h's empty macros that would swallow ordinary names in the tools */
#undef near
#undef far
#undef IN
#undef OUT
#undef OPTIONAL
#undef ERROR
#undef small
#undef interface
#define PLAT_EXE ".exe"
#define PLAT_HAS_FORK 0
/* bytes as on Linux: every file opened, and stdin / stdout / stderr, in binary mode (no \n -> \r\n), set before main */
__attribute__((constructor)) static void plat__binary_io(void) {
    _fmode = _O_BINARY;
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
}
#else
#include <glob.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#define PLAT_EXE ""
#define PLAT_HAS_FORK 1
#endif

#ifdef _WIN32
#define PLAT_DEVNULL "NUL"
#else
#define PLAT_DEVNULL "/dev/null"
#endif
#define PLAT_READABLE 1
#define PLAT_WRITABLE 2

/* ---- strings ---------------------------------------------------------------------------------------------------- */
static int plat_strcasecmp(const char *a, const char *b) {
    for (;; a++, b++) {
        int x = tolower((unsigned char)*a), y = tolower((unsigned char)*b);
        if (x != y || !x) return x - y;
    }
}
static void plat_slashes(char *p) {   /* Windows paths with '/' (the tools build paths with '/') */
#ifdef _WIN32
    for (; *p; p++) if (*p == '\\') *p = '/';
#else
    (void)p;
#endif
}

/* ---- time ------------------------------------------------------------------------------------------------------- */
static double plat_now(void) {   /* seconds, monotonic */
#ifdef _WIN32
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
#endif
}
static double plat_wall(void) {   /* seconds since 1970 */
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    uint64_t t = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;   /* 100 ns since 1601 */
    return (double)(t - 116444736000000000ULL) / 1e7;
#else
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
#endif
}
static void plat_sleep_ms(int ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec t = {ms / 1000, (long)(ms % 1000) * 1000000L};
    while (nanosleep(&t, &t) != 0 && errno == EINTR) {}
#endif
}

/* ---- environment ------------------------------------------------------------------------------------------------ */
static int plat_setenv(const char *name, const char *value) {
#ifdef _WIN32
    return _putenv_s(name, value) == 0 ? 0 : -1;
#else
    return setenv(name, value, 1);
#endif
}
static int plat_unsetenv(const char *name) {
#ifdef _WIN32
    return _putenv_s(name, "") == 0 ? 0 : -1;   /* an empty value removes it */
#else
    return unsetenv(name);
#endif
}

/* ---- files and folders ------------------------------------------------------------------------------------------ */
static int plat_mkdir(const char *path) {   /* 0: made or already there */
#ifdef _WIN32
    int r = _mkdir(path);
#else
    int r = mkdir(path, 0755);
#endif
    return r == 0 || errno == EEXIST ? 0 : -1;
}
static void plat_mkdirs(const char *path) {   /* mkdir -p; a failure shows when the first file is written */
    char *p = strdup(path);
    if (!p) return;
    for (char *s = p + 1; *s; s++)
        if (*s == '/' || *s == '\\') { char c = *s; *s = 0; if (!(s == p + 2 && p[1] == ':')) plat_mkdir(p); *s = c; }
    plat_mkdir(p);
    free(p);
}
/* rename, replacing TO when it exists (POSIX rename does; Windows rename fails then): written to a temporary name,
   then moved into place */
static int plat_rename(const char *from, const char *to) {
#ifdef _WIN32
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED) ? 0 : -1;
#else
    return rename(from, to);
#endif
}
static bool plat_is_dir(const char *path) { struct stat st; return stat(path, &st) == 0 && S_ISDIR(st.st_mode); }
static void plat_rm_tree(const char *path) {   /* a folder and everything in it; symbolic links are not followed */
    struct stat st;
#ifdef _WIN32
    if (stat(path, &st) != 0) return;
#else
    if (lstat(path, &st) != 0) return;
#endif
    if (!S_ISDIR(st.st_mode)) { remove(path); return; }
    DIR *d = opendir(path);
    if (d) {
        size_t n = strlen(path);
        for (struct dirent *e; (e = readdir(d));) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
            char *p = malloc(n + strlen(e->d_name) + 2);
            if (!p) break;
            sprintf(p, "%s/%s", path, e->d_name);
            plat_rm_tree(p);
            free(p);
        }
        closedir(d);
    }
    rmdir(path);
}
static const char *plat_temp_dir(void) {   /* TMPDIR (Linux) / TEMP (Windows), else /tmp or . */
#ifdef _WIN32
    static char t[MAX_PATH + 1];
    const char *e = getenv("TEMP");
    snprintf(t, sizeof t, "%s", e && *e ? e : ".");
    plat_slashes(t);
    return t;
#else
    const char *e = getenv("TMPDIR");
    return e && *e ? e : "/tmp";
#endif
}
static bool plat_mkdtemp(char *template_xxxxxx) {   /* "DIR/name.XXXXXX": the X's replaced, the folder made */
#ifdef _WIN32
    for (int tries = 0; tries < 100; tries++) {
        size_t n = strlen(template_xxxxxx);
        if (n < 6) return false;
        static const char abc[] = "abcdefghijklmnopqrstuvwxyz0123456789";
        uint64_t r = (uint64_t)GetTickCount64() * 2654435761u ^ (uint64_t)_getpid() << 20 ^ (uint64_t)tries * 977;
        for (size_t i = n - 6; i < n; i++) { template_xxxxxx[i] = abc[r % 36]; r = r / 36 + (r << 7) + 12345; }
        if (_mkdir(template_xxxxxx) == 0) return true;
        if (errno != EEXIST) return false;
    }
    return false;
#else
    return mkdtemp(template_xxxxxx) != NULL;
#endif
}
static int plat_temp_fd(void) {   /* a read-write file in the temp folder, deleted when closed; -1 on failure */
    static int serial;
    char path[4096];
#ifdef _WIN32
    snprintf(path, sizeof path, "%s/goranks_%d_%d.tmp", plat_temp_dir(), _getpid(), serial++);
    return _open(path, _O_RDWR | _O_CREAT | _O_EXCL | _O_BINARY | _O_TEMPORARY, 0600);
#else
    (void)serial;
    snprintf(path, sizeof path, "%s/goranks.XXXXXX", plat_temp_dir());
    int fd = mkstemp(path);
    if (fd >= 0) unlink(path);
    return fd;
#endif
}
static bool plat_mtime_ns(const char *path, int64_t *ns) {   /* last change, ns since 1970 */
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &a)) return false;
    uint64_t t = ((uint64_t)a.ftLastWriteTime.dwHighDateTime << 32) | a.ftLastWriteTime.dwLowDateTime;
    *ns = (int64_t)(t - 116444736000000000ULL) * 100;
#else
    struct stat st;
    if (stat(path, &st) != 0) return false;
    *ns = (int64_t)st.st_mtim.tv_sec * 1000000000 + st.st_mtim.tv_nsec;
#endif
    return true;
}
static bool plat_exe_path(char *buf, size_t size) {   /* this program's file, '/' separators */
#ifdef _WIN32
    DWORD n = GetModuleFileNameA(NULL, buf, (DWORD)size);
    if (n == 0 || n >= size) return false;
    buf[n] = 0;
#else
    ssize_t n = readlink("/proc/self/exe", buf, size - 1);
    if (n <= 0) return false;
    buf[n] = 0;
#endif
    plat_slashes(buf);
    return true;
}
static bool plat_realpath(const char *in, char *out, size_t size) {
#ifdef _WIN32
    if (!_fullpath(out, in, size)) return false;
    plat_slashes(out);
    return GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES;
#else
    char *r = realpath(in, NULL);
    if (!r) return false;
    snprintf(out, size, "%s", r);
    free(r);
    return true;
#endif
}

static bool plat__match(const char *p, const char *s) {   /* * and ? (a file name) */
    for (; *p; p++, s++) {
        if (*p == '*') {
            while (p[1] == '*') p++;
            if (!p[1]) return true;
            for (; *s; s++) if (plat__match(p + 1, s)) return true;
            return false;
        }
        if (!*s || (*p != '?' && *p != *s)) return false;
    }
    return !*s;
}
static int plat__cmp(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
/* the files matching PATTERN (wildcards * and ? in the last part only), sorted, NULL-terminated; *n their number.
   Never NULL (an empty list when nothing matches). Free with plat_glob_free. */
static char **plat_glob(const char *pattern, size_t *n) {
    *n = 0;
#ifdef _WIN32
    char dir[4096];
    const char *slash = strrchr(pattern, '/'), *bs = strrchr(pattern, '\\');
    if (bs && (!slash || bs > slash)) slash = bs;
    const char *base = slash ? slash + 1 : pattern;
    snprintf(dir, sizeof dir, "%.*s", slash ? (int)(slash - pattern) : 1, slash ? pattern : ".");
    if (slash == pattern) snprintf(dir, sizeof dir, "/");
    size_t cap = 16;
    char **v = calloc(cap + 1, sizeof *v);
    DIR *d = opendir(dir);
    if (d && v) {
        for (struct dirent *e; (e = readdir(d));) {
            if (e->d_name[0] == '.' && base[0] != '.') continue;
            if (!plat__match(base, e->d_name)) continue;
            if (*n == cap) { cap *= 2; char **w = realloc(v, (cap + 1) * sizeof *v); if (!w) break; v = w; }
            v[*n] = malloc(strlen(e->d_name) + (slash ? strlen(dir) + 2 : 1));
            if (!v[*n]) break;
            if (slash) sprintf(v[*n], "%s/%s", strcmp(dir, "/") ? dir : "", e->d_name); else strcpy(v[*n], e->d_name);
            (*n)++;
        }
        v[*n] = NULL;
    }
    if (d) closedir(d);
    if (!v) return calloc(1, sizeof(char *));
    qsort(v, *n, sizeof *v, plat__cmp);
    return v;
#else
    glob_t g;
    if (glob(pattern, 0, NULL, &g) != 0) return calloc(1, sizeof(char *));
    char **v = calloc(g.gl_pathc + 1, sizeof *v);
    for (size_t i = 0; v && i < g.gl_pathc; i++) v[i] = strdup(g.gl_pathv[i]);
    *n = v ? g.gl_pathc : 0;
    globfree(&g);
    return v ? v : calloc(1, sizeof(char *));
#endif
}
static void plat_glob_free(char **v) { if (!v) return; for (char **p = v; *p; p++) free(*p); free(v); }

/* getline: the next line (with its '\n') into *line; its length, or -1 at the end */
static long plat_getline(char **line, size_t *cap, FILE *f) {
#ifdef _WIN32
    size_t n = 0;
    int c;
    if (!*line || !*cap) { *cap = 256; *line = malloc(*cap); if (!*line) return -1; }
    while ((c = fgetc(f)) != EOF) {
        if (n + 2 > *cap) { size_t nc = *cap * 2; char *w = realloc(*line, nc); if (!w) return -1; *line = w; *cap = nc; }
        (*line)[n++] = (char)c;
        if (c == '\n') break;
    }
    if (n == 0) return -1;
    (*line)[n] = 0;
    return (long)n;
#else
    return (long)getline(line, cap, f);
#endif
}

/* pread: N bytes at OFFSET, the file position untouched (safe from several threads) */
static long plat_pread(int fd, void *buf, size_t n, int64_t offset) {
#ifdef _WIN32
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    size_t done = 0;
    while (done < n) {
        OVERLAPPED o = {0};
        uint64_t at = (uint64_t)offset + done;
        o.Offset = (DWORD)at; o.OffsetHigh = (DWORD)(at >> 32);
        DWORD want = n - done > 0x40000000 ? 0x40000000 : (DWORD)(n - done), got = 0;
        if (!ReadFile(h, (char *)buf + done, want, &got, &o)) return GetLastError() == ERROR_HANDLE_EOF ? (long)done : -1;
        if (got == 0) break;
        done += got;
    }
    return (long)done;
#else
    return (long)pread(fd, buf, n, (off_t)offset);
#endif
}

/* the file cache: WSL keeps Linux's page cache as Windows memory, so a file read once is dropped from it. Windows
   manages its own cache (nothing to do). */
static void plat_drop_cache_range(int fd, int64_t offset, int64_t len) {
#ifdef _WIN32
    (void)fd; (void)offset; (void)len;
#else
    posix_fadvise(fd, (off_t)offset, (off_t)len, POSIX_FADV_DONTNEED);
#endif
}
static void plat_drop_cache(int fd) { plat_drop_cache_range(fd, 0, 0); }
static void plat_drop_cache_path(const char *path) {
#ifndef _WIN32
    int fd = open(path, O_RDONLY);
    if (fd >= 0) { plat_drop_cache(fd); close(fd); }
#else
    (void)path;
#endif
}
static void plat_sync(int fd) {   /* written data to disk (so its cache can be dropped) */
#ifdef _WIN32
    _commit(fd);
#else
    fdatasync(fd);
#endif
}

/* ---- processes -------------------------------------------------------------------------------------------------- */
static void plat_lower_priority(void) {   /* this process (and what it starts) below normal: nice -n 10 */
#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
#else
    errno = 0;
    if (nice(10) == -1 && errno) {}
#endif
}
static int64_t plat_pid(void) {
#ifdef _WIN32
    return (int64_t)GetCurrentProcessId();
#else
    return (int64_t)getpid();
#endif
}
static bool plat_pid_alive(int64_t pid) {
#ifdef _WIN32
    HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;
    bool alive = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
    CloseHandle(h);
    return alive;
#else
    return kill((pid_t)pid, 0) == 0 || errno == EPERM;
#endif
}

#ifdef _WIN32
/* argv -> one command line, quoted the way the C runtime splits it back (CommandLineToArgvW's rules) */
static char *plat__cmdline(char *const argv[]) {
    size_t cap = 1;
    for (int i = 0; argv[i]; i++) cap += 2 * strlen(argv[i]) + 3;
    char *s = malloc(cap), *o = s;
    if (!s) return NULL;
    for (int i = 0; argv[i]; i++) {
        const char *a = argv[i];
        if (i) *o++ = ' ';
        bool quote = !*a || strpbrk(a, " \t\n\v\"");
        if (quote) *o++ = '"';
        for (const char *c = a;; c++) {
            size_t bs = 0;
            while (*c == '\\') { bs++; c++; }
            if (!*c) { if (quote) bs *= 2; while (bs--) *o++ = '\\'; break; }
            if (*c == '"') { bs = bs * 2 + 1; }
            while (bs--) *o++ = '\\';
            *o++ = *c;
        }
        if (quote) *o++ = '"';
    }
    *o = 0;
    return s;
}
static HANDLE plat__log_handle(const char *log) {   /* append; inheritable */
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    return CreateFileA(log, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
}
static HANDLE plat__inheritable(HANDLE h) {
    HANDLE d = INVALID_HANDLE_VALUE;
    if (h && h != INVALID_HANDLE_VALUE) DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &d, 0, TRUE, DUPLICATE_SAME_ACCESS);
    return d;
}
#endif

/* runs argv[0] (a path) to the end. OUT / ERR: files its stdout / stderr are appended to (the same path: one file);
   NULL: this program's stdout / stderr. Returns its exit code, or -1 when it could not start. */
static int plat_run_io(char *const argv[], const char *out, const char *err) {
    fflush(stdout);
    fflush(stderr);
#ifdef _WIN32
    HANDLE ho = out ? plat__log_handle(out) : plat__inheritable(GetStdHandle(STD_OUTPUT_HANDLE));
    HANDLE he = err && out && !strcmp(err, out) ? plat__inheritable(ho) : err ? plat__log_handle(err) : plat__inheritable(GetStdHandle(STD_ERROR_HANDLE));
    HANDLE in = plat__inheritable(GetStdHandle(STD_INPUT_HANDLE));
    STARTUPINFOA si = {sizeof si};
    PROCESS_INFORMATION pi;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in; si.hStdOutput = ho; si.hStdError = he;
    char *cmd = plat__cmdline(argv);
    BOOL ok = cmd && CreateProcessA(argv[0], cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi);
    free(cmd);
    if (ho != INVALID_HANDLE_VALUE) CloseHandle(ho);
    if (he != INVALID_HANDLE_VALUE) CloseHandle(he);
    if (in != INVALID_HANDLE_VALUE) CloseHandle(in);
    if (!ok) return -1;
    DWORD code = 1;
    WaitForSingleObject(pi.hProcess, INFINITE);
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    return (int)code;
#else
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int fo = out ? open(out, O_WRONLY | O_CREAT | O_APPEND, 0644) : dup(1);
        int fe = err && out && !strcmp(err, out) ? dup(fo) : err ? open(err, O_WRONLY | O_CREAT | O_APPEND, 0644) : dup(2);
        if (fo < 0 || fe < 0) _exit(127);
        dup2(fo, 1);
        dup2(fe, 2);
        execv(argv[0], argv);
        _exit(127);
    }
    int st;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(st)) return -1;
    return WEXITSTATUS(st) == 127 ? -1 : WEXITSTATUS(st);
#endif
}
/* plat_run_io with both outputs appended to LOG; NULL: both to this program's stderr */
static int plat_run(char *const argv[], const char *log) {
#ifdef _WIN32
    if (!log) {   /* stdout to this program's stderr */
        fflush(stdout); fflush(stderr);
        HANDLE e = plat__inheritable(GetStdHandle(STD_ERROR_HANDLE)), in = plat__inheritable(GetStdHandle(STD_INPUT_HANDLE));
        STARTUPINFOA si = {sizeof si};
        PROCESS_INFORMATION pi;
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = in; si.hStdOutput = e; si.hStdError = e;
        char *cmd = plat__cmdline(argv);
        BOOL ok = cmd && CreateProcessA(argv[0], cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi);
        free(cmd);
        if (e != INVALID_HANDLE_VALUE) CloseHandle(e);
        if (in != INVALID_HANDLE_VALUE) CloseHandle(in);
        if (!ok) return -1;
        DWORD code = 1;
        WaitForSingleObject(pi.hProcess, INFINITE);
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
        return (int)code;
    }
    return plat_run_io(argv, log, log);
#else
    if (log) return plat_run_io(argv, log, log);
    fflush(stdout); fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) { dup2(2, 1); execv(argv[0], argv); _exit(127); }
    int st;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(st)) return -1;
    return WEXITSTATUS(st) == 127 ? -1 : WEXITSTATUS(st);
#endif
}

/* A child with its stdin and stdout piped to this process (KataGo's analysis engine): argv[0] is looked up on PATH;
   its stderr is appended to STDERR_LOG. Writes never block: plat_proc_write takes what fits now (Linux: the pipe,
   non-blocking) or everything (Windows: a writer thread drains a buffer). */
typedef struct PlatProc {
#ifdef _WIN32
    HANDLE process, in, out, thread, wake;
    CRITICAL_SECTION lock;
    char *buf; size_t n, cap;   /* bytes waiting for the writer thread */
    bool closing, broken;
#else
    pid_t pid;
    int in, out;
#endif
} PlatProc;

#ifdef _WIN32
static DWORD WINAPI plat__writer(LPVOID arg) {
    PlatProc *p = arg;
    char *mine = NULL; size_t cap = 0;
    for (;;) {
        EnterCriticalSection(&p->lock);
        while (!p->n && !p->closing) { LeaveCriticalSection(&p->lock); WaitForSingleObject(p->wake, INFINITE); EnterCriticalSection(&p->lock); }
        size_t n = p->n;
        bool closing = p->closing;
        if (n > cap) { char *w = realloc(mine, n); if (w) { mine = w; cap = n; } else n = 0; }
        if (n) { memcpy(mine, p->buf, n); p->n = 0; }
        LeaveCriticalSection(&p->lock);
        for (size_t at = 0; at < n;) {
            DWORD w = 0;
            if (!WriteFile(p->in, mine + at, (DWORD)(n - at > 0x10000000 ? 0x10000000 : n - at), &w, NULL)) { p->broken = true; break; }
            at += w;
        }
        if (p->broken || (closing && !n)) break;
    }
    free(mine);
    CloseHandle(p->in);
    p->in = NULL;
    return 0;
}
#endif

static PlatProc *plat_proc_start(char *const argv[], const char *stderr_log) {
    PlatProc *p = calloc(1, sizeof *p);
    if (!p) return NULL;
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE in_r, in_w, out_r, out_w;
    if (!CreatePipe(&in_r, &in_w, &sa, 1 << 16)) { free(p); return NULL; }
    if (!CreatePipe(&out_r, &out_w, &sa, 1 << 20)) { CloseHandle(in_r); CloseHandle(in_w); free(p); return NULL; }
    SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    HANDLE err = stderr_log ? plat__log_handle(stderr_log) : plat__inheritable(GetStdHandle(STD_ERROR_HANDLE));
    STARTUPINFOA si = {sizeof si};
    PROCESS_INFORMATION pi;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in_r; si.hStdOutput = out_w; si.hStdError = err;
    char *cmd = plat__cmdline(argv);
    BOOL ok = cmd && CreateProcessA(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    free(cmd);
    CloseHandle(in_r); CloseHandle(out_w);
    if (err != INVALID_HANDLE_VALUE) CloseHandle(err);
    if (!ok) { CloseHandle(in_w); CloseHandle(out_r); free(p); return NULL; }
    CloseHandle(pi.hThread);
    p->process = pi.hProcess; p->in = in_w; p->out = out_r;
    InitializeCriticalSection(&p->lock);
    p->wake = CreateEventA(NULL, FALSE, FALSE, NULL);
    p->thread = CreateThread(NULL, 0, plat__writer, p, 0, NULL);
#else
    int to_child[2], from_child[2];
    if (pipe(to_child)) { free(p); return NULL; }
    if (pipe(from_child)) { close(to_child[0]); close(to_child[1]); free(p); return NULL; }
    int log = stderr_log ? open(stderr_log, O_WRONLY | O_CREAT | O_APPEND, 0644) : dup(2);
    p->pid = fork();
    if (p->pid == 0) {
        dup2(to_child[0], 0); dup2(from_child[1], 1); if (log >= 0) dup2(log, 2);
        close(to_child[1]); close(from_child[0]);
        execvp(argv[0], argv);
        fprintf(stderr, "cannot start %s\n", argv[0]);
        _exit(127);
    }
    close(to_child[0]); close(from_child[1]);
    if (log >= 0) close(log);
    if (p->pid < 0) { close(to_child[1]); close(from_child[0]); free(p); return NULL; }
    p->in = to_child[1]; p->out = from_child[0];
    fcntl(p->in, F_SETFL, fcntl(p->in, F_GETFL) | O_NONBLOCK);
    signal(SIGPIPE, SIG_IGN);   /* a dead child: write fails with EPIPE instead of ending this process */
#endif
    return p;
}
/* waits up to MS for output to read (PLAT_READABLE, also at its end) or, with WANT_WRITE, room to write
   (PLAT_WRITABLE). 0: neither yet; -1: an error. */
static int plat_proc_wait(PlatProc *p, bool want_write, int ms) {
#ifdef _WIN32
    double until = plat_now() + ms / 1000.0;
    for (;;) {
        DWORD avail = 0;
        int r = 0;
        if (!PeekNamedPipe(p->out, NULL, 0, NULL, &avail, NULL) || avail) r |= PLAT_READABLE;   /* data, or the end */
        if (want_write && p->in && !p->broken) r |= PLAT_WRITABLE;
        if (r || plat_now() >= until) return r;
        Sleep(2);
    }
#else
    struct pollfd fds[2] = {{p->out, POLLIN, 0}, {p->in, POLLOUT, 0}};
    int nf = want_write && p->in >= 0 ? 2 : 1;
    int pr = poll(fds, (nfds_t)nf, ms);
    if (pr < 0) return errno == EINTR ? 0 : -1;
    int r = 0;
    if (fds[0].revents & (POLLIN | POLLHUP | POLLERR)) r |= PLAT_READABLE;
    if (nf == 2 && (fds[1].revents & (POLLOUT | POLLERR | POLLHUP))) r |= PLAT_WRITABLE;
    return r;
#endif
}
/* bytes taken (0: none fit now), or -1 when the child no longer reads */
static long plat_proc_write(PlatProc *p, const void *data, size_t n) {
#ifdef _WIN32
    if (p->broken || !p->in) return -1;
    EnterCriticalSection(&p->lock);
    if (p->n + n > p->cap) {
        size_t nc = (p->n + n) * 2;
        char *w = realloc(p->buf, nc);
        if (!w) { LeaveCriticalSection(&p->lock); return 0; }
        p->buf = w; p->cap = nc;
    }
    memcpy(p->buf + p->n, data, n);
    p->n += n;
    LeaveCriticalSection(&p->lock);
    SetEvent(p->wake);
    return (long)n;
#else
    ssize_t w = write(p->in, data, n);
    if (w >= 0) return (long)w;
    return errno == EAGAIN || errno == EINTR ? 0 : -1;
#endif
}
/* after PLAT_READABLE: bytes read, 0 at the end of the output, -1 on an error */
static long plat_proc_read(PlatProc *p, void *buf, size_t n) {
#ifdef _WIN32
    DWORD avail = 0, got = 0;
    if (!PeekNamedPipe(p->out, NULL, 0, NULL, &avail, NULL)) return GetLastError() == ERROR_BROKEN_PIPE ? 0 : -1;
    if (!avail) return 0;
    if (!ReadFile(p->out, buf, (DWORD)(n < avail ? n : avail), &got, NULL)) return GetLastError() == ERROR_BROKEN_PIPE ? 0 : -1;
    return (long)got;
#else
    ssize_t r;
    while ((r = read(p->out, buf, n)) < 0 && errno == EINTR) {}
    return (long)r;
#endif
}
static bool plat_proc_alive(PlatProc *p) {
#ifdef _WIN32
    return WaitForSingleObject(p->process, 0) == WAIT_TIMEOUT;
#else
    int st;
    return waitpid(p->pid, &st, WNOHANG) == 0;
#endif
}
static void plat_proc_close_in(PlatProc *p) {   /* end of input: the child sees EOF once what was written is sent */
#ifdef _WIN32
    EnterCriticalSection(&p->lock);
    p->closing = true;
    LeaveCriticalSection(&p->lock);
    SetEvent(p->wake);
#else
    if (p->in >= 0) { close(p->in); p->in = -1; }
#endif
}
static void plat__proc_free(PlatProc *p) {
#ifdef _WIN32
    plat_proc_close_in(p);
    if (p->thread) { if (WaitForSingleObject(p->thread, 5000) == WAIT_TIMEOUT) TerminateThread(p->thread, 0); CloseHandle(p->thread); }
    if (p->in) CloseHandle(p->in);
    CloseHandle(p->out); CloseHandle(p->process); CloseHandle(p->wake);
    DeleteCriticalSection(&p->lock);
    free(p->buf);
#else
    if (p->in >= 0) close(p->in);
    close(p->out);
#endif
    free(p);
}
static void plat_proc_kill(PlatProc *p) {   /* ends the child now and frees P */
#ifdef _WIN32
    TerminateProcess(p->process, 1);
    WaitForSingleObject(p->process, INFINITE);
#else
    kill(p->pid, SIGKILL);
    waitpid(p->pid, NULL, 0);
#endif
    plat__proc_free(p);
}
static void plat_proc_end(PlatProc *p, int timeout_ms) {   /* closes its input, waits up to TIMEOUT_MS, then kills; frees P */
    plat_proc_close_in(p);
    double until = plat_now() + timeout_ms / 1000.0;
    while (plat_proc_alive(p) && plat_now() < until) plat_sleep_ms(100);
    if (plat_proc_alive(p)) { plat_proc_kill(p); return; }
#ifndef _WIN32
    waitpid(p->pid, NULL, 0);
#endif
    plat__proc_free(p);
}
#endif
