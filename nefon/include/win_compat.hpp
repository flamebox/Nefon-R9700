#pragma once
// Minimal POSIX -> Windows compatibility layer for the nefon Windows HIP build.
// On non-Windows platforms this header expands to nothing.

#if defined(_WIN32)

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <string>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>

// windows.h still defines the 16-bit segment keywords as empty macros; any
// ordinary identifier called `near` or `far` would silently disappear.
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif

// --- environment -----------------------------------------------------------
// MSVC has no setenv/unsetenv; _putenv_s is the equivalent.
inline int setenv(const char* name, const char* value, int overwrite) {
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value);
}
inline int unsetenv(const char* name) { return _putenv_s(name, ""); }

// --- madvise ----------------------------------------------------------------
// Windows has no madvise; the hints nefon gives (MADV_RANDOM / MADV_WILLNEED /
// MADV_HUGEPAGE / MADV_NOHUGEPAGE) are Linux-only performance hints, so a no-op
// keeps the semantics.
#ifndef MADV_RANDOM
#define MADV_RANDOM 1
#endif
#ifndef MADV_WILLNEED
#define MADV_WILLNEED 3
#endif
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_NOHUGEPAGE
#define MADV_NOHUGEPAGE 15
#endif
inline int madvise(void* /*addr*/, size_t /*len*/, int /*advice*/) { return 0; }

namespace hf::win {

// --- aligned allocation -----------------------------------------------------
inline int posix_memalign(void** out, size_t align, size_t bytes) {
    void* p = _aligned_malloc(bytes, align);
    if (!p) return ENOMEM;
    *out = p;
    return 0;
}
inline void aligned_free(void* p) { _aligned_free(p); }

// --- anonymous mapping ------------------------------------------------------
inline void* anon_map(size_t bytes) {
    return ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}
inline void anon_unmap(void* p) {
    if (p) ::VirtualFree(p, 0, MEM_RELEASE);
}

// --- file mapping -----------------------------------------------------------
// Shared helper for the three file-backed mappings in the engine (safetensors
// shards, ngram shards, prefix ring file). The engine's own structs keep the
// handles as raw void* so headers compiled for the device never see <windows.h>.
struct FileMap {
    HANDLE file    = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
    void*  addr    = nullptr;
    size_t size    = 0;
};

// Read-only mapping of an existing file.
inline bool map_file_read(const std::string& path, FileMap& out, std::string& err) {
    HANDLE h = ::CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "CreateFile failed for " + path;
        return false;
    }
    LARGE_INTEGER li{};
    if (!::GetFileSizeEx(h, &li) || li.QuadPart <= 0) {
        ::CloseHandle(h);
        err = "GetFileSizeEx failed for " + path;
        return false;
    }
    HANDLE m = ::CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) {
        ::CloseHandle(h);
        err = "CreateFileMapping failed for " + path;
        return false;
    }
    void* a = ::MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!a) {
        ::CloseHandle(m);
        ::CloseHandle(h);
        err = "MapViewOfFile failed for " + path;
        return false;
    }
    out.file    = h;
    out.mapping = m;
    out.addr    = a;
    out.size    = static_cast<size_t>(li.QuadPart);
    return true;
}

// Read/write mapping of a file grown to `bytes` (prefix ring backing file).
inline bool map_file_rw(const std::string& path, size_t bytes, FileMap& out, std::string& err) {
    HANDLE h = ::CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "CreateFile failed for " + path;
        return false;
    }
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(bytes);
    if (!::SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !::SetEndOfFile(h)) {
        ::CloseHandle(h);
        err = "SetEndOfFile failed for " + path;
        return false;
    }
    HANDLE m = ::CreateFileMappingA(h, nullptr, PAGE_READWRITE, 0, 0, nullptr);
    if (!m) {
        ::CloseHandle(h);
        err = "CreateFileMapping failed for " + path;
        return false;
    }
    void* a = ::MapViewOfFile(m, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0);
    if (!a) {
        ::CloseHandle(m);
        ::CloseHandle(h);
        err = "MapViewOfFile failed for " + path;
        return false;
    }
    out.file    = h;
    out.mapping = m;
    out.addr    = a;
    out.size    = bytes;
    return true;
}

inline void unmap_file(FileMap& f) {
    if (f.addr) ::UnmapViewOfFile(f.addr);
    if (f.mapping) ::CloseHandle(f.mapping);
    if (f.file && f.file != INVALID_HANDLE_VALUE) ::CloseHandle(f.file);
    f = FileMap{};
}

} // namespace hf::win

#endif // _WIN32
