#include "gguf_loader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <regex>
#include <stdexcept>
#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hf {

namespace {

class MemReader {
public:
    MemReader(const uint8_t* base, size_t size, size_t start_pos = 0)
        : base_(base), size_(size), pos_(start_pos) {}

    template <typename T>
    T read() {
        if (pos_ + sizeof(T) > size_) {
            throw std::runtime_error("GgufLoader: unexpected EOF");
        }
        T val;
        std::memcpy(&val, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return val;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (pos_ + len > size_) {
            throw std::runtime_error("GgufLoader: string exceeds file size");
        }
        std::string s(reinterpret_cast<const char*>(base_ + pos_), size_t(len));
        pos_ += size_t(len);
        return s;
    }

    void skip(size_t n) {
        if (pos_ + n > size_) {
            throw std::runtime_error("GgufLoader: skip exceeds file size");
        }
        pos_ += n;
    }

    size_t pos() const { return pos_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

void skip_gguf_value(MemReader& r, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: r.skip(1); break;
        case 2: case 3: r.skip(2); break;
        case 4: case 5: case 6: r.skip(4); break;
        case 10: case 11: case 12: r.skip(8); break;
        case 8: (void)r.read_str(); break;
        case 9: {
            uint32_t elem_type = r.read<uint32_t>();
            uint64_t count = r.read<uint64_t>();
            if (elem_type == 0 || elem_type == 1 || elem_type == 7) {
                r.skip(size_t(count));
            } else if (elem_type == 2 || elem_type == 3) {
                r.skip(size_t(count) * 2);
            } else if (elem_type == 4 || elem_type == 5 || elem_type == 6) {
                r.skip(size_t(count) * 4);
            } else if (elem_type == 10 || elem_type == 11 || elem_type == 12) {
                r.skip(size_t(count) * 8);
            } else {
                for (uint64_t i = 0; i < count; ++i) skip_gguf_value(r, elem_type);
            }
            break;
        }
        default:
            throw std::runtime_error("GgufLoader: unknown KV value type " + std::to_string(vtype));
    }
}

size_t ggml_nbytes(uint32_t type, size_t nelems) {
    const int bs = ggml_type_block_size(type);
    const int bb = ggml_type_block_bytes(type);
    if (bs <= 0 || bb <= 0) return 0;
    return (nelems / size_t(bs)) * size_t(bb);
}

int64_t read_scalar_as_i64(MemReader& r, uint32_t et) {
    switch (et) {
        case 0:  return int64_t(r.read<uint8_t>());
        case 1:  return int64_t(r.read<int8_t>());
        case 2:  return int64_t(r.read<uint16_t>());
        case 3:  return int64_t(r.read<int16_t>());
        case 4:  return int64_t(r.read<uint32_t>());
        case 5:  return int64_t(r.read<int32_t>());
        case 7:  return int64_t(r.read<uint8_t>() != 0);
        case 10: return int64_t(r.read<uint64_t>());
        case 11: return r.read<int64_t>();
        default:
            throw std::runtime_error("GgufLoader: non-integer array elem_type " + std::to_string(et));
    }
}

bool is_int_gguf_type(uint32_t et) {
    return et == 0 || et == 1 || et == 2 || et == 3 || et == 4 || et == 5 || et == 7 || et == 10 || et == 11;
}

std::vector<std::string> discover_gguf_shards(const std::string& input_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string first_file = input_path;
    if (fs::is_directory(input_path, ec)) {
        std::vector<std::string> files;
        for (const auto& e : fs::directory_iterator(input_path, ec)) {
            if (!e.is_regular_file(ec)) continue;
            const std::string fn = e.path().filename().string();
            if (fn.size() < 5 || fn.compare(fn.size() - 5, 5, ".gguf") != 0) continue;
            if (fn.rfind("mmproj", 0) == 0 || fn.rfind("dspark", 0) == 0 || fn.rfind("DSpark", 0) == 0) continue;
            files.push_back(e.path().string());
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            throw std::runtime_error("GgufLoader: no .gguf files found in directory " + input_path);
        }
        // Prefer shard 00001 if present
        for (const auto& p : files) {
            if (p.find("-00001-of-") != std::string::npos) {
                first_file = p;
                break;
            }
        }
        if (first_file == input_path) first_file = files.front();
    }

    // Check for multi-shard naming pattern: <prefix>-00001-of-0000N.gguf
    static const std::regex kSplitRe(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (std::regex_match(first_file, m, kSplitRe)) {
        const std::string prefix = m[1].str();
        const int count = std::stoi(m[3].str());
        if (count > 1 && count <= 256) {
            std::vector<std::string> shards;
            shards.reserve(size_t(count));
            for (int i = 1; i <= count; ++i) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, count);
                std::string sp = prefix + buf;
                if (!fs::exists(sp, ec)) {
                    throw std::runtime_error("GgufLoader: missing GGUF shard " + sp);
                }
                shards.push_back(std::move(sp));
            }
            return shards;
        }
    }
    return {first_file};
}

} // namespace

GgufLoader::~GgufLoader() {
    close();
}

void GgufLoader::close() {
    for (auto& s : shards_) {
#if defined(_WIN32)
        if (s.addr) {
            hf::win::FileMap fm;
            fm.addr    = s.addr;
            fm.size    = s.size;
            fm.file    = static_cast<HANDLE>(s.win_file);
            fm.mapping = static_cast<HANDLE>(s.win_mapping);
            hf::win::unmap_file(fm);
        }
#else
        if (s.addr && s.addr != MAP_FAILED) {
            munmap(s.addr, s.size);
        }
        if (s.fd >= 0) {
            ::close(s.fd);
        }
#endif
    }
    shards_.clear();
    kv_str_.clear();
    kv_int_.clear();
    kv_flt_.clear();
    kv_int_arr_.clear();
    kv_arr_spans_.clear();
    tensors_.clear();
}

void GgufLoader::open_one_shard(const std::string& path, bool load_kv) {
    Shard sh;
    sh.path = path;
#if defined(_WIN32)
    hf::win::FileMap fm;
    std::string err;
    if (!hf::win::map_file_read(path, fm, err)) {
        throw std::runtime_error("GgufLoader: " + err);
    }
    sh.size        = fm.size;
    sh.addr        = fm.addr;
    sh.win_file    = fm.file;
    sh.win_mapping = fm.mapping;
    if (sh.size < 24) {
        hf::win::unmap_file(fm);
        throw std::runtime_error("GgufLoader: invalid file " + path);
    }
#else
    sh.fd = ::open(path.c_str(), O_RDONLY);
    if (sh.fd < 0) {
        throw std::runtime_error("GgufLoader: failed to open " + path);
    }
    struct stat st{};
    if (fstat(sh.fd, &st) != 0 || st.st_size < 24) {
        ::close(sh.fd);
        throw std::runtime_error("GgufLoader: invalid file " + path);
    }
    sh.size = size_t(st.st_size);
    sh.addr = mmap(nullptr, sh.size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
    if (sh.addr == MAP_FAILED) {
        ::close(sh.fd);
        throw std::runtime_error("GgufLoader: mmap failed for " + path);
    }
#endif

    const int shard_idx = static_cast<int>(shards_.size());
    shards_.push_back(sh);

    MemReader r(static_cast<const uint8_t*>(sh.addr), sh.size);
    uint32_t magic = r.read<uint32_t>();
    if (magic != 0x46554747u) { // "GGUF"
        throw std::runtime_error("GgufLoader: bad magic in " + path);
    }
    uint32_t version = r.read<uint32_t>();
    if (version < 2 || version > 3) {
        throw std::runtime_error("GgufLoader: unsupported GGUF version " + std::to_string(version));
    }
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv = r.read<uint64_t>();

    // Parse KV metadata
    size_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.read_str();
        uint32_t vt = r.read<uint32_t>();
        if (!load_kv) {
            if (key == "general.alignment" && (vt == 4 || vt == 5 || vt == 10 || vt == 11)) {
                align = size_t(read_scalar_as_i64(r, vt));
            } else {
                skip_gguf_value(r, vt);
            }
            continue;
        }
        switch (vt) {
            case 0: kv_int_[key] = int64_t(r.read<uint8_t>()); break;
            case 1: kv_int_[key] = int64_t(r.read<int8_t>()); break;
            case 2: kv_int_[key] = int64_t(r.read<uint16_t>()); break;
            case 3: kv_int_[key] = int64_t(r.read<int16_t>()); break;
            case 4: kv_int_[key] = int64_t(r.read<uint32_t>()); break;
            case 5: kv_int_[key] = int64_t(r.read<int32_t>()); break;
            case 6: kv_flt_[key] = double(r.read<float>()); break;
            case 7: kv_int_[key] = int64_t(r.read<uint8_t>() != 0); break;
            case 8: kv_str_[key] = r.read_str(); break;
            case 10: kv_int_[key] = int64_t(r.read<uint64_t>()); break;
            case 11: kv_int_[key] = r.read<int64_t>(); break;
            case 12: kv_flt_[key] = r.read<double>(); break;
            case 9: {
                uint32_t elem_type = r.read<uint32_t>();
                uint64_t count = r.read<uint64_t>();
                size_t data_pos = r.pos();
                kv_arr_spans_[key] = ArraySpan{shard_idx, elem_type, count, data_pos};
                if (is_int_gguf_type(elem_type) && count <= 1024) {
                    std::vector<int64_t> arr;
                    arr.reserve(size_t(count));
                    for (uint64_t j = 0; j < count; ++j) {
                        arr.push_back(read_scalar_as_i64(r, elem_type));
                    }
                    kv_int_arr_[key] = std::move(arr);
                } else if (elem_type == 0 || elem_type == 1 || elem_type == 7) {
                    r.skip(size_t(count));
                } else if (elem_type == 2 || elem_type == 3) {
                    r.skip(size_t(count) * 2);
                } else if (elem_type == 4 || elem_type == 5 || elem_type == 6) {
                    r.skip(size_t(count) * 4);
                } else if (elem_type == 10 || elem_type == 11 || elem_type == 12) {
                    r.skip(size_t(count) * 8);
                } else {
                    for (uint64_t j = 0; j < count; ++j) skip_gguf_value(r, elem_type);
                }
                break;
            }
            default: skip_gguf_value(r, vt); break;
        }
        if (key == "general.alignment" && kv_int_.count(key)) {
            align = size_t(kv_int_[key]);
        }
    }

    // Parse tensor directory
    std::vector<GgufTensorInfo> list;
    list.reserve(size_t(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo ti;
        ti.name = r.read_str();
        uint32_t nd = r.read<uint32_t>();
        ti.dims.resize(nd);
        size_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            ti.dims[d] = int64_t(r.read<uint64_t>());
            ne *= size_t(ti.dims[d]);
        }
        ti.type = r.read<uint32_t>();
        ti.shard_idx = shard_idx;
        ti.data_offset = size_t(r.read<uint64_t>()); // relative to data_base
        ti.nbytes = ggml_nbytes(ti.type, ne);
        list.push_back(std::move(ti));
    }

    if (align == 0) align = 32;
    const size_t data_base = (r.pos() + align - 1) & ~(align - 1);
    shards_[shard_idx].data_base = data_base;

    // Fill unknown nbytes from adjacent offsets if needed
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i].nbytes == 0) {
            const size_t nxt = (i + 1 < list.size()) ? list[i + 1].data_offset : (sh.size - data_base);
            list[i].nbytes = nxt - list[i].data_offset;
        }
        list[i].data_offset += data_base;
        tensors_[list[i].name] = std::move(list[i]);
    }
}

void GgufLoader::open(const std::string& path) {
    close();
    try {
        const auto shard_paths = discover_gguf_shards(path);
        for (size_t i = 0; i < shard_paths.size(); ++i) {
            open_one_shard(shard_paths[i], /*load_kv=*/(i == 0));
        }
        std::printf("[GgufLoader] Opened %s (%zu shard%s, %zu tensors, arch=%s)\n",
                    shard_paths.front().c_str(),
                    shards_.size(), shards_.size() == 1 ? "" : "s",
                    tensors_.size(),
                    get_string("general.architecture", "unknown").c_str());
    } catch (...) {
        close();
        throw;
    }
}

bool GgufLoader::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const GgufTensorInfo& GgufLoader::get_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("GgufLoader: tensor not found: " + name);
    }
    return it->second;
}

const void* GgufLoader::raw_ptr(const std::string& name) const {
    const auto& ti = get_tensor(name);
    return static_cast<const uint8_t*>(shards_[ti.shard_idx].addr) + ti.data_offset;
}

int GgufLoader::shard_fd(int shard_idx) const {
    if (shard_idx < 0 || shard_idx >= static_cast<int>(shards_.size())) return -1;
    return shards_[shard_idx].fd;
}

std::string GgufLoader::get_string(const std::string& key, const std::string& def) const {
    auto it = kv_str_.find(key);
    return (it != kv_str_.end()) ? it->second : def;
}

int64_t GgufLoader::get_int(const std::string& key, int64_t def) const {
    auto it = kv_int_.find(key);
    return (it != kv_int_.end()) ? it->second : def;
}

double GgufLoader::get_float(const std::string& key, double def) const {
    auto it = kv_flt_.find(key);
    return (it != kv_flt_.end()) ? it->second : def;
}

std::vector<int64_t> GgufLoader::get_int_array(const std::string& key) const {
    auto it = kv_int_arr_.find(key);
    if (it != kv_int_arr_.end()) return it->second;
    auto sp = kv_arr_spans_.find(key);
    if (sp == kv_arr_spans_.end()) return {};
    const auto& span = sp->second;
    if (!is_int_gguf_type(span.elem_type)) return {};
    const auto& sh = shards_[span.shard_idx];
    MemReader r(static_cast<const uint8_t*>(sh.addr), sh.size, span.data_pos);
    std::vector<int64_t> out;
    out.reserve(size_t(span.count));
    for (uint64_t i = 0; i < span.count; ++i) {
        out.push_back(read_scalar_as_i64(r, span.elem_type));
    }
    return out;
}

std::vector<std::string> GgufLoader::read_string_array(const std::string& key) const {
    auto sp = kv_arr_spans_.find(key);
    if (sp == kv_arr_spans_.end() || sp->second.elem_type != 8) return {};
    const auto& span = sp->second;
    const auto& sh = shards_[span.shard_idx];
    MemReader r(static_cast<const uint8_t*>(sh.addr), sh.size, span.data_pos);
    std::vector<std::string> out;
    out.reserve(size_t(span.count));
    for (uint64_t i = 0; i < span.count; ++i) {
        out.push_back(r.read_str());
    }
    return out;
}

std::vector<int32_t> GgufLoader::read_i32_array(const std::string& key) const {
    auto sp = kv_arr_spans_.find(key);
    if (sp == kv_arr_spans_.end() || !is_int_gguf_type(sp->second.elem_type)) return {};
    const auto& span = sp->second;
    const auto& sh = shards_[span.shard_idx];
    MemReader r(static_cast<const uint8_t*>(sh.addr), sh.size, span.data_pos);
    std::vector<int32_t> out;
    out.reserve(size_t(span.count));
    for (uint64_t i = 0; i < span.count; ++i) {
        out.push_back(static_cast<int32_t>(read_scalar_as_i64(r, span.elem_type)));
    }
    return out;
}

std::string GgufLoader::peek_architecture(const std::string& path) {
    try {
        const auto shard_paths = discover_gguf_shards(path);
        const std::string& p = shard_paths.front();
        void* addr = nullptr;
        size_t map_len = 0;
#if defined(_WIN32)
        HANDLE h = ::CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return "";
        LARGE_INTEGER fsz{};
        if (!::GetFileSizeEx(h, &fsz) || fsz.QuadPart < 24) { ::CloseHandle(h); return ""; }
        // Map up to first 64 MiB (always covers GGUF KV header, even with 248K vocab)
        map_len = std::min<size_t>(size_t(fsz.QuadPart), 64ULL << 20);
        HANDLE m = ::CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        ::CloseHandle(h);
        if (!m) return "";
        addr = ::MapViewOfFile(m, FILE_MAP_READ, 0, 0, map_len);
        ::CloseHandle(m);
#else
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return "";
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 24) { ::close(fd); return ""; }
        // Map up to first 64 MiB (always covers GGUF KV header, even with 248K vocab)
        map_len = std::min<size_t>(size_t(st.st_size), 64ULL << 20);
        addr = mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (addr == MAP_FAILED) return "";
#endif
        if (!addr) return "";
        std::string arch;
        try {
            MemReader r(static_cast<const uint8_t*>(addr), map_len);
            if (r.read<uint32_t>() == 0x46554747u) {
                uint32_t ver = r.read<uint32_t>();
                if (ver >= 2 && ver <= 3) {
                    (void)r.read<uint64_t>(); // n_tensors
                    uint64_t n_kv = r.read<uint64_t>();
                    for (uint64_t i = 0; i < n_kv; ++i) {
                        std::string key = r.read_str();
                        uint32_t vt = r.read<uint32_t>();
                        if (key == "general.architecture" && vt == 8) {
                            arch = r.read_str();
                            break;
                        }
                        skip_gguf_value(r, vt);
                    }
                }
            }
        } catch (...) {}
#if defined(_WIN32)
        ::UnmapViewOfFile(addr);
#else
        munmap(addr, map_len);
#endif
        return arch;
    } catch (...) {
        return "";
    }
}

void parallel_for_host(int n, int max_threads, void (*fn)(int, void*), void* ctx) {
    if (n <= 0) return;
    if (n == 1 || max_threads <= 1) {
        for (int i = 0; i < n; ++i) fn(i, ctx);
        return;
    }
    const int nt = (max_threads > 0 && max_threads < n) ? max_threads : n;
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int i = 0; i < n; ++i) {
        fn(i, ctx);
    }
}

} // namespace hf
