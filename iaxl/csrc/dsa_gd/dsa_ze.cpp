// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// XPU counterpart of dsa_gd.c: maps Intel GPU memory for DSA through a CPU mmap of its dma-buf.

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>

#include <sys/mman.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <c10/xpu/XPUFunctions.h>

#include "dsa_gd.h"

namespace {

// TTM_BO_VM_NUM_PREFAULT pages: one touch populates this much.
constexpr size_t PREFAULT_STRIDE = 64 << 10;

struct Mapping {
    void *map;
    size_t map_size;
    char *ptr; // CPU address of the registered GPU pointer
    size_t bytes;
};

std::mutex g_mutex;
std::unordered_map<uint64_t, Mapping> g_mappings; // by registered GPU pointer

bool map_allocation(uint64_t dptr, size_t nbytes, Mapping &out) {
    ze_context_handle_t context;
    try {
        context = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(c10::xpu::get_device_context());
    } catch (const sycl::exception &e) {
        fprintf(stderr, "dsa: the XPU backend is not Level Zero: %s\n", e.what());
        return false;
    }
    const void *gpu_ptr = reinterpret_cast<const void *>(dptr);

    // The fd belongs to the driver, which closes it when the allocation is freed: never close it.
    ze_external_memory_export_fd_t export_fd = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD, nullptr,
                                                ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF, -1};
    ze_memory_allocation_properties_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    props.pNext = &export_fd;
    ze_device_handle_t device = nullptr;
    void *base = nullptr;
    size_t size = 0;
    ze_result_t rc = zeMemGetAllocProperties(context, gpu_ptr, &props, &device);
    if (rc == ZE_RESULT_SUCCESS)
        rc = zeMemGetAddressRange(context, gpu_ptr, &base, &size);
    if (rc != ZE_RESULT_SUCCESS || props.type != ZE_MEMORY_TYPE_DEVICE || export_fd.fd < 0) {
        fprintf(stderr, "dsa: dma-buf export of 0x%lx failed (ze_result=0x%x)\n", (unsigned long)dptr, rc);
        return false;
    }

    const size_t offset = dptr - reinterpret_cast<uint64_t>(base);
    if (offset + nbytes > size) {
        fprintf(stderr, "dsa: %zu bytes at 0x%lx exceed the GPU allocation\n", nbytes, (unsigned long)dptr);
        return false;
    }
    void *map = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, export_fd.fd, 0);
    if (map == MAP_FAILED) {
        perror("dsa: mmap of the GPU dma-buf failed");
        return false;
    }
    out = {map, size, static_cast<char *>(map) + offset, nbytes};

    // Populate the PTEs now so DSA does not take an I/O page fault on the first copy of each page.
    for (size_t off = 0; off < nbytes; off += PREFAULT_STRIDE)
        (void)*reinterpret_cast<volatile uint8_t *>(out.ptr + off);
    return true;
}

} // namespace

extern "C" int dsa_gd_default_register(uint64_t dptr, size_t nbytes) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_mappings.count(dptr))
        return 0;
    Mapping m;
    if (!map_allocation(dptr, nbytes, m))
        return -1;
    g_mappings.emplace(dptr, m);
    return 0;
}

extern "C" int dsa_gd_default_unregister(uint64_t dptr, size_t) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_mappings.find(dptr);
    if (it == g_mappings.end())
        return -1;
    munmap(it->second.map, it->second.map_size);
    g_mappings.erase(it);
    return 0;
}

extern "C" int dsa_gd_default_gpu_bar_addr(uint64_t gpu_ptr, size_t nbytes, void **cpu_out) {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const auto &[base, m] : g_mappings) {
        if (gpu_ptr >= base && gpu_ptr - base + nbytes <= m.bytes) {
            *cpu_out = m.ptr + (gpu_ptr - base);
            return 0;
        }
    }
    return -1;
}
