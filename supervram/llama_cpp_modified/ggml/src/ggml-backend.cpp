// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"
#include "ggml-backend-expert-scheduler.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <thread>
#include <condition_variable>
#include <vector>
#include <string>
#include <mutex>
#if defined(__linux__)
#include <atomic>
#include <deque>
#include <condition_variable>
#include <thread>
#include <fcntl.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    GGML_ASSERT(buf->iface.memset_tensor != NULL && "memset not implemented by backend buffer");

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    // graph view of this split
    struct ggml_cgraph graph;
};

// expert cache (SuperVRAM): compact device slots for host-resident MoE expert weights
#define GGML_SCHED_EXPERT_CACHE_PAD 512 // extra zeroed bytes after the last slot (MMQ reads a little past the end)
#define GGML_SCHED_EXPERT_CACHE_MAX_BATCH 4 // larger batches need most experts of every layer: use the regular offload path

// on-disk location of host expert weights (registered by the model loader)
struct ggml_expert_source {
    std::string path;
    uint64_t    offset;
};
static std::mutex g_expert_sources_mutex;
static std::unordered_map<const struct ggml_tensor *, ggml_expert_source> g_expert_sources;

void ggml_backend_expert_source_register(const struct ggml_tensor * tensor, const char * path, uint64_t file_offset) {
    std::lock_guard<std::mutex> lock(g_expert_sources_mutex);
    g_expert_sources[tensor] = { path, file_offset };
}

#if defined(__linux__)
// Fixed pool of threads doing blocking pread()s so that several O_DIRECT reads are in flight at once.
struct ggml_expert_io_job {
    int       fd;
    uint8_t * dst;    // 4 KiB aligned
    uint64_t  offset; // 4 KiB aligned
    size_t    len;    // multiple of 4 KiB
    size_t    need;   // bytes that must be present (the tail of the last read may lie past EOF)
};

struct ggml_expert_io_pool {
    std::vector<std::thread> threads;
    std::mutex               m;
    std::condition_variable  cv_work;
    std::condition_variable  cv_done;
    std::vector<ggml_expert_io_job> queue;
    size_t                   next    = 0;
    size_t                   pending = 0;
    bool                     stop    = false;
    std::atomic<int>         failed{0};
    // run_streamed(): (job index, read ok) in completion order, so the caller can act on each job as it lands
    bool                     streaming = false;
    std::vector<std::pair<size_t, bool>> completed;

    explicit ggml_expert_io_pool(int n_threads) {
        for (int i = 0; i < n_threads; i++) {
            threads.emplace_back([this] { loop(); });
        }
    }
    ~ggml_expert_io_pool() {
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }
    static bool read_full(const ggml_expert_io_job & j) {
        size_t done = 0;
        while (done < j.len) {
            const ssize_t n = pread(j.fd, j.dst + done, j.len - done, (off_t) (j.offset + done));
            if (n <= 0) {
                break;
            }
            done += (size_t) n;
        }
        return done >= j.need;
    }
    void loop() {
        for (;;) {
            ggml_expert_io_job job;
            size_t idx;
            {
                std::unique_lock<std::mutex> lock(m);
                cv_work.wait(lock, [this] { return stop || next < queue.size(); });
                if (stop) {
                    return;
                }
                idx = next++;
                job = queue[idx];
            }
            const bool ok = read_full(job);
            if (!ok) {
                failed = 1;
            }
            {
                std::lock_guard<std::mutex> lock(m);
                if (streaming) {
                    completed.emplace_back(idx, ok);
                }
                if (--pending == 0 || streaming) {
                    cv_done.notify_all();
                }
            }
        }
    }
    // blocks until all jobs are done; returns false if any read failed
    bool run(std::vector<ggml_expert_io_job> && jobs) {
        std::unique_lock<std::mutex> lock(m);
        failed  = 0;
        queue   = std::move(jobs);
        next    = 0;
        pending = queue.size();
        cv_work.notify_all();
        cv_done.wait(lock, [this] { return pending == 0; });
        return failed == 0;
    }
    // like run(), but calls on_done(job index) on the calling thread as soon as each job has been read successfully,
    // while the remaining reads are still in flight (SVRAM_IO_PIPELINE: issue the H2D copy of an expert as soon as it
    // lands instead of after the whole batch). Returns false if any read failed.
    template <typename F>
    bool run_streamed(std::vector<ggml_expert_io_job> && jobs, F && on_done) {
        std::unique_lock<std::mutex> lock(m);
        failed    = 0;
        queue     = std::move(jobs);
        next      = 0;
        pending   = queue.size();
        streaming = true;
        completed.clear();
        const size_t total = queue.size();
        cv_work.notify_all();
        size_t seen = 0;
        std::vector<std::pair<size_t, bool>> batch;
        while (seen < total) {
            cv_done.wait(lock, [&] { return completed.size() > seen; });
            batch.assign(completed.begin() + (std::ptrdiff_t) seen, completed.end());
            seen = completed.size();
            lock.unlock();
            for (const auto & c : batch) {
                if (c.second) {
                    on_done(c.first);
                }
            }
            lock.lock();
        }
        streaming = false;
        return failed == 0;
    }
};
#endif

struct ggml_backend_sched_expert_tensor {
    struct ggml_tensor *  weight     = nullptr; // host weight {ne0, ne1, n_expert}
    int                   backend_id = -1;      // device backend that executes the consuming MUL_MAT_ID
    ggml_backend_buffer_t buffer     = nullptr; // device buffer: [slots | pad | ids remap]
    size_t                slots_nbytes = 0;
    size_t                ids_offset   = 0;
    size_t                ids_nbytes   = 0;     // capacity for the remapped ids
    int64_t               n_expert    = 0;
    size_t                expert_size = 0;      // nb[2]
    int                   n_slots     = 0;

    std::vector<int32_t>  slot_of_expert;       // [n_expert]  -1 when not resident
    std::vector<int32_t>  expert_of_slot;       // [n_slots]   -1 when empty
    std::vector<uint64_t> last_use;             // [n_slots]   tick of last use
    std::vector<uint32_t> use_count;            // [n_slots]
    uint64_t              tick = 0;
    std::vector<float>    spec_score;           // ASS: decayed per-expert recency/frequency, [n_expert], independent of slot residency (classic/direct-io tier; layer/kind below are reused, previously zero-copy-only)

    // per-graph tensors, live in sched->ctx and are rebuilt by ggml_backend_sched_split_graph
    struct ggml_tensor * slots_view = nullptr;  // {ne0, ne1, n_slots} on the device, pre-allocated in `buffer`
    struct ggml_tensor * ids_remap  = nullptr;  // same layout as the node's ids tensor, pre-allocated in `buffer`
    struct ggml_tensor * ids_orig   = nullptr;  // the node's original ids tensor (logical expert ids)

    std::vector<int32_t> remap_host;            // per-tensor: the id upload of one weight must not overwrite another's

    // zero-copy tier: pointer to the expert weights (int64 per expert) read by the CUDA kernel
    struct ggml_tensor * ptr_table = nullptr;   // per-graph tensor object, rebuilt for every graph
    struct ggml_tensor * cnt_table = nullptr;   // per-graph tensor object for the kernel's per-expert use counters
    struct ggml_tensor * slots_persist = nullptr; // graph-independent descriptor of the slot buffer (promotion and warm-start copies)
    int                  ctl_index = -1;        // position of this weight in the shared control block
    int                  layer     = -1;
    int                  kind      = -1;        // 0 = gate, 1 = up, 2 = down

    // direct-I/O source (-1 when the weight is read through the mmap)
    int      src_fd     = -1;
    uint64_t src_offset = 0;                    // file offset of the weight's data
};

struct ggml_backend_sched_expert_cache {
    struct ggml_backend_sched_expert_cache_params params;
    struct ggml_backend_sched_expert_cache_stats  stats;
    std::unordered_map<struct ggml_tensor *, ggml_backend_sched_expert_tensor> tensors;
    bool layout_dirty = true;

    // direct I/O (Linux, SVRAM_DIRECT_IO=1): O_DIRECT reads into a pinned staging buffer, then async H2D copies
    bool     zero_copy      = false;            // experts run from pinned host RAM through pointer tables (no per-layer host round trip)

    // zero-copy tier control block: pointer tables and use counters of all cached weights, contiguous, so that one
    // copy pushes all tables and one copy reads all counters
    ggml_backend_buffer_t ctl_buffer = nullptr;
    struct ggml_context * ctl_ctx    = nullptr;
    struct ggml_tensor *  ctl_ptr_view = nullptr;
    struct ggml_tensor *  ctl_cnt_view = nullptr;
    int64_t  ctl_stride     = 0;                // experts per table
    size_t   ctl_ptr_bytes  = 0;
    std::vector<int64_t>  shadow;               // host copy of the pointer tables
    std::vector<uint32_t> counts, prev_counts;
    ggml_backend_t copy_backend = nullptr;      // second stream: background promotion copies
    // helper thread that enqueues the promotion copies (a CUDA copy call can block for as long as the copy engine queue is full)
    struct ggml_promote_job { struct ggml_tensor * dst; const void * src; size_t off; size_t size; };
    std::thread              worker;
    std::mutex               wmtx;
    std::condition_variable  wcv, wcv_idle;
    std::vector<ggml_promote_job> wjobs;
    bool                     wbusy = false;
    bool                     wstop = false;
    struct ggml_tensor * xfer_src = nullptr;    // descriptors for device-to-device slot copies (data pointers are set per copy)
    struct ggml_tensor * xfer_dst = nullptr;
    double   prof_ms[8]     = {0};              // SVRAM_PROMOTE_PROFILE: time per promotion-step section
    int64_t  prof_steps     = 0;
    bool     prof           = false;
    bool     check          = false;            // SVRAM_PROMOTE_CHECK: verify promoted data and residency bookkeeping
    bool     debug_sync     = false;            // SVRAM_PROMOTE_SYNC: finish all copies before the next graph
    int64_t  check_errors   = 0;
    struct ggml_pending_promotion { int layer; int64_t expert; int slot; };
    std::vector<ggml_pending_promotion> pending;
    std::map<int, ggml_backend_sched_expert_tensor *[3]> layers;
    uint64_t promote_tick   = 0;
    int      max_promote    = 48;               // experts promoted per token boundary (bounds PCIe use)
    std::vector<float> score;                   // recent-use score per (weight, expert): decayed use count, drives admission
    float    score_decay    = 0.97f;
    FILE *   trace          = nullptr;          // SVRAM_TRACE=<file>: one line per (token, layer): "<layer> <distinct expert ids>"
    bool     direct_io      = false;
    int      io_threads     = 8;
    ggml_backend_sched_expert_scheduler scheduler = GGML_SCHED_EXPERT_SCHEDULER_OFF; // ASS: classic/direct-io tier only, see SVRAM_SCHEDULER
    size_t   staging_bytes  = 128u << 20;
    bool     io_pipeline    = false;            // SVRAM_IO_PIPELINE=1: issue each missed expert's H2D copy as soon as its read lands
    size_t   io_chunk_bytes = 0;                // SVRAM_IO_CHUNK_KIB: split each expert read into chunks of this size (0 = one read per expert)

    // prefill read-ahead (SVRAM_PREFILL_READAHEAD_MIB > 0, direct I/O only). Prompt batches stream every layer's experts
    // from the SSD, and each stream used to start only after the GPU had produced that layer's router ids, so the SSD
    // idled while the GPU computed and the GPU idled while the SSD read. A background thread now reads the expert
    // weights the next prompt-batch splits will stream into a small ring of pinned buffers while the GPU computes. The
    // order of the weights is learned from the previous prompt batch (it repeats every ubatch). Weights are immutable,
    // so a buffer filled early holds exactly the bytes a direct read would return: the output does not change.
    struct ggml_ra_buf {
        const struct ggml_tensor * weight = nullptr;    // host weight held by this buffer (nullptr: never used)
        int       state       = 0;                      // 0 free, 1 queued or reading, 2 ready, 3 failed or cancelled
        uint8_t * base        = nullptr;                // 4 KiB aligned
        size_t    cap         = 0;
        size_t    head        = 0;                      // byte 0 of the weight is at base + head
        int       fd          = -1;
        uint64_t  src_offset  = 0;
        size_t    nbytes      = 0;
        size_t    expert_size = 0;
        std::vector<std::pair<size_t, size_t>> ranges;  // [begin, end) byte ranges of the weight to read
        std::vector<uint8_t> filled;                    // per expert: covered by `ranges`
        ggml_backend_buffer_t buf  = nullptr;
        void *    heap        = nullptr;
        ggml_backend_event_t  ev   = nullptr;           // recorded after the last H2D copy out of this buffer
        bool      ev_pending  = false;
        bool      needs_sync  = false;                  // copied out of without an event: synchronize before refilling
        uint64_t  last_used   = 0;
    };
    size_t   ra_budget      = 0;                        // SVRAM_PREFILL_READAHEAD_MIB
    int64_t  ra_min_tokens  = 128;                      // SVRAM_PREFILL_READAHEAD_MIN_TOKENS: smaller batches use few experts
    bool     ra_init_done   = false;
    std::vector<ggml_ra_buf> ra_bufs;
    std::thread              ra_thread;
    std::mutex               ra_mtx;
    std::condition_variable  ra_cv;
    std::deque<int>          ra_todo;
    bool                     ra_stop = false;
    std::atomic<bool>        ra_cancel{false};
    std::unordered_map<const struct ggml_tensor *, const struct ggml_tensor *> ra_next; // learned stream order
    const struct ggml_tensor * ra_last = nullptr;
    uint64_t ra_clock = 0;
    bool     staging_busy   = false;            // async copies from the staging buffer may still be in flight
    uint8_t * staging       = nullptr;          // 4 KiB aligned view into staging_buf (or into staging_heap)
    ggml_backend_buffer_t staging_buf = nullptr;
    void *   staging_heap   = nullptr;
    std::unordered_map<std::string, int> fds;   // path -> O_DIRECT fd
#if defined(__linux__)
    ggml_expert_io_pool * pool = nullptr;
    ggml_expert_io_pool * ra_pool = nullptr;    // read-ahead thread's own readers (pool::run is not reentrant)
#endif

    // ASS: confidence-gated speculative prefetch (classic/direct-io tier). The background
    // spec_worker thread only ever reads bytes into a job's own staging buffer via pread() --
    // it never touches cache bookkeeping (slot_of_expert/expert_of_slot/last_use/etc.), which
    // stays single-threaded on the main compute thread inside
    // ggml_backend_sched_expert_cache_spec_commit(), exactly like the zero-copy tier's
    // promote() two-phase "commit previous, then issue new" pattern -- this avoids any data
    // race on the arrays plan() also reads/writes, at the cost of a possibly-wasted read if a
    // real miss claims the same slot/expert before the speculative copy commits (tracked in
    // spec_wasted, not a correctness bug).
    struct ggml_spec_job {
        ggml_backend_sched_expert_tensor * et = nullptr;
        int64_t   expert = -1;
        int       victim = -1;
        int64_t   evicted_expert = -1;  // the slot's occupant at submit time (-1 = was empty); re-verified unchanged at commit
        uint64_t  evicted_last_use = 0; // et.last_use[victim] at submit time; if it advanced by commit time, the occupant was
                                         // genuinely touched again in between (a real hit) even though it's still the same
                                         // expert -- must not evict something just legitimately used
        uint8_t * staging = nullptr;   // owned by the job; malloc'd O_DIRECT-aligned buffer of staging_len bytes
        uint64_t  offset_aligned = 0;  // 4 KiB aligned file offset the read starts at
        size_t    staging_len = 0;     // 4 KiB aligned read length (>= head + et->expert_size)
        size_t    head = 0;            // byte offset within `staging` where the expert's actual data starts
        size_t    need = 0;            // head + et->expert_size -- bytes that must be present (read_full's short-read check)
        bool      ok = false;          // read succeeded
    };
    svram::SpeculativeGate * spec_gate = nullptr;
    std::thread              spec_worker;
    std::mutex                spec_mtx;
    std::condition_variable   spec_cv;
    std::vector<ggml_spec_job *> spec_queue;  // jobs waiting for the worker (protected by spec_mtx)
    std::vector<ggml_spec_job *> spec_done;   // jobs completed, awaiting main-thread commit (protected by spec_mtx)
    bool     spec_stop = false;
    double   spec_drive_bytes_per_sec = 2.4e9; // SVRAM_SPEC_DRIVE_GBPS overrides; used only for the gate's t_read budget math

    ~ggml_backend_sched_expert_cache() {
        if (ra_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(ra_mtx);
                ra_stop = true;
            }
            ra_cancel = true;
            ra_cv.notify_all();
            ra_thread.join();
        }
#if defined(__linux__)
        delete ra_pool;
#endif
        for (ggml_ra_buf & b : ra_bufs) {
            if (b.ev) {
                ggml_backend_event_free(b.ev);
            }
            if (b.buf) {
                ggml_backend_buffer_free(b.buf);
            }
            free(b.heap);
        }
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(wmtx);
                wstop = true;
            }
            wcv.notify_all();
            worker.join();
        }
        if (spec_worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(spec_mtx);
                spec_stop = true;
            }
            spec_cv.notify_all();
            spec_worker.join();
        }
        for (ggml_spec_job * job : spec_queue) {
            free(job->staging);
            delete job;
        }
        for (ggml_spec_job * job : spec_done) {
            free(job->staging);
            delete job;
        }
        delete spec_gate;
        if (copy_backend) {
            ggml_backend_free(copy_backend);
        }
        if (ctl_buffer) {
            ggml_backend_buffer_free(ctl_buffer);
        }
        if (ctl_ctx) {
            ggml_free(ctl_ctx);
        }
        if (trace) {
            fclose(trace);
        }
#if defined(__linux__)
        delete pool;
        for (auto & it : fds) {
            if (it.second >= 0) {
                close(it.second);
            }
        }
#endif
        if (staging_buf) {
            ggml_backend_buffer_free(staging_buf);
        }
        free(staging_heap);
    }

    // scratch
    std::vector<int32_t> ids_host;
    std::vector<int32_t> remap_host;
    std::vector<uint8_t> used;
};

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids; // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;      // [hash_set.size][n_backends][n_copies]

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    struct ggml_backend_sched_expert_cache * expert_cache; // NULL when disabled

    int debug;

    // used for debugging graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int debug_realloc;
    int debug_graph_size;
    int debug_prev_graph_size;
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

//
// expert cache helpers
//

// returns the host expert weight of `node` if the expert cache should handle it, NULL otherwise
static struct ggml_tensor * ggml_backend_sched_expert_cache_weight(ggml_backend_sched_t sched, const struct ggml_tensor * node) {
    if (sched->expert_cache == NULL || node->op != GGML_OP_MUL_MAT_ID) {
        return NULL;
    }
    struct ggml_tensor * w = node->src[0];
    if (w == NULL || w->view_src != NULL || w->buffer == NULL) {
        return NULL;
    }
    if (ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !ggml_backend_buffer_is_host(w->buffer)) {
        return NULL;
    }
    if (w->ne[2] <= 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) {
        return NULL;
    }
    // prompt processing: a big batch touches most experts of every layer, so a small slot cache cannot serve it
    const int64_t max_batch = sched->expert_cache->zero_copy ? 1 : GGML_SCHED_EXPERT_CACHE_MAX_BATCH;
    if (node->src[2] != NULL && node->src[2]->ne[1] > max_batch) {
        return NULL;
    }
    return w;
}

// device backend that will execute cached MUL_MAT_ID nodes: highest priority non-CPU backend that supports the op
static int ggml_backend_sched_expert_cache_backend(ggml_backend_sched_t sched, const struct ggml_tensor * node) {
    for (int b = 0; b < sched->n_backends - 1; b++) {
        if (ggml_backend_supports_op(sched->backends[b], node)) {
            return b;
        }
    }
    return -1;
}

static void ggml_backend_sched_expert_cache_free_buffers(struct ggml_backend_sched_expert_cache * cache) {
    for (auto & it : cache->tensors) {
        ggml_backend_buffer_free(it.second.buffer);
        it.second.buffer = nullptr;
    }
    if (cache->ctl_buffer) {
        ggml_backend_buffer_free(cache->ctl_buffer);
        cache->ctl_buffer = nullptr;
    }
    if (cache->ctl_ctx) {
        ggml_free(cache->ctl_ctx);
        cache->ctl_ctx = nullptr;
    }
    cache->ctl_ptr_view = cache->ctl_cnt_view = nullptr;
    cache->xfer_src = cache->xfer_dst = nullptr;
    for (auto & it : cache->tensors) {
        it.second.slots_persist = nullptr;
    }
    cache->layers.clear();
    cache->pending.clear();
}

// direct I/O: open an O_DIRECT fd for every cached weight that has a registered file source
static void ggml_backend_sched_expert_cache_resolve_sources(struct ggml_backend_sched_expert_cache * cache) {
#if defined(__linux__)
    if (!cache->direct_io) {
        return;
    }
    for (auto & it : cache->tensors) {
        ggml_backend_sched_expert_tensor & et = it.second;
        if (et.src_fd >= 0) {
            continue;
        }
        ggml_expert_source src;
        {
            std::lock_guard<std::mutex> lock(g_expert_sources_mutex);
            auto s = g_expert_sources.find(et.weight);
            if (s == g_expert_sources.end()) {
                GGML_LOG_WARN("%s: expert cache: no file source registered for %s, reading it through the mmap\n", __func__, et.weight->name);
                continue;
            }
            src = s->second;
        }
        auto f = cache->fds.find(src.path);
        if (f == cache->fds.end()) {
            const int fd = open(src.path.c_str(), O_RDONLY | O_DIRECT);
            if (fd < 0) {
                GGML_LOG_WARN("%s: expert cache: cannot open %s with O_DIRECT, using the mmap\n", __func__, src.path.c_str());
            }
            f = cache->fds.emplace(src.path, fd).first;
        }
        if (f->second >= 0) {
            et.src_fd     = f->second;
            et.src_offset = src.offset;
        }
    }
#else
    GGML_UNUSED(cache);
#endif
}

// graph-independent descriptors of the slot buffers (promotion, warm start and device-to-device prompt copies), both modes
static void ggml_backend_sched_expert_cache_desc_init(ggml_backend_sched_t sched) {
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    if (cache->tensors.empty()) {
        return;
    }
    if (cache->ctl_ctx != nullptr) {
        ggml_free(cache->ctl_ctx);
    }
    struct ggml_init_params ip = { ggml_tensor_overhead() * (8 + cache->tensors.size()), NULL, true };
    cache->ctl_ctx = ggml_init(ip);
    cache->xfer_src = ggml_new_tensor_1d(cache->ctl_ctx, GGML_TYPE_I8, 1);
    cache->xfer_dst = ggml_new_tensor_1d(cache->ctl_ctx, GGML_TYPE_I8, 1);
    for (auto & it : cache->tensors) {
        ggml_backend_sched_expert_tensor & et = it.second;
        et.slots_persist = ggml_new_tensor_3d(cache->ctl_ctx, et.weight->type, et.weight->ne[0], et.weight->ne[1], et.n_slots);
        if (ggml_backend_tensor_alloc(et.buffer, et.slots_persist, ggml_backend_buffer_get_base(et.buffer)) != GGML_STATUS_SUCCESS) {
            GGML_ABORT("%s: failed to bind the slot descriptor for %s\n", __func__, et.weight->name);
        }
        // et.layer/et.kind were previously populated only by the zero-copy-only ctl_init() below;
        // ASS (classic/direct-io tier) needs them too, so parse here where both modes run.
        et.layer = -1;
        sscanf(et.weight->name, "blk.%d.", &et.layer);
        et.kind = strstr(et.weight->name, "gate_exps") ? 0 : strstr(et.weight->name, "up_exps") ? 1 : strstr(et.weight->name, "down_exps") ? 2 : -1;
        et.spec_score.assign((size_t) et.n_expert, 0.0f);
    }
}

// zero-copy tier: allocate the control block and point every expert at its pinned host copy
static void ggml_backend_sched_expert_cache_ctl_init(ggml_backend_sched_t sched) {
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    if (!cache->zero_copy || cache->tensors.empty()) {
        return;
    }
    int64_t stride = 0;
    int backend_id = -1;
    for (auto & it : cache->tensors) {
        stride = std::max(stride, it.second.n_expert);
        if (backend_id < 0) {
            backend_id = it.second.backend_id;
        }
    }
    const size_t n_t = cache->tensors.size();
    const size_t ptr_bytes = n_t * (size_t) stride * sizeof(int64_t);
    const size_t cnt_bytes = n_t * (size_t) stride * sizeof(uint32_t);
    cache->ctl_buffer = ggml_backend_buft_alloc_buffer(sched->bufts[backend_id], ptr_bytes + cnt_bytes + 256);
    if (cache->ctl_buffer == NULL) {
        GGML_ABORT("%s: failed to allocate the expert control block\n", __func__);
    }
    ggml_backend_buffer_set_usage(cache->ctl_buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    ggml_backend_buffer_clear(cache->ctl_buffer, 0);
    char * base = (char *) ggml_backend_buffer_get_base(cache->ctl_buffer);
    cache->ctl_ptr_view = ggml_new_tensor_1d(cache->ctl_ctx, GGML_TYPE_I8, (int64_t) ptr_bytes);
    cache->ctl_cnt_view = ggml_new_tensor_1d(cache->ctl_ctx, GGML_TYPE_I8, (int64_t) cnt_bytes);
    if (ggml_backend_tensor_alloc(cache->ctl_buffer, cache->ctl_ptr_view, base) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(cache->ctl_buffer, cache->ctl_cnt_view, base + ptr_bytes) != GGML_STATUS_SUCCESS) {
        GGML_ABORT("%s: failed to bind the expert control block\n", __func__);
    }
    cache->shadow.assign(n_t * (size_t) stride, 0);
    cache->counts.assign(n_t * (size_t) stride, 0);
    cache->prev_counts.assign(n_t * (size_t) stride, 0);
    cache->score.assign(n_t * (size_t) stride, 0.0f);
    cache->layers.clear();
    int idx = 0;
    for (auto & it : cache->tensors) {
        ggml_backend_sched_expert_tensor & et = it.second;
        et.ctl_index = idx++;
        et.layer = -1;
        sscanf(et.weight->name, "blk.%d.", &et.layer);
        et.kind = strstr(et.weight->name, "gate_exps") ? 0 : strstr(et.weight->name, "up_exps") ? 1 : strstr(et.weight->name, "down_exps") ? 2 : -1;
        for (int64_t e = 0; e < et.n_expert; e++) {
            cache->shadow[(size_t) et.ctl_index * (size_t) stride + (size_t) e] = (int64_t) (uintptr_t) ((const uint8_t *) et.weight->data + (size_t) e * et.expert_size);
        }
        if (et.layer >= 0 && et.kind >= 0) {
            auto & L = cache->layers[et.layer];
            L[et.kind] = &et;
        }
    }
    ggml_backend_tensor_set(cache->ctl_ptr_view, cache->shadow.data(), 0, ptr_bytes);
    cache->ctl_stride = stride;
    cache->ctl_ptr_bytes = ptr_bytes;
    cache->promote_tick = 0;
    cache->prof = getenv("SVRAM_PROMOTE_PROFILE") != nullptr;
    cache->check = getenv("SVRAM_PROMOTE_CHECK") != nullptr;
    cache->debug_sync = getenv("SVRAM_PROMOTE_SYNC") != nullptr;
}

static void ggml_backend_sched_expert_cache_wait_idle(struct ggml_backend_sched_expert_cache * cache);
static double ggml_backend_sched_expert_cache_warm_classic(ggml_backend_sched_t sched, const char * path);

// zero-copy tier warm start: fill the VRAM slots from a usage profile ("<layer> <expert> <weight>" per line) so the first
// tokens already hit. Returns the time in ms, or -1 on failure.
double ggml_backend_sched_expert_cache_warm(ggml_backend_sched_t sched, const char * path) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    if (cache != nullptr && !cache->zero_copy) {
        return ggml_backend_sched_expert_cache_warm_classic(sched, path);
    }
    if (cache == nullptr || !cache->zero_copy || cache->ctl_buffer == nullptr || cache->layers.empty()) {
        return -1.0;
    }
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        GGML_LOG_WARN("%s: expert cache: cannot open warm profile %s\n", __func__, path);
        return -1.0;
    }
    const int64_t t0 = ggml_time_us();
    const size_t n = (size_t) cache->ctl_stride;
    std::map<int, std::vector<float>> prof; // layer -> weight per expert
    int layer, expert; float w;
    while (fscanf(f, "%d %d %f", &layer, &expert, &w) == 3) {
        auto & v = prof[layer];
        if (v.empty()) {
            v.assign(n, 0.0f);
        }
        if (expert >= 0 && (size_t) expert < n) {
            v[expert] = w;
        }
    }
    fclose(f);
    ggml_backend_sched_expert_tensor * any = cache->layers.begin()->second[2] ? cache->layers.begin()->second[2] : cache->layers.begin()->second[1];
    if (cache->copy_backend == nullptr) {
        ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[any ? any->backend_id : 0]);
        cache->copy_backend = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
        if (cache->copy_backend == nullptr) {
            return -1.0;
        }
    }
    // start from a clean state: finish copies that are still in flight, forget pending promotions, point every expert at its host copy
    ggml_backend_sched_expert_cache_wait_idle(cache);
    ggml_backend_synchronize(cache->copy_backend);
    cache->pending.clear();
    for (auto & kv : cache->layers) {
        for (int k = 0; k < 3; k++) {
            ggml_backend_sched_expert_tensor * et = kv.second[k];
            if (et == nullptr) {
                continue;
            }
            for (int64_t e = 0; e < et->n_expert; e++) {
                cache->shadow[(size_t) et->ctl_index * n + (size_t) e] = (int64_t) (uintptr_t) ((const uint8_t *) et->weight->data + (size_t) e * et->expert_size);
            }
            et->slot_of_expert.assign(et->n_expert, -1);
            et->expert_of_slot.assign(et->n_slots, -1);
            et->last_use.assign(et->n_slots, 0);
            et->use_count.assign(et->n_slots, 0);
        }
    }
    int64_t n_loaded = 0;
    for (auto & kv : cache->layers) {
        auto & L = kv.second;
        ggml_backend_sched_expert_tensor * m = L[2] ? L[2] : (L[1] ? L[1] : L[0]);
        auto pv = prof.find(kv.first);
        if (m == nullptr || pv == prof.end()) {
            continue;
        }
        std::vector<int> order(m->n_expert);
        for (int e = 0; e < (int) m->n_expert; e++) {
            order[e] = e;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return pv->second[a] > pv->second[b]; });
        const size_t mbase = (size_t) m->ctl_index * n;
        for (int64_t e = 0; e < m->n_expert; e++) {
            cache->score[mbase + e] = pv->second[e] / std::max(1e-6f, 1.0f - cache->score_decay); // steady-state decayed count
        }
        for (int i = 0; i < m->n_slots && i < (int) order.size(); i++) {
            const int e = order[i];
            if (pv->second[e] <= 0.0f) {
                break;
            }
            for (int k = 0; k < 3; k++) {
                ggml_backend_sched_expert_tensor * et = L[k];
                if (et == nullptr) {
                    continue;
                }
                ggml_backend_tensor_set_async(cache->copy_backend, et->slots_persist,
                    (const uint8_t *) et->weight->data + (size_t) e * et->expert_size, (size_t) i * et->expert_size, et->expert_size);
                cache->shadow[(size_t) et->ctl_index * n + e] =
                    (int64_t) (uintptr_t) ((char *) ggml_backend_buffer_get_base(et->buffer) + (size_t) i * et->expert_size);
            }
            m->slot_of_expert[e] = i;
            m->expert_of_slot[i] = e;
            m->last_use[i] = 0;
            m->use_count[i] = 1;
            n_loaded++;
        }
    }
    ggml_backend_synchronize(cache->copy_backend);
    ggml_backend_tensor_set(cache->ctl_ptr_view, cache->shadow.data(), 0, cache->ctl_ptr_bytes);
    const double ms = (ggml_time_us() - t0) / 1000.0;
    GGML_LOG_INFO("%s: expert cache warm start: %lld experts (x3 weights) from %s in %.0f ms\n", __func__, (long long) n_loaded, path, ms);
    return ms;
}

// cache-aware routing: bias[layer * n_expert + e] = beta for every expert that is resident in the VRAM slots (zero-copy tier)
void ggml_backend_sched_expert_cache_fill_bias(ggml_backend_sched_t sched, float beta, float * out, int n_layer, int n_expert) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    if (cache == nullptr) {
        return;
    }
    if (!cache->zero_copy) {
        // classic slot cache (misses are read from RAM or the SSD): the down-projection weight of each layer carries the residency
        for (auto & it : cache->tensors) {
            const ggml_backend_sched_expert_tensor & et = it.second;
            int layer = -1;
            sscanf(et.weight->name, "blk.%d.", &layer);
            if (layer < 0 || layer >= n_layer || strstr(et.weight->name, "down_exps") == nullptr) {
                continue;
            }
            for (int e = 0; e < n_expert && e < (int) et.slot_of_expert.size(); e++) {
                if (et.slot_of_expert[e] >= 0) {
                    out[(size_t) layer * n_expert + e] = beta;
                }
            }
        }
        return;
    }
    for (auto & kv : cache->layers) {
        if (kv.first < 0 || kv.first >= n_layer) {
            continue;
        }
        auto & L = kv.second;
        ggml_backend_sched_expert_tensor * m = L[2] ? L[2] : (L[1] ? L[1] : L[0]);
        if (m == nullptr) {
            continue;
        }
        for (int e = 0; e < n_expert && e < (int) m->slot_of_expert.size(); e++) {
            if (m->slot_of_expert[e] >= 0) {
                out[(size_t) kv.first * n_expert + e] = beta;
            }
        }
    }
}

// (re)allocate the slot buffers for all registered tensors; called at the start of split_graph when the set of
// cached tensors or the ids capacity changed
static void ggml_backend_sched_expert_cache_layout(ggml_backend_sched_t sched) {
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    if (!cache->layout_dirty) {
        return;
    }
    cache->layout_dirty = false;
    ggml_backend_sched_expert_cache_resolve_sources(cache);

    // all backends must be idle: the previous graph may still be reading the old slot buffers
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    ggml_backend_sched_expert_cache_free_buffers(cache);

    size_t sum_expert_size = 0;
    for (const auto & it : cache->tensors) {
        sum_expert_size += it.second.expert_size;
    }
    if (sum_expert_size == 0) {
        return;
    }

    const int n_slots_min = cache->params.n_slots_min > 0 ? cache->params.n_slots_min : 8;
    const int64_t n_slots_budget = std::max<int64_t>(n_slots_min, (int64_t) (cache->params.capacity_bytes / sum_expert_size));

    cache->stats.n_tensors        = 0;
    cache->stats.n_slots_total    = 0;
    cache->stats.slot_bytes_total = 0;

    for (auto & it : cache->tensors) {
        ggml_backend_sched_expert_tensor & et = it.second;
        et.n_slots = (int) std::min<int64_t>(n_slots_budget, et.n_expert);
        et.slots_nbytes = (size_t) et.n_slots * et.expert_size;
        // extra room: MMQ reads past the last expert and some backends report alloc_size > nbytes
        et.ids_offset = et.slots_nbytes + std::max<size_t>(GGML_SCHED_EXPERT_CACHE_PAD, 1 << 20);
        et.ids_nbytes = std::max(et.ids_nbytes, (size_t) 256);
        const size_t total = et.ids_offset + et.ids_nbytes + GGML_SCHED_EXPERT_CACHE_PAD;

        et.buffer = ggml_backend_buft_alloc_buffer(sched->bufts[et.backend_id], total);
        if (et.buffer == NULL) {
            GGML_ABORT("%s: failed to allocate %zu bytes of expert cache slots for %s on %s\n", __func__, total, et.weight->name,
                ggml_backend_buft_name(sched->bufts[et.backend_id]));
        }
        ggml_backend_buffer_set_usage(et.buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        ggml_backend_buffer_clear(et.buffer, 0); // padding must never contain NaN patterns

        et.slot_of_expert.assign(et.n_expert, -1);
        et.expert_of_slot.assign(et.n_slots, -1);
        et.last_use.assign(et.n_slots, 0);
        et.use_count.assign(et.n_slots, 0);
        et.tick = 0;

        cache->stats.n_tensors++;
        cache->stats.n_slots_total    += et.n_slots;
        cache->stats.slot_bytes_total += total;
    }

    ggml_backend_sched_expert_cache_desc_init(sched);
    ggml_backend_sched_expert_cache_ctl_init(sched);

    GGML_LOG_INFO("%s: expert cache: %zu tensors, %d slots/tensor (budget %zu MiB, %.2f MiB per expert), %.2f MiB on device\n", __func__,
        cache->tensors.size(), (int) std::min<int64_t>(n_slots_budget, INT32_MAX), cache->params.capacity_bytes / 1024 / 1024,
        sum_expert_size / (double) cache->tensors.size() / 1024.0 / 1024.0, cache->stats.slot_bytes_total / 1024.0 / 1024.0);
}

// pass 0 of split_graph: discover host expert weights consumed by MUL_MAT_ID and make sure slot buffers exist
static void ggml_backend_sched_expert_cache_prepare(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    for (auto & it : cache->tensors) {
        it.second.slots_view = nullptr;
        it.second.ids_remap  = nullptr;
        it.second.ids_orig   = nullptr;
        it.second.ptr_table  = nullptr;
        it.second.cnt_table  = nullptr;
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * w = ggml_backend_sched_expert_cache_weight(sched, node);
        if (w == NULL) {
            continue;
        }
        const int backend_id = ggml_backend_sched_expert_cache_backend(sched, node);
        if (backend_id < 0) {
            continue; // no device backend supports this op, the CPU path will be used
        }
        size_t ids_nbytes = ggml_nbytes(node->src[2]);
        if (cache->zero_copy) {
            ids_nbytes = std::max(ids_nbytes, (size_t) w->ne[2] * sizeof(int64_t)); // the pointer table lives where the ids remap would
        }
        auto it = cache->tensors.find(w);
        if (it == cache->tensors.end()) {
            ggml_backend_sched_expert_tensor et;
            et.weight      = w;
            et.backend_id  = backend_id;
            et.n_expert    = w->ne[2];
            et.expert_size = w->nb[2];
            et.ids_nbytes  = ids_nbytes;
            cache->tensors.emplace(w, std::move(et));
            cache->layout_dirty = true;
        } else if (it->second.ids_nbytes < ids_nbytes) {
            it->second.ids_nbytes = ids_nbytes;
            cache->layout_dirty = true;
        }
    }
    ggml_backend_sched_expert_cache_layout(sched);
}

// pass 5 of split_graph: create the per-graph slot view and ids remap tensors for a cached node
static struct ggml_tensor * ggml_backend_sched_expert_cache_slots_view(ggml_backend_sched_t sched, ggml_backend_sched_expert_tensor & et) {
    if (et.slots_view == nullptr) {
        struct ggml_tensor * w = et.weight;
        struct ggml_tensor * t = ggml_new_tensor_3d(sched->ctx, w->type, w->ne[0], w->ne[1], et.n_slots);
        ggml_format_name(t, "%s#xcache", w->name);
        if (ggml_backend_tensor_alloc(et.buffer, t, ggml_backend_buffer_get_base(et.buffer)) != GGML_STATUS_SUCCESS) {
            GGML_ABORT("%s: failed to bind expert cache slots for %s\n", __func__, w->name);
        }
        et.slots_view = t;
    }
    return et.slots_view;
}

static void ggml_backend_sched_expert_cache_bind_ids(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_sched_expert_tensor & et, struct ggml_tensor * ids) {
    if (sched->expert_cache->zero_copy) {
        // the ids stay as the router produced them; the kernel picks each expert's weights through the pointer table
        struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
        GGML_ASSERT(et.ptr_table == nullptr && "expert cache: weight used by multiple MUL_MAT_ID nodes");
        GGML_ASSERT(et.ctl_index >= 0 && cache->ctl_buffer != nullptr);
        char * base = (char *) ggml_backend_buffer_get_base(cache->ctl_buffer);
        struct ggml_tensor * table = ggml_new_tensor_1d(sched->ctx, GGML_TYPE_I64, et.n_expert);
        struct ggml_tensor * cnt   = ggml_new_tensor_1d(sched->ctx, GGML_TYPE_I32, et.n_expert);
        ggml_format_name(table, "%s#xptrs", et.weight->name);
        ggml_format_name(cnt,   "%s#xcnt",  et.weight->name);
        if (ggml_backend_tensor_alloc(cache->ctl_buffer, table, base + (size_t) et.ctl_index * (size_t) cache->ctl_stride * sizeof(int64_t)) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(cache->ctl_buffer, cnt, base + cache->ctl_ptr_bytes + (size_t) et.ctl_index * (size_t) cache->ctl_stride * sizeof(uint32_t)) != GGML_STATUS_SUCCESS) {
            GGML_ABORT("%s: failed to bind the expert pointer table for %s\n", __func__, et.weight->name);
        }
        et.ptr_table = table;
        et.cnt_table = cnt;
        et.ids_orig = ids;
        node->src[3] = et.ptr_table;
        node->src[4] = et.cnt_table;
        return;
    }
    if (et.ids_remap != nullptr) {
        // a weight is expected to be consumed by exactly one MUL_MAT_ID per graph
        GGML_ASSERT(et.ids_orig == ids && "expert cache: weight used by multiple MUL_MAT_ID nodes with different ids");
        node->src[2] = et.ids_remap;
        return;
    }
    GGML_ASSERT(ggml_nbytes(ids) <= et.ids_nbytes);
    struct ggml_tensor * remap = ggml_dup_tensor_layout(sched->ctx, ids);
    ggml_format_name(remap, "%s#xids", et.weight->name);
    if (ggml_backend_tensor_alloc(et.buffer, remap, (char *) ggml_backend_buffer_get_base(et.buffer) + et.ids_offset) != GGML_STATUS_SUCCESS) {
        GGML_ABORT("%s: failed to bind expert cache ids for %s\n", __func__, et.weight->name);
    }
    et.ids_remap = remap;
    et.ids_orig  = ids;
    node->src[2] = remap;
}

// direct I/O: allocate the pinned staging buffer and the read thread pool on first use
static bool ggml_backend_sched_expert_cache_init_staging(
        struct ggml_backend_sched_expert_cache * cache, ggml_backend_t split_backend, size_t min_bytes) {
#if defined(__linux__)
    const size_t align = 4096;
    if (cache->staging == nullptr) {
        const size_t bytes = std::max(cache->staging_bytes, min_bytes);
        uint8_t * raw = nullptr;
        ggml_backend_dev_t dev = ggml_backend_get_device(split_backend);
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (buft != nullptr) {
            cache->staging_buf = ggml_backend_buft_alloc_buffer(buft, bytes + align);
            if (cache->staging_buf != nullptr) {
                raw = (uint8_t *) ggml_backend_buffer_get_base(cache->staging_buf);
            }
        }
        if (raw == nullptr) {
            GGML_LOG_WARN("%s: expert cache: no pinned host buffer available, staging in pageable memory\n", __func__);
            if (posix_memalign(&cache->staging_heap, align, bytes + align) != 0) {
                return false;
            }
            raw = (uint8_t *) cache->staging_heap;
        }
        cache->staging       = (uint8_t *) (((uintptr_t) raw + align - 1) & ~(uintptr_t) (align - 1));
        cache->staging_bytes = bytes;
        GGML_LOG_INFO("%s: expert cache: direct I/O, %d threads, %zu MiB %s staging\n", __func__,
            cache->io_threads, bytes / 1024 / 1024, cache->staging_buf ? "pinned" : "pageable");
    }
    if (cache->pool == nullptr) {
        cache->pool = new ggml_expert_io_pool(cache->io_threads);
    }
    return true;
#else
    GGML_UNUSED(cache); GGML_UNUSED(split_backend); GGML_UNUSED(min_bytes);
    return false;
#endif
}

// direct I/O: file source of a host weight, if one was registered by the model loader
static bool ggml_backend_sched_expert_cache_source(struct ggml_backend_sched_expert_cache * cache, const struct ggml_tensor * t, int * fd, uint64_t * offset) {
#if defined(__linux__)
    if (cache == nullptr || !cache->direct_io) {
        return false;
    }
    ggml_expert_source src;
    {
        std::lock_guard<std::mutex> lock(g_expert_sources_mutex);
        auto it = g_expert_sources.find(t);
        if (it == g_expert_sources.end()) {
            return false;
        }
        src = it->second;
    }
    auto f = cache->fds.find(src.path);
    if (f == cache->fds.end()) {
        f = cache->fds.emplace(src.path, open(src.path.c_str(), O_RDONLY | O_DIRECT)).first;
    }
    if (f->second < 0) {
        return false;
    }
    *fd = f->second;
    *offset = src.offset;
    return true;
#else
    GGML_UNUSED(cache); GGML_UNUSED(t); GGML_UNUSED(fd); GGML_UNUSED(offset);
    return false;
#endif
}

// residency map used by prompt-batch copies: the weight whose slot_of_expert says which experts of `input` are in VRAM
// and are therefore copied device to device instead of being read (see copy_resident). nullptr: nothing is reused.
static ggml_backend_sched_expert_tensor * ggml_backend_sched_expert_cache_resident_map(
        struct ggml_backend_sched_expert_cache * cache, const struct ggml_tensor * input, size_t expert_size) {
    if (cache == nullptr || cache->xfer_src == nullptr) {
        return nullptr;
    }
    auto it = cache->tensors.find(const_cast<struct ggml_tensor *>(input));
    if (it == cache->tensors.end() || it->second.buffer == nullptr || it->second.slots_persist == nullptr || it->second.expert_size != expert_size) {
        return nullptr;
    }
    ggml_backend_sched_expert_tensor & et = it->second;
    ggml_backend_sched_expert_tensor * m = &et; // classic cache: every weight tracks its own slots
    if (cache->zero_copy) {
        if (cache->ctl_buffer == nullptr || et.layer < 0) {
            return nullptr;
        }
        auto & L = cache->layers[et.layer];
        m = L[2] ? L[2] : (L[1] ? L[1] : L[0]); // zero-copy tier: the down weight of the layer carries the residency
    }
    if (m == nullptr || m->slot_of_expert.empty()) {
        return nullptr;
    }
    return m;
}

#if defined(__linux__)
// read-ahead thread: fills queued buffers. Only touches a buffer while its state is 1 (the main thread does not).
static void ggml_backend_sched_expert_cache_ra_loop(struct ggml_backend_sched_expert_cache * cache) {
    const size_t align    = 4096;
    const size_t job_size = 4u << 20;
    for (;;) {
        int bi;
        {
            std::unique_lock<std::mutex> lock(cache->ra_mtx);
            cache->ra_cv.wait(lock, [cache] { return cache->ra_stop || !cache->ra_todo.empty(); });
            if (cache->ra_stop) {
                return;
            }
            bi = cache->ra_todo.front();
            cache->ra_todo.pop_front();
        }
        ggml_backend_sched_expert_cache::ggml_ra_buf & b = cache->ra_bufs[bi];
        if (b.ev_pending) { // H2D copies out of this buffer from its previous use must be finished before refilling it
            ggml_backend_event_synchronize(b.ev);
            b.ev_pending = false;
        }
        const uint64_t a0 = b.src_offset & ~(uint64_t) (align - 1);
        std::vector<ggml_expert_io_job> jobs;
        uint64_t bytes = 0;
        for (const auto & r : b.ranges) {
            const uint64_t off = b.src_offset + r.first;
            const uint64_t a   = off & ~(uint64_t) (align - 1);
            const uint64_t end = (b.src_offset + r.second + align - 1) & ~(uint64_t) (align - 1);
            const uint64_t need_end = b.src_offset + r.second;
            for (uint64_t p = a; p < end; p += job_size) {
                const size_t len  = (size_t) std::min<uint64_t>(job_size, end - p);
                const size_t need = need_end > p ? (size_t) std::min<uint64_t>(len, need_end - p) : 0;
                jobs.push_back({ b.fd, b.base + (size_t) (p - a0), p, len, need });
            }
        }
        bool ok = true;
        const size_t group = 2 * (size_t) cache->io_threads; // check for cancellation between groups of reads
        for (size_t j0 = 0; ok && j0 < jobs.size(); j0 += group) {
            if (cache->ra_cancel) {
                ok = false;
                break;
            }
            std::vector<ggml_expert_io_job> g(jobs.begin() + (std::ptrdiff_t) j0,
                jobs.begin() + (std::ptrdiff_t) std::min(jobs.size(), j0 + group));
            for (const auto & j : g) {
                bytes += j.len;
            }
            ok = cache->ra_pool->run(std::move(g));
        }
        {
            std::lock_guard<std::mutex> lock(cache->ra_mtx);
            b.state = ok ? 2 : 3;
            cache->stats.ra_bytes_read += bytes;
        }
        cache->ra_cv.notify_all();
    }
}
#endif

// read-ahead: allocate the buffer ring and start the thread (once). Returns false when read-ahead is off or impossible.
static bool ggml_backend_sched_expert_cache_ra_ensure(struct ggml_backend_sched_expert_cache * cache, ggml_backend_t split_backend,
        const struct ggml_tensor * weight) {
#if defined(__linux__)
    if (cache->ra_init_done) {
        return !cache->ra_bufs.empty();
    }
    cache->ra_init_done = true;
    const size_t align = 4096;
    // one buffer holds the largest expert weight (+ alignment head and tail)
    auto cap_of = [&](const struct ggml_tensor * t) { return ((ggml_nbytes(t) + 2 * align - 1) & ~(align - 1)) + align; };
    size_t cap = cap_of(weight);
    for (auto & it : cache->tensors) {
        cap = std::max(cap, cap_of(it.second.weight));
    }
    const size_t n_buf = std::min<size_t>(4, cache->ra_budget / cap);
    if (n_buf < 2) {
        GGML_LOG_WARN("%s: expert cache: prefill read-ahead needs at least 2 x %zu MiB, have %zu MiB: disabled\n", __func__,
            cap >> 20, cache->ra_budget >> 20);
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(split_backend);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    cache->ra_bufs.resize(n_buf);
    for (auto & b : cache->ra_bufs) {
        uint8_t * raw = nullptr;
        if (buft != nullptr && (b.buf = ggml_backend_buft_alloc_buffer(buft, cap + align)) != nullptr) {
            raw = (uint8_t *) ggml_backend_buffer_get_base(b.buf);
        } else if (posix_memalign(&b.heap, align, cap + align) == 0) {
            raw = (uint8_t *) b.heap;
        }
        if (raw == nullptr) {
            GGML_LOG_WARN("%s: expert cache: cannot allocate prefill read-ahead buffers: disabled\n", __func__);
            for (auto & c : cache->ra_bufs) {
                if (c.buf) { ggml_backend_buffer_free(c.buf); }
                free(c.heap);
            }
            cache->ra_bufs.clear();
            return false;
        }
        b.base = (uint8_t *) (((uintptr_t) raw + align - 1) & ~(uintptr_t) (align - 1));
        b.cap  = cap;
        b.ev   = dev ? ggml_backend_event_new(dev) : nullptr;
    }
    cache->ra_pool   = new ggml_expert_io_pool(cache->io_threads);
    cache->ra_thread = std::thread(ggml_backend_sched_expert_cache_ra_loop, cache);
    GGML_LOG_INFO("%s: expert cache: prefill read-ahead, %zu x %zu MiB %s buffers\n", __func__, n_buf, cap >> 20,
        cache->ra_bufs[0].buf ? "pinned" : "pageable");
    return true;
#else
    GGML_UNUSED(cache); GGML_UNUSED(split_backend); GGML_UNUSED(weight);
    return false;
#endif
}

static bool ggml_backend_sched_expert_cache_source(struct ggml_backend_sched_expert_cache * cache, const struct ggml_tensor * t, int * fd, uint64_t * offset);

// read-ahead: queue `weight` for reading unless a buffer already holds it. Main thread only.
static void ggml_backend_sched_expert_cache_ra_request(struct ggml_backend_sched_expert_cache * cache, ggml_backend_t split_backend,
        const struct ggml_tensor * weight) {
    int fd = -1;
    uint64_t src_offset = 0;
    if (!ggml_backend_sched_expert_cache_source(cache, weight, &fd, &src_offset)) {
        return;
    }
    const size_t align       = 4096;
    const size_t nbytes      = ggml_nbytes(weight);
    const int64_t n_expert   = weight->ne[2];
    const size_t expert_size = weight->nb[2];
    const size_t head        = (size_t) (src_offset & (align - 1));

    std::unique_lock<std::mutex> lock(cache->ra_mtx);
    int victim = -1;
    for (int i = 0; i < (int) cache->ra_bufs.size(); i++) {
        auto & b = cache->ra_bufs[i];
        if (b.weight == weight && (b.state == 1 || b.state == 2)) {
            b.last_used = cache->ra_clock; // already there or on its way
            return;
        }
    }
    for (int i = 0; i < (int) cache->ra_bufs.size(); i++) {
        auto & b = cache->ra_bufs[i];
        if (b.state == 1 || (b.weight != nullptr && b.weight == cache->ra_last)) {
            continue; // being filled, or holds the weight that is being streamed right now
        }
        if (victim < 0 || b.last_used < cache->ra_bufs[victim].last_used) {
            victim = i;
        }
    }
    if (victim < 0 || head + nbytes + align > cache->ra_bufs[victim].cap || n_expert <= 0 || expert_size == 0) {
        return;
    }
    // read only the experts a prompt batch would read: the ones copy_resident does not take from VRAM
    ggml_backend_sched_expert_tensor * m = ggml_backend_sched_expert_cache_resident_map(cache, weight, expert_size);
    auto & b = cache->ra_bufs[victim];
    b.ranges.clear();
    b.filled.assign((size_t) n_expert, 0);
    for (int64_t e = 0; e < n_expert; e++) {
        if (m != nullptr && m->slot_of_expert[e] >= 0) {
            continue;
        }
        b.filled[e] = 1;
        const size_t r0 = (size_t) e * expert_size, r1 = r0 + expert_size;
        if (!b.ranges.empty() && b.ranges.back().second == r0) {
            b.ranges.back().second = r1;
        } else {
            b.ranges.emplace_back(r0, r1);
        }
    }
    if (b.ranges.empty()) {
        return; // fully resident: nothing would be read
    }
    if (b.needs_sync) { // copied out of without an event: the copies must be done before the buffer is overwritten
        ggml_backend_synchronize(split_backend);
        b.needs_sync = false;
    }
    b.weight      = weight;
    b.state       = 1;
    b.fd          = fd;
    b.src_offset  = src_offset;
    b.head        = head;
    b.nbytes      = nbytes;
    b.expert_size = expert_size;
    b.last_used   = cache->ra_clock;
    cache->ra_todo.push_back(victim);
    lock.unlock();
    cache->ra_cv.notify_all();
}

// read-ahead, called once per prompt-batch weight copy, before the copy: learn the stream order and queue the weights the
// next splits will stream. n_tokens: tokens in the batch (small batches use few experts and are not worth reading whole).
static void ggml_backend_sched_expert_cache_ra_begin(struct ggml_backend_sched_expert_cache * cache, ggml_backend_t split_backend,
        const struct ggml_tensor * weight, int64_t n_tokens) {
    if (cache == nullptr || !cache->direct_io || cache->ra_budget == 0 || n_tokens < cache->ra_min_tokens) {
        return;
    }
    if (!ggml_backend_sched_expert_cache_ra_ensure(cache, split_backend, weight)) {
        return;
    }
    if (cache->ra_last != nullptr && cache->ra_last != weight) {
        cache->ra_next[cache->ra_last] = weight;
    }
    cache->ra_last = weight;
    cache->ra_clock++;
    cache->ra_cancel = false;
    {
        std::lock_guard<std::mutex> lock(cache->ra_mtx);
        for (auto & b : cache->ra_bufs) {
            if (b.weight == weight) {
                b.last_used = cache->ra_clock;
            }
        }
    }
    const struct ggml_tensor * t = weight;
    for (size_t d = 1; d < cache->ra_bufs.size(); d++) {
        auto it = cache->ra_next.find(t);
        if (it == cache->ra_next.end() || it->second == weight) {
            break;
        }
        t = it->second;
        ggml_backend_sched_expert_cache_ra_request(cache, split_backend, t);
    }
}

// read-ahead: copy [rel, rel + n) of `weight` to dst_tensor from a read-ahead buffer. Returns false (caller reads directly)
// unless a buffer holds those bytes; waits if the buffer is still being filled.
static bool ggml_backend_sched_expert_cache_ra_serve(struct ggml_backend_sched_expert_cache * cache, ggml_backend_t split_backend,
        const struct ggml_tensor * weight, struct ggml_tensor * dst_tensor, size_t dst_offset, uint64_t file_offset, size_t n) {
    if (weight == nullptr || cache->ra_bufs.empty()) {
        return false;
    }
    std::unique_lock<std::mutex> lock(cache->ra_mtx);
    ggml_backend_sched_expert_cache::ggml_ra_buf * b = nullptr;
    for (auto & c : cache->ra_bufs) {
        if (c.weight == weight && (c.state == 1 || c.state == 2)) {
            b = &c;
            break;
        }
    }
    if (b == nullptr) {
        return false;
    }
    cache->ra_cv.wait(lock, [b] { return b->state != 1; });
    if (b->state != 2 || file_offset < b->src_offset || n == 0) {
        cache->stats.ra_fallbacks++;
        return false;
    }
    const size_t rel = (size_t) (file_offset - b->src_offset);
    if (rel + n > b->nbytes) {
        cache->stats.ra_fallbacks++;
        return false;
    }
    for (size_t e = rel / b->expert_size; e <= (rel + n - 1) / b->expert_size; e++) {
        if (!b->filled[e]) {
            cache->stats.ra_fallbacks++;
            return false;
        }
    }
    lock.unlock(); // state 2 buffers are only changed by this (the main) thread
    ggml_backend_tensor_set_async(split_backend, dst_tensor, b->base + b->head + rel, dst_offset, n);
    if (b->ev != nullptr) {
        ggml_backend_event_record(b->ev, split_backend);
        b->ev_pending = true;
    } else {
        b->needs_sync = true;
    }
    b->last_used = ++cache->ra_clock;
    cache->stats.ra_served++;
    return true;
}

// direct I/O: copy nbytes of a weight from the file to dst_tensor at dst_offset (prompt batches copy whole experts).
// Large parallel O_DIRECT reads fill one half of the pinned staging buffer while the other half is copied to the device.
static bool ggml_backend_sched_expert_cache_stream_range(
        struct ggml_backend_sched_expert_cache * cache, ggml_backend_t split_backend, struct ggml_tensor * dst_tensor,
        size_t dst_offset, int fd, uint64_t file_offset, size_t nbytes, const struct ggml_tensor * weight = nullptr) {
#if defined(__linux__)
    const size_t align = 4096;
    if (ggml_backend_sched_expert_cache_ra_serve(cache, split_backend, weight, dst_tensor, dst_offset, file_offset, nbytes)) {
        return true;
    }
    if (!ggml_backend_sched_expert_cache_init_staging(cache, split_backend, 2 * (1u << 20))) {
        return false;
    }
    const size_t half = (cache->staging_bytes / 2) & ~(align - 1);
    const size_t job_size = 4u << 20;
    if (half < 2 * align) {
        return false;
    }
    if (cache->staging_busy) { // an earlier miss copy may still read the staging buffer
        ggml_backend_synchronize(split_backend);
        cache->staging_busy = false;
    }
    bool busy[2] = { false, false };
    size_t done = 0;
    int which = 0;
    while (done < nbytes) {
        const size_t len = std::min(nbytes - done, half - 2 * align);
        const uint64_t off = file_offset + done;
        const uint64_t a   = off & ~(uint64_t) (align - 1);
        const uint64_t end = (off + len + align - 1) & ~(uint64_t) (align - 1);
        const size_t head  = (size_t) (off - a);
        uint8_t * buf = cache->staging + (size_t) which * half;
        if (busy[which]) { // the copy that used this half must be finished
            ggml_backend_synchronize(split_backend);
            busy[0] = busy[1] = false;
        }
        std::vector<ggml_expert_io_job> jobs;
        for (uint64_t p = a; p < end; p += job_size) {
            const size_t n = (size_t) std::min<uint64_t>(job_size, end - p);
            jobs.push_back({ fd, buf + (p - a), p, n, std::min<size_t>(n, (size_t) (off + len > p ? off + len - p : 0)) });
            cache->stats.bytes_ssd += n;
        }
        const int64_t t_io = ggml_time_us();
        if (!cache->pool->run(std::move(jobs))) {
            GGML_LOG_ERROR("%s: expert cache: direct read failed while streaming %s\n", __func__, dst_tensor->name);
            return false;
        }
        cache->stats.io_ms += (ggml_time_us() - t_io) / 1000.0;
        ggml_backend_tensor_set_async(split_backend, dst_tensor, buf + head, dst_offset + done, len);
        busy[which] = true;
        which ^= 1;
        done += len;
    }
    cache->staging_busy = busy[0] || busy[1];
    return true;
#else
    GGML_UNUSED(cache); GGML_UNUSED(split_backend); GGML_UNUSED(dst_tensor); GGML_UNUSED(dst_offset);
    GGML_UNUSED(fd); GGML_UNUSED(file_offset); GGML_UNUSED(nbytes); GGML_UNUSED(weight);
    return false;
#endif
}

struct ggml_expert_miss {
    ggml_backend_sched_expert_tensor * et;
    int64_t expert;
    int     slot;
};

// direct I/O: read the missed experts (of possibly several weights) with parallel O_DIRECT reads into the pinned
// staging buffer, then copy each one into its device slot. Reads are 4 KiB aligned (a few KiB of padding per
// expert); the copy skips the padding. Batching gate/up/down of a layer keeps more reads in flight.
static bool ggml_backend_sched_expert_cache_read_direct(
        struct ggml_backend_sched_expert_cache * cache, ggml_backend_t split_backend, const std::vector<ggml_expert_miss> & misses) {
#if defined(__linux__)
    const size_t align = 4096;
    auto stride_of = [&](const ggml_expert_miss & m) { return ((m.et->expert_size + align - 1) & ~(align - 1)) + align; }; // room for head/tail padding
    size_t max_stride = 0;
    for (const auto & m : misses) {
        max_stride = std::max(max_stride, stride_of(m));
    }

    if (!ggml_backend_sched_expert_cache_init_staging(cache, split_backend, max_stride)) {
        return false;
    }
    if (max_stride > cache->staging_bytes) {
        GGML_LOG_ERROR("%s: expert cache: staging buffer too small for one expert\n", __func__);
        return false;
    }
    size_t i0 = 0;
    while (i0 < misses.size()) {
        // take as many misses as fit into the staging buffer
        size_t n = 0, used = 0;
        while (i0 + n < misses.size() && used + stride_of(misses[i0 + n]) <= cache->staging_bytes) {
            used += stride_of(misses[i0 + n]);
            n++;
        }

        // the previous async copies may still be reading the staging buffer
        if (cache->staging_busy) {
            ggml_backend_synchronize(split_backend);
            cache->staging_busy = false;
        }

        std::vector<ggml_expert_io_job> jobs;
        std::vector<size_t> pos(n), head(n);
        std::vector<size_t> job_miss;   // job -> miss index within this batch
        std::vector<int>    remaining(n, 0); // chunks of each miss still in flight (SVRAM_IO_PIPELINE)
        jobs.reserve(n);
        job_miss.reserve(n);
        size_t cur = 0;
        for (size_t k = 0; k < n; k++) {
            const ggml_expert_miss & m = misses[i0 + k];
            const ggml_backend_sched_expert_tensor & et = *m.et;
            const uint64_t off = et.src_offset + (uint64_t) m.expert * et.expert_size;
            const uint64_t a   = off & ~(uint64_t) (align - 1);
            const uint64_t end = (off + et.expert_size + align - 1) & ~(uint64_t) (align - 1);
            const uint64_t need_end = off + et.expert_size; // bytes past this may lie beyond EOF
            pos[k]  = cur;
            head[k] = (size_t) (off - a);
            // one read per expert (default), or chunks of io_chunk_bytes so a single miss keeps several reads in flight
            const uint64_t chunk = cache->io_chunk_bytes > 0 ? cache->io_chunk_bytes : end - a;
            for (uint64_t p = a; p < end; p += chunk) {
                const size_t len  = (size_t) std::min<uint64_t>(chunk, end - p);
                const size_t need = need_end > p ? (size_t) std::min<uint64_t>(len, need_end - p) : 0;
                jobs.push_back({ et.src_fd, cache->staging + cur + (size_t) (p - a), p, len, need });
                job_miss.push_back(k);
                remaining[k]++;
            }
            cache->stats.bytes_ssd += end - a;
            cur += stride_of(m);
        }

        auto issue_copy = [&](size_t k) {
            const ggml_expert_miss & m = misses[i0 + k];
            // this function is shared by two callers: live in-graph misses (a real slots_view is bound, and the
            // compute graph's MUL_MAT_ID node depends on that exact tensor object -- asserted elsewhere as
            // node->src[0] == et.slots_view) and warm start / background promotion, which run with no graph
            // built yet, so slots_view is still null and slots_persist is the only valid graph-independent
            // handle to the same device memory. Prefer slots_view when it exists; it is never wrong to prefer
            // it, since both handles alias the same memory once a graph exists.
            ggml_backend_tensor_set_async(split_backend, m.et->slots_view ? m.et->slots_view : m.et->slots_persist,
                cache->staging + pos[k] + head[k], (size_t) m.slot * m.et->expert_size, m.et->expert_size);
        };

        const int64_t t_io = ggml_time_us();
        bool ok;
        if (cache->io_pipeline) {
            // copy each expert to its slot as soon as all of its chunks have landed; the other reads keep going
            ok = cache->pool->run_streamed(std::move(jobs), [&](size_t j) {
                const size_t k = job_miss[j];
                if (--remaining[k] == 0) {
                    issue_copy(k);
                }
            });
        } else {
            ok = cache->pool->run(std::move(jobs));
        }
        if (!ok) {
            GGML_LOG_ERROR("%s: expert cache: direct read failed for %s\n", __func__, misses[i0].et->weight->name);
            return false;
        }
        cache->stats.io_ms += (ggml_time_us() - t_io) / 1000.0;

        if (!cache->io_pipeline) {
            for (size_t k = 0; k < n; k++) {
                issue_copy(k);
            }
        }
        cache->staging_busy = true;
        i0 += n;
    }
    return true;
#else
    GGML_UNUSED(cache); GGML_UNUSED(split_backend); GGML_UNUSED(misses);
    return false;
#endif
}

// ASS: confidence-gated speculative prefetch, classic/direct-io tier only. See
// docs/ASS_CPP_PORT_PROGRESS.md for the design and svram::SpeculativeGate (ggml-backend-expert-scheduler.h)
// for the ported confidence-gate math. Everything below only runs when cache->scheduler ==
// GGML_SCHED_EXPERT_SCHEDULER_ASS and cache->direct_io; it is inert (zero cost, zero behavior
// change) otherwise.

// background worker: pulls a job off spec_queue, reads its bytes with a plain blocking pread()
// (reusing ggml_expert_io_pool::read_full so the O_DIRECT read path isn't duplicated), pushes the
// completed job to spec_done. Never touches cache bookkeeping -- see the struct's own comment.
static void ggml_backend_sched_expert_cache_spec_worker_loop(struct ggml_backend_sched_expert_cache * cache) {
#if defined(__linux__)
    for (;;) {
        ggml_backend_sched_expert_cache::ggml_spec_job * job = nullptr;
        {
            std::unique_lock<std::mutex> lock(cache->spec_mtx);
            cache->spec_cv.wait(lock, [cache] { return cache->spec_stop || !cache->spec_queue.empty(); });
            if (cache->spec_stop) {
                return;
            }
            job = cache->spec_queue.back();
            cache->spec_queue.pop_back();
        }
        job->ok = ggml_expert_io_pool::read_full({ job->et->src_fd, job->staging, job->offset_aligned, job->staging_len, job->need });
        {
            std::lock_guard<std::mutex> lock(cache->spec_mtx);
            cache->spec_done.push_back(job);
        }
    }
#else
    GGML_UNUSED(cache);
#endif
}

static void ggml_backend_sched_expert_cache_spec_ensure(struct ggml_backend_sched_expert_cache * cache) {
    if (cache->spec_gate == nullptr) {
        svram::SpeculativeGateConfig cfg; // defaults match the validated Python simulation's own defaults
        cache->spec_gate = new svram::SpeculativeGate(cfg);
        if (const char * env = getenv("SVRAM_SPEC_DRIVE_GBPS")) {
            const double gbps = atof(env);
            if (gbps > 0) {
                cache->spec_drive_bytes_per_sec = gbps * 1e9;
            }
        }
    }
#if defined(__linux__)
    if (!cache->spec_worker.joinable()) {
        cache->spec_worker = std::thread([cache] { ggml_backend_sched_expert_cache_spec_worker_loop(cache); });
    }
#endif
}

// Main-thread only (called from plan(), before that tensor's real hit/miss resolution runs for
// this step): commit any speculative reads the background worker finished since the last call.
// Re-verifies both the expert and the victim slot are still free at commit time -- if a real
// miss claimed either in the meantime, the read is discarded (spec_wasted), never overwriting
// state a real access already established. A committed fill registers as a genuine hit if this
// step's required-miss resolution (which runs right after this, still inside plan()) turns out
// to need that exact expert.
static void ggml_backend_sched_expert_cache_spec_commit(struct ggml_backend_sched_expert_cache * cache, ggml_backend_t split_backend) {
#if defined(__linux__)
    std::vector<ggml_backend_sched_expert_cache::ggml_spec_job *> done;
    {
        std::lock_guard<std::mutex> lock(cache->spec_mtx);
        if (cache->spec_done.empty()) {
            return;
        }
        done.swap(cache->spec_done);
    }
    for (ggml_backend_sched_expert_cache::ggml_spec_job * job : done) {
        ggml_backend_sched_expert_tensor & et = *job->et;
        // Re-verify BOTH sides are still exactly as they were when this job was submitted:
        // the candidate itself must still be non-resident (a real miss may have fetched it since),
        // and the victim slot must still hold whatever it held at submit time (job->evicted_expert,
        // or -1 if it was empty) -- if a real access claimed either in the meantime, discard rather
        // than clobber state a real access already established.
        const bool still_valid = job->ok && et.slot_of_expert[job->expert] < 0
            && et.expert_of_slot[job->victim] == job->evicted_expert
            && et.last_use[job->victim] == job->evicted_last_use;
        if (still_valid) {
            ggml_backend_tensor_set_async(split_backend, et.slots_view ? et.slots_view : et.slots_persist,
                job->staging + job->head, (size_t) job->victim * et.expert_size, et.expert_size);
            if (job->evicted_expert >= 0) {
                et.slot_of_expert[job->evicted_expert] = -1;
            }
            et.expert_of_slot[job->victim] = (int32_t) job->expert;
            et.slot_of_expert[job->expert] = job->victim;
            et.last_use[job->victim]       = et.tick; // pre-increment tick: stale relative to this step, evictable if truly needed
            et.use_count[job->victim]      = 0;        // not yet actually used -- a speculative fill earns no LFU credit until a real hit touches it
            cache->stats.spec_committed++;
        } else {
            cache->stats.spec_wasted++;
        }
        free(job->staging);
        delete job;
    }
#else
    GGML_UNUSED(cache); GGML_UNUSED(split_backend);
#endif
}

// Main-thread only (called from plan(), after this step's real hit/miss resolution): decide
// what to speculatively prefetch for this tensor's NEXT visit (one token from now) and submit
// those reads to the background worker. See the module-top comment and
// docs/ASS_CPP_PORT_PROGRESS.md for why this predicts same-layer/next-token reuse rather than a
// genuine multi-layer lookahead (not physically available for batch=1 autoregressive decode).
static void ggml_backend_sched_expert_cache_spec_generate(struct ggml_backend_sched_expert_cache * cache, ggml_backend_sched_expert_tensor & et) {
#if defined(__linux__)
    if (et.layer < 0 || et.kind < 0 || et.src_fd < 0) {
        return; // needs both a parsed (layer,kind) identity and a direct-io source
    }
    ggml_backend_sched_expert_cache_spec_ensure(cache);
    const int32_t gate_layer = et.layer * 3 + et.kind; // keeps gate/up/down confidence independent, see struct comment

    // 1. decay the per-expert recency score, bump whatever this step actually used (cache->used
    //    was just populated by the hit/miss resolution this function runs after).
    const float decay = 0.9f;
    std::vector<int32_t> chosen;
    for (int64_t e = 0; e < et.n_expert; e++) {
        if (cache->used[e]) {
            et.spec_score[e] = et.spec_score[e] * decay + 1.0f;
            chosen.push_back((int32_t) e);
        } else {
            et.spec_score[e] *= decay;
        }
    }

    // 2. resolve whatever was predicted last visit against this visit's real outcome.
    cache->spec_gate->observe(gate_layer, chosen);

    // 3. candidates for the NEXT visit: highest spec_score among not-currently-resident experts.
    const int top_k = cache->spec_gate->config().top_k;
    std::vector<int32_t> ranked;
    ranked.reserve((size_t) et.n_expert);
    for (int64_t e = 0; e < et.n_expert; e++) {
        if (et.slot_of_expert[e] < 0 && et.spec_score[e] > 0.0f) {
            ranked.push_back((int32_t) e);
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(), [&et](int32_t a, int32_t b) { return et.spec_score[a] > et.spec_score[b]; });
    if ((int) ranked.size() > top_k) {
        ranked.resize((size_t) top_k);
    }
    cache->spec_gate->set_pending(gate_layer, ranked);
    if (ranked.empty()) {
        return;
    }

    // 4. gate: which of those candidates actually earn a speculative read against the shared budget.
    std::vector<svram::SpeculativeCandidate> pool;
    pool.reserve(ranked.size());
    const double t_read = cache->spec_drive_bytes_per_sec > 0 ? (double) et.expert_size / cache->spec_drive_bytes_per_sec : 0.0;
    for (int32_t e : ranked) {
        pool.push_back({ gate_layer, e, t_read });
    }
    const auto decisions = cache->spec_gate->plan_window(pool, /*window_steps=*/top_k);

    // 5. issue: prefer a genuinely empty slot; once the cache is warm (the common case -- an
    //    empty-slots-only policy would leave this permanently inert once the cache fills, which
    //    is exactly what an earlier version of this function did and was verified empirically to
    //    never fire past the first couple of steps) fall back to evicting a slot NOT touched this
    //    tick, using the exact same LRU/LFU comparison the required-miss path already trusts
    //    (ggml_backend_sched_expert_cache_plan's own eviction loop above). This can still turn
    //    out to be a mistake if the evicted expert is needed again soon -- that shows up as an
    //    ordinary extra miss in the required path's own stats, not a correctness bug (re-verified
    //    at commit time regardless, see spec_commit). `claimed` prevents two decisions in this
    //    same call from picking the same victim slot.
    const size_t align = 4096;
    std::vector<bool> claimed(et.n_slots, false);
    for (const auto & d : decisions) {
        if (!d.fire) {
            continue;
        }
        int victim = -1;
        for (int s = 0; s < et.n_slots; s++) {
            if (!claimed[s] && et.expert_of_slot[s] < 0) {
                victim = s;
                break;
            }
        }
        if (victim < 0) {
            for (int s = 0; s < et.n_slots; s++) {
                if (claimed[s] || et.last_use[s] == et.tick) {
                    continue; // already spoken for this call, or genuinely needed this step
                }
                if (victim < 0) {
                    victim = s;
                    continue;
                }
                const bool better = cache->params.policy == GGML_SCHED_EXPERT_CACHE_LFU
                    ? (et.use_count[s] < et.use_count[victim] || (et.use_count[s] == et.use_count[victim] && et.last_use[s] < et.last_use[victim]))
                    : (et.last_use[s] < et.last_use[victim]);
                if (better) {
                    victim = s;
                }
            }
        }
        if (victim < 0) {
            break; // every slot is needed by this exact step; nothing safe to use
        }
        claimed[victim] = true;
        const uint64_t off = et.src_offset + (uint64_t) d.key.expert * et.expert_size;
        const uint64_t a   = off & ~(uint64_t) (align - 1);
        const uint64_t end = (off + et.expert_size + align - 1) & ~(uint64_t) (align - 1);
        auto * job = new ggml_backend_sched_expert_cache::ggml_spec_job();
        job->et             = &et;
        job->expert         = d.key.expert;
        job->victim         = victim;
        job->evicted_expert = et.expert_of_slot[victim];
        job->evicted_last_use = et.last_use[victim];
        job->offset_aligned = a;
        job->staging_len    = (size_t) (end - a);
        job->head            = (size_t) (off - a);
        job->need            = job->head + et.expert_size;
        if (posix_memalign((void **) &job->staging, align, job->staging_len) != 0) {
            delete job;
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(cache->spec_mtx);
            cache->spec_queue.push_back(job);
        }
        cache->spec_cv.notify_one();
        cache->stats.spec_issued++;
    }
#else
    GGML_UNUSED(cache); GGML_UNUSED(et);
#endif
}

// classic slot cache (misses read from RAM or the SSD): fill the slots from a usage profile before the first prompt, reading the
// experts from the model file with the direct-I/O path (or from the host mapping), so prompt batches can reuse them
static double ggml_backend_sched_expert_cache_warm_classic(ggml_backend_sched_t sched, const char * path) {
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    if (cache == nullptr || cache->tensors.empty()) {
        return -1.0;
    }
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        GGML_LOG_WARN("%s: expert cache: cannot open warm profile %s\n", __func__, path);
        return -1.0;
    }
    const int64_t t0 = ggml_time_us();
    std::map<int, std::vector<float>> prof;
    int layer, expert; float w;
    while (fscanf(f, "%d %d %f", &layer, &expert, &w) == 3) {
        auto & v = prof[layer];
        if (v.size() <= (size_t) expert) {
            v.resize((size_t) expert + 1, 0.0f);
        }
        v[expert] = w;
    }
    fclose(f);
    std::vector<ggml_expert_miss> misses;
    struct host_item { ggml_backend_sched_expert_tensor * et; int64_t expert; int slot; };
    std::vector<host_item> host_items;
    ggml_backend_t backend = nullptr;
    int64_t n_loaded = 0;
    for (auto & it : cache->tensors) {
        ggml_backend_sched_expert_tensor & et = it.second;
        if (et.slots_persist == nullptr) {
            continue;
        }
        if (backend == nullptr) {
            backend = sched->backends[et.backend_id];
        }
        int lay = -1;
        sscanf(et.weight->name, "blk.%d.", &lay);
        auto pv = prof.find(lay);
        et.slot_of_expert.assign(et.n_expert, -1);
        et.expert_of_slot.assign(et.n_slots, -1);
        et.last_use.assign(et.n_slots, 0);
        et.use_count.assign(et.n_slots, 0);
        if (pv == prof.end()) {
            continue;
        }
        std::vector<int> order(et.n_expert);
        for (int e = 0; e < (int) et.n_expert; e++) {
            order[e] = e;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const float wa = (size_t) a < pv->second.size() ? pv->second[a] : 0.0f;
            const float wb = (size_t) b < pv->second.size() ? pv->second[b] : 0.0f;
            return wa > wb;
        });
        for (int i = 0; i < et.n_slots && i < (int) order.size(); i++) {
            const int e = order[i];
            if ((size_t) e >= pv->second.size() || pv->second[e] <= 0.0f) {
                break;
            }
            et.slot_of_expert[e] = i;
            et.expert_of_slot[i] = e;
            et.use_count[i] = 1;
            if (et.src_fd >= 0 && cache->direct_io) {
                misses.push_back({ &et, e, i });
            } else {
                host_items.push_back({ &et, e, i });
            }
            n_loaded++;
        }
    }
    if (backend == nullptr) {
        return -1.0;
    }
    if (!misses.empty() && !ggml_backend_sched_expert_cache_read_direct(cache, backend, misses)) {
        return -1.0;
    }
    for (const auto & h : host_items) {
        ggml_backend_tensor_set_async(backend, h.et->slots_persist, (const uint8_t *) h.et->weight->data + (size_t) h.expert * h.et->expert_size,
            (size_t) h.slot * h.et->expert_size, h.et->expert_size);
    }
    ggml_backend_synchronize(backend);
    cache->staging_busy = false;
    const double ms = (ggml_time_us() - t0) / 1000.0;
    GGML_LOG_INFO("%s: expert cache warm start (slot cache): %lld expert slots from %s in %.0f ms (%zu direct reads)\n", __func__,
        (long long) n_loaded, path, ms, misses.size());
    return ms;
}

// compute time: make the experts selected by `ids` resident in the slots and upload the remapped ids
static enum ggml_status ggml_backend_sched_expert_cache_plan(
        ggml_backend_sched_t sched, ggml_backend_sched_expert_tensor & et, ggml_backend_t split_backend,
        struct ggml_tensor ** prev_ids_tensor, std::vector<ggml_expert_miss> & direct_misses) {
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    struct ggml_tensor * ids = et.ids_orig;
    GGML_ASSERT(ids != nullptr && et.slots_view != nullptr && et.ids_remap != nullptr);

    const int64_t t_start = ggml_time_us();

    // download the logical ids (they are produced by a previous split on the device)
    if (ids != *prev_ids_tensor) {
        ggml_backend_t ids_backend = ggml_backend_sched_get_tensor_backend(sched, ids);
        if (ids_backend == NULL) {
            ids_backend = split_backend;
        }
        cache->ids_host.resize(ggml_nbytes(ids) / sizeof(int32_t));
        ggml_backend_tensor_get_async(ids_backend, ids, cache->ids_host.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(ids_backend);
        *prev_ids_tensor = ids;
    }

    // ASS: commit any speculative fills the background worker finished since this tensor was
    // last visited, BEFORE this step's own hit/miss resolution runs -- so a speculative fill
    // that happens to match what this step needs correctly registers as a hit below, not a
    // redundant miss. See ggml_backend_sched_expert_cache_spec_commit's own comment.
    if (cache->scheduler == GGML_SCHED_EXPERT_SCHEDULER_ASS && cache->direct_io) {
        ggml_backend_sched_expert_cache_spec_commit(cache, split_backend);
    }

    const int64_t n_expert = et.n_expert;
    et.tick++;

    // distinct experts required by this step
    cache->used.assign(n_expert, 0);
    int64_t n_used = 0;
    for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
        for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
            const int32_t id = cache->ids_host[i1 * ids->nb[1]/sizeof(int32_t) + i0 * ids->nb[0]/sizeof(int32_t)];
            GGML_ASSERT(id >= 0 && id < n_expert);
            if (!cache->used[id]) {
                cache->used[id] = 1;
                n_used++;
            }
        }
    }
    if (cache->trace != nullptr && strstr(et.weight->name, "gate_exps") != nullptr) {
        int layer = -1;
        sscanf(et.weight->name, "blk.%d.", &layer);
        fprintf(cache->trace, "%d", layer);
        for (int64_t e = 0; e < n_expert; e++) {
            if (cache->used[e]) {
                fprintf(cache->trace, " %d", (int) e);
            }
        }
        fputc('\n', cache->trace);
    }
    if (n_used > et.n_slots) {
        GGML_LOG_ERROR("%s: expert cache: %s requires %lld distinct experts but only %d slots are available; "
            "increase the cache size or reduce the batch size (-ub)\n", __func__, et.weight->name, (long long) n_used, et.n_slots);
        return GGML_STATUS_FAILED;
    }

    // hits: touch resident experts first so that they cannot be chosen as victims
    int64_t n_hits = 0;
    for (int64_t e = 0; e < n_expert; e++) {
        if (!cache->used[e]) {
            continue;
        }
        const int32_t s = et.slot_of_expert[e];
        if (s >= 0) {
            et.last_use[s] = et.tick;
            et.use_count[s]++;
            n_hits++;
        }
    }

    // misses: choose a victim slot per policy and copy the expert
    const uint8_t * src_base = (const uint8_t *) et.weight->data;
    int64_t n_miss = 0;
    int64_t n_evict = 0;
    int next_scan = 0; // empty-slot scan cursor
    for (int64_t e = 0; e < n_expert; e++) {
        if (!cache->used[e] || et.slot_of_expert[e] >= 0) {
            continue;
        }
        int victim = -1;
        // prefer empty slots
        for (; next_scan < et.n_slots; next_scan++) {
            if (et.expert_of_slot[next_scan] < 0) {
                victim = next_scan++;
                break;
            }
        }
        if (victim < 0) {
            for (int s = 0; s < et.n_slots; s++) {
                if (et.last_use[s] == et.tick) {
                    continue; // needed by this step
                }
                if (victim < 0) {
                    victim = s;
                    continue;
                }
                bool better;
                if (cache->params.policy == GGML_SCHED_EXPERT_CACHE_LFU) {
                    better = et.use_count[s] < et.use_count[victim] ||
                             (et.use_count[s] == et.use_count[victim] && et.last_use[s] < et.last_use[victim]);
                } else {
                    better = et.last_use[s] < et.last_use[victim];
                }
                if (better) {
                    victim = s;
                }
            }
            GGML_ASSERT(victim >= 0);
            const int32_t old = et.expert_of_slot[victim];
            if (old >= 0) {
                et.slot_of_expert[old] = -1;
                n_evict++;
            }
        }
        et.expert_of_slot[victim] = (int32_t) e;
        et.slot_of_expert[e]      = victim;
        et.last_use[victim]       = et.tick;
        et.use_count[victim]      = 1;

        if (et.src_fd >= 0) {
            direct_misses.push_back({ &et, e, victim });
        } else {
            ggml_backend_tensor_set_async(split_backend, et.slots_view,
                src_base + (size_t) e * et.expert_size, (size_t) victim * et.expert_size, et.expert_size);
        }
        n_miss++;
    }

    // remapped ids with the same layout as the original tensor
    et.remap_host.assign(cache->ids_host.size(), 0);
    for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
        for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
            const size_t idx = i1 * ids->nb[1]/sizeof(int32_t) + i0 * ids->nb[0]/sizeof(int32_t);
            et.remap_host[idx] = et.slot_of_expert[cache->ids_host[idx]];
        }
    }
    ggml_backend_tensor_set_async(split_backend, et.ids_remap, et.remap_host.data(), 0, ggml_nbytes(ids));

    cache->stats.n_steps++;
    cache->stats.accesses    += n_used;
    cache->stats.hits        += n_hits;
    cache->stats.misses      += n_miss;
    cache->stats.evictions   += n_evict;
    cache->stats.bytes_h2d   += (uint64_t) n_miss * et.expert_size;
    cache->stats.ids_uploads += 1;
    cache->stats.max_used_per_step = std::max<uint64_t>(cache->stats.max_used_per_step, (uint64_t) n_used);
    cache->stats.host_ms += (ggml_time_us() - t_start) / 1000.0;

    // ASS: after this step's real needs are satisfied, decide what to speculatively prefetch
    // for this tensor's next visit. See ggml_backend_sched_expert_cache_spec_generate.
    if (cache->scheduler == GGML_SCHED_EXPERT_SCHEDULER_ASS && cache->direct_io) {
        ggml_backend_sched_expert_cache_spec_generate(cache, et);
    }

    return GGML_STATUS_SUCCESS;
}

// compute time, once per split: make the experts needed by every cached weight of the split resident. All misses
// (gate/up/down of a layer are missed together) go out as one batch of reads.
static enum ggml_status ggml_backend_sched_expert_cache_load_group(
        ggml_backend_sched_t sched, const std::vector<ggml_backend_sched_expert_tensor *> & group, ggml_backend_t split_backend,
        struct ggml_tensor ** prev_ids_tensor) {
    // a small (decode) batch: the prompt is over, stop any read-ahead so it does not compete with the miss reads
    sched->expert_cache->ra_cancel = true;
    std::vector<ggml_expert_miss> direct_misses;
    for (ggml_backend_sched_expert_tensor * et : group) {
        enum ggml_status st = ggml_backend_sched_expert_cache_plan(sched, *et, split_backend, prev_ids_tensor, direct_misses);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    if (!direct_misses.empty()) {
        const int64_t t_start = ggml_time_us();
        if (!ggml_backend_sched_expert_cache_read_direct(sched->expert_cache, split_backend, direct_misses)) {
            return GGML_STATUS_FAILED;
        }
        sched->expert_cache->stats.host_ms += (ggml_time_us() - t_start) / 1000.0;
    }
    return GGML_STATUS_SUCCESS;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // expert cache: MUL_MAT_ID on host expert weights runs on the device regardless of the batch size
    if (ggml_backend_sched_expert_cache_weight(sched, tensor) != NULL) {
        const int b = ggml_backend_sched_expert_cache_backend(sched, tensor);
        if (b >= 0) {
            SET_CAUSE(tensor, "1.xc");
            return b;
        }
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 0: expert cache bookkeeping (slot buffers must exist before the input copies are created)
    if (sched->expert_cache) {
        ggml_backend_sched_expert_cache_prepare(sched, graph);
    }

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // expert cache: a cached MUL_MAT_ID must be the first node of its split so that its routing ids
            // (produced by earlier nodes) are complete when the split's inputs are prepared
            ggml_backend_sched_expert_tensor * xc = nullptr;
            if (sched->expert_cache) {
                struct ggml_tensor * w = ggml_backend_sched_expert_cache_weight(sched, node);
                if (w) {
                    auto it = sched->expert_cache->tensors.find(w);
                    if (it != sched->expert_cache->tensors.end() && it->second.backend_id == node_backend_id) {
                        xc = &it->second;
                    }
                }
            }

            // check if we should start a new split based on the sources of the current node
            bool need_new_split = xc != nullptr && !sched->expert_cache->zero_copy && i != split->i_start;
            if (!need_new_split && node_backend_id == cur_backend_id && split->n_inputs > 0) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }

            // expert cache: remember the logical ids tensor before any input substitution below
            struct ggml_tensor * xc_ids = xc != nullptr ? node->src[2] : nullptr;

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src->flags & GGML_TENSOR_FLAG_INPUT && sched->n_copies > 1) {
                    if (tensor_id_copy(src_id, src_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[src_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy;
                            if (c == sched->cur_copy) {
                                tensor_copy = src; // use the original tensor as the current copy
                            } else {
                                tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            }
                            ggml_set_input(tensor_copy);
                            ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            tensor_id_copy(src_id, src_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_graph_inputs = sched->n_graph_inputs++;
                        if (n_graph_inputs >= sched->graph_inputs_capacity) {
                            ggml_backend_sched_graph_inputs_grow(sched);
                        }
                        sched->graph_inputs[n_graph_inputs] = src;
                    }
                }

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy;
                            if (xc != nullptr && j == 0) {
                                // expert cache: the "copy" is the persistent compact slot buffer on the device
                                tensor_copy = ggml_backend_sched_expert_cache_slots_view(sched, *xc);
                            } else {
                                tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                                if (sched->n_copies > 1) {
                                    ggml_set_input(tensor_copy);
                                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                                }
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = src;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }

            if (xc != nullptr) {
                GGML_ASSERT(node->src[0] == xc->slots_view && "expert cache: weight copy was not routed through the slot buffer");
                ggml_backend_sched_expert_cache_bind_ids(sched, node, *xc, xc_ids);
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & deps = *(std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> *) user_data;
            std::vector<ggml_tensor *> & keep = deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .user_data     = */ &alloc_deps,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes;

    // remember the actual graph_size for performing reallocation checks later [GGML_SCHED_DEBUG_REALLOC]
    sched->debug_prev_graph_size = sched->debug_graph_size;
    sched->debug_graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && sched->debug_prev_graph_size == sched->debug_graph_size;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->debug_graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

// zero-copy tier, prompt batches: while copying whole experts to the temporary device tensor, take the experts that are
// resident in VRAM from their slot (device to device) and copy only the others from host RAM. Returns false if not applicable.
static bool ggml_backend_sched_expert_cache_copy_resident(ggml_backend_sched_t sched, const struct ggml_tensor * input,
        struct ggml_tensor * input_cpy, ggml_backend_t backend, int32_t first_id, int32_t last_id, size_t expert_size, size_t padding_end) {
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    ggml_backend_sched_expert_tensor * m = ggml_backend_sched_expert_cache_resident_map(cache, input, expert_size);
    if (m == nullptr) {
        return false;
    }
    ggml_backend_sched_expert_tensor & et = cache->tensors.find(const_cast<struct ggml_tensor *>(input))->second;
    bool any = false;
    for (int32_t e = first_id; e <= last_id; e++) {
        if (m->slot_of_expert[e] >= 0) {
            any = true;
            break;
        }
    }
    if (!any) {
        return false;
    }
    auto shape = [&](struct ggml_tensor * t, size_t n) {
        t->ne[0] = (int64_t) n;
        t->nb[1] = t->nb[2] = t->nb[3] = n;
    };
    shape(cache->xfer_src, expert_size);
    shape(cache->xfer_dst, expert_size);
    cache->xfer_src->buffer = et.buffer;
    cache->xfer_dst->buffer = input_cpy->buffer;
    char * slot_base = (char *) ggml_backend_buffer_get_base(et.buffer);
    int src_fd = -1;
    uint64_t src_off = 0;
    const bool have_source = ggml_backend_sched_expert_cache_source(cache, input, &src_fd, &src_off);
    int32_t e = first_id;
    while (e <= last_id) {
        const int32_t sl = m->slot_of_expert[e];
        if (sl >= 0) {
            cache->xfer_src->data = slot_base + (size_t) sl * expert_size;
            cache->xfer_dst->data = (char *) input_cpy->data + (size_t) e * expert_size;
            ggml_backend_tensor_copy_async(backend, backend, cache->xfer_src, cache->xfer_dst);
            e++;
        } else {
            int32_t e2 = e;
            while (e2 + 1 <= last_id && m->slot_of_expert[e2 + 1] < 0) {
                e2++;
            }
            const size_t run_bytes = (size_t) (e2 - e + 1) * expert_size;
            if (!(have_source && ggml_backend_sched_expert_cache_stream_range(cache, backend, input_cpy, (size_t) e * expert_size,
                    src_fd, src_off + (size_t) e * expert_size, run_bytes, input))) {
                ggml_backend_tensor_set_async(backend, input_cpy, (const uint8_t *) input->data + (size_t) e * expert_size,
                    (size_t) e * expert_size, run_bytes);
            }
            e = e2 + 1;
        }
    }
    if (padding_end > 0) { // the bytes after the last expert must not hold NaNs (MMQ reads a little past the end)
        ggml_backend_tensor_set_async(backend, input_cpy, (const uint8_t *) input->data + (size_t) (last_id + 1) * expert_size,
            (size_t) (last_id + 1) * expert_size, padding_end);
    }
    return true;
}

// promotion copies: enqueue them from a helper thread so the token loop never waits on the CUDA copy queue
static void ggml_backend_sched_expert_cache_worker_loop(struct ggml_backend_sched_expert_cache * cache) {
    for (;;) {
        std::vector<ggml_backend_sched_expert_cache::ggml_promote_job> jobs;
        {
            std::unique_lock<std::mutex> lock(cache->wmtx);
            cache->wcv.wait(lock, [&] { return cache->wstop || !cache->wjobs.empty(); });
            if (cache->wstop) {
                return;
            }
            jobs.swap(cache->wjobs);
            cache->wbusy = true;
        }
        for (const auto & j : jobs) {
            ggml_backend_tensor_set_async(cache->copy_backend, j.dst, j.src, j.off, j.size);
        }
        ggml_backend_synchronize(cache->copy_backend); // the copies are complete when the worker reports idle
        {
            std::lock_guard<std::mutex> lock(cache->wmtx);
            cache->wbusy = false;
        }
        cache->wcv_idle.notify_all();
    }
}

static void ggml_backend_sched_expert_cache_submit(struct ggml_backend_sched_expert_cache * cache, std::vector<ggml_backend_sched_expert_cache::ggml_promote_job> && jobs) {
    if (jobs.empty()) {
        return;
    }
    if (!cache->worker.joinable()) {
        cache->worker = std::thread(ggml_backend_sched_expert_cache_worker_loop, cache);
    }
    {
        std::lock_guard<std::mutex> lock(cache->wmtx);
        for (auto & j : jobs) {
            cache->wjobs.push_back(j);
        }
    }
    cache->wcv.notify_one();
}

// wait until every submitted copy has been enqueued and has completed
static void ggml_backend_sched_expert_cache_wait_idle(struct ggml_backend_sched_expert_cache * cache) {
    if (!cache->worker.joinable()) {
        return;
    }
    std::unique_lock<std::mutex> lock(cache->wmtx);
    cache->wcv_idle.wait(lock, [&] { return cache->wjobs.empty() && !cache->wbusy; });
}

// zero-copy tier, once per token boundary (the previous graph is complete, the next one is not launched yet):
// 1. read the use counters the kernels incremented, 2. commit last boundary's copies (flip their table entries to the VRAM
// slots), 3. copy the most used experts that were served from RAM into VRAM slots on a second stream, so the copies overlap
// with the next token's compute, and point the evicted experts back at their host copy.
static void ggml_backend_sched_expert_cache_promote(ggml_backend_sched_t sched) {
    struct ggml_backend_sched_expert_cache * cache = sched->expert_cache;
    if (cache == nullptr || !cache->zero_copy || cache->ctl_buffer == nullptr || cache->layers.empty()) {
        return;
    }
    ggml_backend_sched_expert_tensor * any = nullptr;
    for (auto & it : cache->tensors) {
        if (it.second.ptr_table != nullptr) {
            any = &it.second;
            break;
        }
    }
    if (any == nullptr) {
        return; // this graph does not use the tables (prompt batches)
    }
    ggml_backend_t main = sched->backends[any->backend_id];
    if (cache->copy_backend == nullptr) {
        ggml_backend_dev_t dev = ggml_backend_get_device(main);
        cache->copy_backend = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
        if (cache->copy_backend == nullptr) {
            GGML_LOG_WARN("%s: expert cache: no second stream for promotion, staying with the initial residency\n", __func__);
            cache->max_promote = 0;
        }
    }
    const int64_t t_start = ggml_time_us();
    int64_t tp[8]; tp[0] = t_start;
    const size_t n = (size_t) cache->ctl_stride;
    const uint64_t tick = ++cache->promote_tick;
    auto master_of = [](ggml_backend_sched_expert_tensor * const (&L)[3]) {
        return L[2] ? L[2] : (L[1] ? L[1] : L[0]);
    };

    // 1. usage since the last boundary
    ggml_backend_tensor_get_async(main, cache->ctl_cnt_view, cache->counts.data(), 0, cache->counts.size() * sizeof(uint32_t));
    ggml_backend_synchronize(main);
    tp[1] = ggml_time_us();
    struct cand { int layer; int64_t expert; uint32_t used; };
    std::vector<cand> cands;
    uint64_t n_used = 0, n_hit = 0;
    for (auto & kv : cache->layers) {
        ggml_backend_sched_expert_tensor * m = master_of(kv.second);
        if (m == nullptr || m->slots_persist == nullptr) {
            continue;
        }
        const size_t base = (size_t) m->ctl_index * n;
        for (int64_t e = 0; e < m->n_expert; e++) {
            const uint32_t d = cache->counts[base + e] - cache->prev_counts[base + e];
            cache->score[base + e] = cache->score[base + e] * cache->score_decay + (float) d;
            if (d == 0) {
                continue;
            }
            n_used++;
            const int32_t sl = m->slot_of_expert[e];
            if (sl >= 0) {
                m->last_use[sl] = tick;
                m->use_count[sl]++;
                n_hit++;
            } else {
                cands.push_back({ kv.first, e, d });
            }
        }
    }
    cache->prev_counts = cache->counts;
    cache->stats.n_steps++;
    cache->stats.accesses += n_used;
    cache->stats.hits     += n_hit;
    cache->stats.misses   += n_used - n_hit;
    tp[2] = ggml_time_us();

    // 2. commit the copies issued at the previous boundary
    bool table_dirty = false;
    if (!cache->pending.empty()) {
        ggml_backend_sched_expert_cache_wait_idle(cache);
        for (const auto & pr : cache->pending) {
            auto & L = cache->layers[pr.layer];
            for (int k = 0; k < 3; k++) {
                ggml_backend_sched_expert_tensor * et = L[k];
                if (et != nullptr) {
                    cache->shadow[(size_t) et->ctl_index * n + (size_t) pr.expert] =
                        (int64_t) (uintptr_t) ((char *) ggml_backend_buffer_get_base(et->buffer) + (size_t) pr.slot * et->expert_size);
                }
            }
            master_of(L)->slot_of_expert[pr.expert] = pr.slot;
            table_dirty = true;
            if (cache->check) {
                for (int k = 0; k < 3; k++) {
                    ggml_backend_sched_expert_tensor * et = L[k];
                    if (et == nullptr) {
                        continue;
                    }
                    std::vector<uint8_t> a(4096), b(4096);
                    ggml_backend_tensor_get(et->slots_persist, a.data(), (size_t) pr.slot * et->expert_size, 4096);
                    memcpy(b.data(), (const uint8_t *) et->weight->data + (size_t) pr.expert * et->expert_size, 4096);
                    if (memcmp(a.data(), b.data(), 4096) != 0 && cache->check_errors++ < 20) {
                        int holds = -1;
                        for (int64_t e2 = 0; e2 < et->n_expert && holds < 0; e2++) {
                            if (memcmp(a.data(), (const uint8_t *) et->weight->data + (size_t) e2 * et->expert_size, 4096) == 0) {
                                holds = (int) e2;
                            }
                        }
                        GGML_LOG_ERROR("promote check: DATA MISMATCH layer %d expert %lld slot %d kind %d (tick %llu): the slot holds expert %d (-1 = none of the 128); master says slot holds %d\n",
                            pr.layer, (long long) pr.expert, pr.slot, k, (unsigned long long) tick, holds, master_of(L)->expert_of_slot[pr.slot]);
                    }
                }
            }
        }
        cache->pending.clear();
    }
    tp[3] = ggml_time_us();

    // 3. promote the most used experts that were served from RAM
    std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
        return a.used != b.used ? a.used > b.used : (a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert);
    });
    int n_promoted = 0;
    std::vector<ggml_backend_sched_expert_cache::ggml_promote_job> jobs;
    for (const cand & c : cands) {
        if (n_promoted >= cache->max_promote) {
            break;
        }
        auto & L = cache->layers[c.layer];
        ggml_backend_sched_expert_tensor * m = master_of(L);
        if (m->slot_of_expert[c.expert] >= 0) {
            continue; // became resident by the commit above
        }
        // victim: an empty slot, else the resident expert with the lowest recent-use score (never one used this token);
        // admission: the candidate must have a higher score than the victim, otherwise the copy is not worth the traffic
        const size_t mbase = (size_t) m->ctl_index * n;
        int victim = -1;
        float victim_score = 0.0f;
        for (int sl = 0; sl < m->n_slots; sl++) {
            if (m->expert_of_slot[sl] < 0) {
                victim = sl;
                victim_score = -1.0f;
                break;
            }
            if (m->last_use[sl] >= tick) {
                continue;
            }
            const float sc = cache->score[mbase + (size_t) m->expert_of_slot[sl]];
            if (victim < 0 || sc < victim_score) {
                victim = sl;
                victim_score = sc;
            }
        }
        if (victim < 0 || cache->score[mbase + (size_t) c.expert] <= victim_score) {
            continue;
        }
        const int32_t old = m->expert_of_slot[victim];
        if (old >= 0) {
            for (int k = 0; k < 3; k++) {
                ggml_backend_sched_expert_tensor * et = L[k];
                if (et != nullptr) {
                    cache->shadow[(size_t) et->ctl_index * n + (size_t) old] =
                        (int64_t) (uintptr_t) ((const uint8_t *) et->weight->data + (size_t) old * et->expert_size);
                }
            }
            m->slot_of_expert[old] = -1;
            cache->stats.evictions++;
            table_dirty = true;
        }
        m->expert_of_slot[victim] = (int32_t) c.expert;   // reserved; resident once its copy is committed
        m->last_use[victim] = tick;
        m->use_count[victim] = 1;
        for (int k = 0; k < 3; k++) {
            ggml_backend_sched_expert_tensor * et = L[k];
            if (et != nullptr && et->slots_persist != nullptr) {
                jobs.push_back({ et->slots_persist, (const uint8_t *) et->weight->data + (size_t) c.expert * et->expert_size,
                    (size_t) victim * et->expert_size, et->expert_size });
                cache->stats.bytes_h2d += et->expert_size;
            }
        }
        cache->pending.push_back({ c.layer, c.expert, victim });
        n_promoted++;
    }

    if (cache->check) {
        for (auto & kv : cache->layers) {
            ggml_backend_sched_expert_tensor * m = master_of(kv.second);
            if (m == nullptr) {
                continue;
            }
            for (int64_t e = 0; e < m->n_expert; e++) {
                const int32_t sl = m->slot_of_expert[e];
                if (sl >= 0 && m->expert_of_slot[sl] != (int32_t) e && cache->check_errors++ < 20) {
                    GGML_LOG_ERROR("promote check: BOOKKEEPING layer %d expert %lld says slot %d but the slot holds expert %d (tick %llu)\n", kv.first, (long long) e, sl, m->expert_of_slot[sl], (unsigned long long) tick);
                }
            }
        }
    }
    ggml_backend_sched_expert_cache_submit(cache, std::move(jobs));
    tp[4] = ggml_time_us();
    // 4. push the pointer tables (stream-ordered before the next graph)
    if (table_dirty) {
        ggml_backend_tensor_set_async(main, cache->ctl_ptr_view, cache->shadow.data(), 0, cache->ctl_ptr_bytes);
    }
    if (cache->debug_sync) {
        ggml_backend_sched_expert_cache_wait_idle(cache);
        ggml_backend_synchronize(main);
    }
    tp[5] = ggml_time_us();
    if (cache->prof) {
        for (int i = 0; i < 5; i++) {
            cache->prof_ms[i] += (tp[i + 1] - tp[i]) / 1000.0;
        }
        if (++cache->prof_steps % 512 == 0) {
            GGML_LOG_INFO("promote profile (ms/step over %lld steps): counters %.3f | scoring %.3f | commit-sync %.3f | decide+issue %.3f | table push %.3f\n",
                (long long) cache->prof_steps, cache->prof_ms[0] / cache->prof_steps, cache->prof_ms[1] / cache->prof_steps,
                cache->prof_ms[2] / cache->prof_steps, cache->prof_ms[3] / cache->prof_steps, cache->prof_ms[4] / cache->prof_steps);
        }
    }
    cache->stats.host_ms += (ggml_time_us() - t_start) / 1000.0;
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_expert_cache_promote(sched);
    struct ggml_backend_sched_split * splits = sched->splits;

    ggml_tensor * prev_ids_tensor = nullptr;
    std::unordered_set<ggml_backend_sched_expert_tensor *> expert_cache_preloaded; // loaded early with an earlier split of the same layer
    std::vector<int32_t> ids;
    std::vector<ggml_bitset_t> used_ids;

    int prev_backend_id = -1;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(sched->backends[prev_backend_id]);
            }
        }

        // expert cache: a cached MUL_MAT_ID starts its own split, so gate/up/down of a layer are three consecutive splits
        // that share one ids tensor. Make all of them resident here with one wait and one batch of reads.
        // (zero-copy mode has nothing to load: the kernels read the experts in place)
        if (sched->expert_cache && !sched->expert_cache->zero_copy) {
            auto cached_inputs = [&](int sid, std::vector<ggml_backend_sched_expert_tensor *> & out) {
                struct ggml_backend_sched_split * sp = &sched->splits[sid];
                for (int k = 0; k < sp->n_inputs; k++) {
                    auto it = sched->expert_cache->tensors.find(sp->inputs[k]);
                    if (it != sched->expert_cache->tensors.end() &&
                        it->second.slots_view == tensor_copy(sp->inputs[k], sp->backend_id, sched->cur_copy)) {
                        out.push_back(&it->second);
                    }
                }
            };
            std::vector<ggml_backend_sched_expert_tensor *> cache_group;
            cached_inputs(split_id, cache_group);
            bool already_loaded = false;
            for (auto * et : cache_group) {
                already_loaded |= expert_cache_preloaded.erase(et) > 0;
            }
            if (!cache_group.empty() && !already_loaded) {
                struct ggml_tensor * group_ids = cache_group[0]->ids_orig;
                for (int j = split_id + 1; j < sched->n_splits && j <= split_id + 8; j++) {
                    if (sched->splits[j].backend_id != split_backend_id) {
                        break;
                    }
                    std::vector<ggml_backend_sched_expert_tensor *> next;
                    cached_inputs(j, next);
                    if (next.empty()) {
                        continue;
                    }
                    if (next[0]->ids_orig != group_ids) {
                        break;
                    }
                    for (auto * et : next) {
                        cache_group.push_back(et);
                        expert_cache_preloaded.insert(et);
                    }
                }
                // wait for the split backend to finish using the slots before overwriting them
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }
                enum ggml_status st = ggml_backend_sched_expert_cache_load_group(sched, cache_group, split_backend, &prev_ids_tensor);
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }

        // copy the input tensors to the split backend
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
            struct ggml_tensor * input = split->inputs[input_id];
            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

            if (sched->expert_cache) {
                auto it = sched->expert_cache->tensors.find(input);
                if (it != sched->expert_cache->tensors.end() && it->second.slots_view == input_cpy) {
                    continue; // handled above
                }
            }

            if (input->flags & GGML_TENSOR_FLAG_INPUT) {
                // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }
                ggml_backend_tensor_copy(input, input_cpy);
            } else {
                // wait for the split backend to finish using the input before overwriting it
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }

                // when offloading MoE weights, we can reduce the amount of data copied by copying only the experts that are used
                ggml_tensor * node = split->graph.nodes[0];
                if (split->graph.n_nodes > 0 &&
                    ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    ggml_backend_buffer_is_host(input->buffer) && (
                    (node->src[0] == input_cpy && node->op == GGML_OP_MUL_MAT_ID)
                    //|| (node->src[1] == input_cpy && node->op == GGML_OP_ADD_ID) /* GGML_OP_ADD_ID weights are small and not worth splitting */
                    )) {

                    const int64_t n_expert   = node->op == GGML_OP_MUL_MAT_ID ? input->ne[2] : input->ne[1];
                    const size_t expert_size = node->op == GGML_OP_MUL_MAT_ID ? input->nb[2] : input->nb[1];

                    ggml_backend_synchronize(input_backend);

                    // get the ids
                    ggml_tensor * ids_tensor = node->src[2];
                    ggml_backend_t ids_backend = split_backend;

                    if (ggml_nelements(ids_tensor) == 0) {
                        continue;
                    }

                    // if the ids tensor is also an input of the split, it may not have been copied yet to the split backend
                    // in that case, we use the original ids tensor
                    for (int i = input_id + 1; i < split->n_inputs; i++) {
                        if (ids_tensor == tensor_copy(split->inputs[i], split_backend_id, sched->cur_copy)) {
                            ids_tensor = split->inputs[i];
                            ids_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[i]);
                            break;
                        }
                    }

                    if (ids_tensor != prev_ids_tensor) {
                        ids.resize(ggml_nbytes(ids_tensor) / sizeof(int32_t));
                        ggml_backend_tensor_get_async(ids_backend, ids_tensor, ids.data(), 0, ggml_nbytes(ids_tensor));
                        ggml_backend_synchronize(ids_backend);

                        // find the used experts
                        used_ids.clear();
                        used_ids.resize(ggml_bitset_size(n_expert));
                        for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
                            for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
                                int32_t id = ids[i1 * ids_tensor->nb[1]/sizeof(int32_t) + i0 * ids_tensor->nb[0]/sizeof(int32_t)];
                                GGML_ASSERT(id >= 0 && id < n_expert);
                                ggml_bitset_set(used_ids.data(), id);
                            }
                        }

                        prev_ids_tensor = ids_tensor;
                    }

                    // prefill read-ahead: learn the stream order, queue the next weights while this one is copied
                    ggml_backend_sched_expert_cache_ra_begin(sched->expert_cache, split_backend, input, ids_tensor->ne[1]);

                    // group consecutive experts and copy them together
                    auto copy_experts = [&](int32_t first_id, int32_t last_id) {
                        const size_t expert_offset = first_id * expert_size;
                        const size_t expert_size_copy =  (last_id - first_id + 1) * expert_size;
                        const size_t padding = std::min<size_t>(expert_size, 512);
                        const size_t padding_end = last_id < n_expert - 1 ? padding : 0;

                        if (ggml_backend_sched_expert_cache_copy_resident(sched, input, input_cpy, split_backend, first_id, last_id, expert_size, padding_end)) {
                            return;
                        }
                        int src_fd = -1;
                        uint64_t src_off = 0;
                        if (ggml_backend_sched_expert_cache_source(sched->expert_cache, input, &src_fd, &src_off) &&
                            ggml_backend_sched_expert_cache_stream_range(sched->expert_cache, split_backend, input_cpy, expert_offset,
                                src_fd, src_off + expert_offset, expert_size_copy + padding_end, input)) {
                            return;
                        }
                        ggml_backend_tensor_set_async(split_backend,
                            input_cpy,
                            (const uint8_t *)input->data + expert_offset, expert_offset,
                            // copy a bit extra at the to ensure there are no NaNs in the padding of the last expert
                            // this is necessary for MMQ in the CUDA backend
                            expert_size_copy + padding_end);
                    };

                    int id = 0;
                    while (!ggml_bitset_get(used_ids.data(), id)) {
                        id++;
                    }
                    int32_t first_id = id;
                    int32_t last_id = first_id;

                    for (++id; id < n_expert; ++id) {
                        if (!ggml_bitset_get(used_ids.data(), id)) {
                            continue;
                        }

                        if (id == last_id + 1) {
                            last_id = id;
                            continue;
                        }

                        copy_experts(first_id, last_id);

                        first_id = id;
                        last_id = id;
                    }
                    copy_experts(first_id, last_id);
                } else {
                    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
                    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
                    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                        ggml_backend_synchronize(input_backend);
                        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                        } else {
                            ggml_backend_synchronize(split_backend);
                        }
                        ggml_backend_tensor_copy(input, input_cpy);
                    }
                }
            }
        }

        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                ggml_backend_synchronize(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        prev_backend_id = split_backend_id;
    }

    return GGML_STATUS_SUCCESS;
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_copies      = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->debug_graph_size = 0;
    sched->debug_prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;
    sched->expert_cache = nullptr;

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_set_expert_cache(ggml_backend_sched_t sched, const struct ggml_backend_sched_expert_cache_params * params) {
    GGML_ASSERT(sched);
    if (sched->expert_cache) {
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }
        ggml_backend_sched_expert_cache_free_buffers(sched->expert_cache);
        delete sched->expert_cache;
        sched->expert_cache = nullptr;
    }
    if (params == NULL || params->capacity_bytes == 0) {
        return;
    }
    GGML_ASSERT(sched->n_copies == 1 && "expert cache does not support pipeline parallel copies");
    GGML_ASSERT(sched->n_backends > 1 && "expert cache requires a device backend in addition to the CPU");
    sched->expert_cache = new ggml_backend_sched_expert_cache();
    sched->expert_cache->params = *params;
    memset(&sched->expert_cache->stats, 0, sizeof(sched->expert_cache->stats));
    sched->expert_cache->layout_dirty = true;
    if (const char * env = getenv("SVRAM_SCORE_DECAY")) {
        sched->expert_cache->score_decay = (float) atof(env);
    }
    if (const char * env = getenv("SVRAM_PROMOTE_PER_STEP")) {
        sched->expert_cache->max_promote = std::max(0, atoi(env));
    }
    const char * env_zc = getenv("SVRAM_ZEROCOPY");
    sched->expert_cache->zero_copy = params->zero_copy != 0 || (env_zc != nullptr && atoi(env_zc) != 0);
    if (params->scheduler != GGML_SCHED_EXPERT_SCHEDULER_OFF) {
        sched->expert_cache->scheduler = params->scheduler;
    } else if (const char * env_sched = getenv("SVRAM_SCHEDULER")) {
        sched->expert_cache->scheduler = (atoi(env_sched) != 0 || strcmp(env_sched, "ass") == 0)
            ? GGML_SCHED_EXPERT_SCHEDULER_ASS : GGML_SCHED_EXPERT_SCHEDULER_OFF;
    }
    // explicit parameters win, the SVRAM_* environment variables are the fallback
    const char * trace_path = params->trace_path != nullptr && params->trace_path[0] != '\0' ? params->trace_path : getenv("SVRAM_TRACE");
    if (trace_path != nullptr && trace_path[0] != '\0') {
        sched->expert_cache->trace = fopen(trace_path, "w");
        if (sched->expert_cache->trace == nullptr) {
            GGML_LOG_WARN("%s: expert cache: cannot open trace file %s\n", __func__, trace_path);
        }
    }
#if defined(__linux__)
    const char * env_direct = getenv("SVRAM_DIRECT_IO");
    sched->expert_cache->direct_io = params->direct_io != 0 || (env_direct != nullptr && atoi(env_direct) != 0);
    if (params->io_threads > 0) {
        sched->expert_cache->io_threads = params->io_threads;
    } else if (const char * env = getenv("SVRAM_IO_THREADS")) {
        sched->expert_cache->io_threads = std::max(1, atoi(env));
    }
    if (params->staging_bytes > 0) {
        sched->expert_cache->staging_bytes = params->staging_bytes;
    } else if (const char * env = getenv("SVRAM_STAGING_MIB")) {
        sched->expert_cache->staging_bytes = (size_t) std::max(1, atoi(env)) << 20;
    }
    if (const char * env = getenv("SVRAM_PREFILL_READAHEAD_MIB")) {
        sched->expert_cache->ra_budget = (size_t) std::max(0L, atol(env)) << 20;
    }
    if (const char * env = getenv("SVRAM_PREFILL_READAHEAD_MIN_TOKENS")) {
        sched->expert_cache->ra_min_tokens = std::max(1L, atol(env));
    }
    if (const char * env = getenv("SVRAM_IO_PIPELINE")) {
        sched->expert_cache->io_pipeline = atoi(env) != 0;
    }
    if (const char * env = getenv("SVRAM_IO_CHUNK_KIB")) {
        const long kib = std::max(0L, atol(env));
        sched->expert_cache->io_chunk_bytes = kib > 0 ? (((size_t) kib << 10) + 4095) & ~(size_t) 4095 : 0; // 4 KiB multiple (O_DIRECT)
    }
#endif
}

bool ggml_backend_sched_expert_cache_enabled(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->expert_cache != nullptr;
}

void ggml_backend_sched_get_expert_cache_stats(ggml_backend_sched_t sched, struct ggml_backend_sched_expert_cache_stats * stats) {
    GGML_ASSERT(sched && stats);
    if (sched->expert_cache) {
        *stats = sched->expert_cache->stats;
    } else {
        memset(stats, 0, sizeof(*stats));
    }
}

void ggml_backend_sched_reset_expert_cache_stats(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    if (sched->expert_cache) {
        std::lock_guard<std::mutex> lock(sched->expert_cache->ra_mtx); // the read-ahead thread updates ra_bytes_read
        struct ggml_backend_sched_expert_cache_stats & s = sched->expert_cache->stats;
        const uint64_t n_tensors = s.n_tensors, n_slots = s.n_slots_total, slot_bytes = s.slot_bytes_total;
        memset(&s, 0, sizeof(s));
        s.n_tensors = n_tensors;
        s.n_slots_total = n_slots;
        s.slot_bytes_total = slot_bytes;
    }
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
    }
    if (sched->expert_cache) {
        ggml_backend_sched_expert_cache_free_buffers(sched->expert_cache);
        delete sched->expert_cache;
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,       0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
