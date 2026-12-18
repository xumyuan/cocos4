/****************************************************************************
 Copyright (c) 2019-2023 Xiamen Yaji Software Co., Ltd.

 http://www.cocos.com

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights to
 use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 of the Software, and to permit persons to whom the Software is furnished to do so,
 subject to the following conditions:

 The above copyright notice and this permission notice shall be included in
 all copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 THE SOFTWARE.
****************************************************************************/

#include "GLES3Std.h"

#include "GLES3Buffer.h"
#include "GLES3Commands.h"
#include "GLES3Device.h"
#include "profiler/Profiler.h"

namespace cc {
namespace gfx {

GLES3Buffer::GLES3Buffer() {
    _typedID = generateObjectID<decltype(this)>();
}

GLES3Buffer::~GLES3Buffer() {
    destroy();
}

void GLES3Buffer::doInit(const BufferInfo & /*info*/) {
    _gpuBuffer = ccnew GLES3GPUBuffer;
    _gpuBuffer->usage = _usage;
    _gpuBuffer->memUsage = _memUsage;
    _gpuBuffer->size = _size;
    _gpuBuffer->stride = _stride;
    _gpuBuffer->count = _count;

    _gpuBuffer->gpuIndexedIndirect = hasFlag(_flags, BufferFlagBit::GPU_INDEXED_INDIRECT);
    if (hasFlag(_usage, BufferUsageBit::INDIRECT) && !_gpuBuffer->gpuIndexedIndirect) {
        _gpuBuffer->indirects.resize(_count);
    }

    cmdFuncGLES3CreateBuffer(GLES3Device::getInstance(), _gpuBuffer);
    GLES3Device::getInstance()->getMemoryStatus().bufferSize += _size;
    CC_PROFILE_MEMORY_INC(Buffer, _size);
}

void GLES3Buffer::doInit(const BufferViewInfo &info) {
    auto *buffer = static_cast<GLES3Buffer *>(info.buffer);
    _gpuBuffer = ccnew GLES3GPUBuffer;
    _gpuBuffer->usage = _usage;
    _gpuBuffer->memUsage = _memUsage;
    _gpuBuffer->size = _size;
    _gpuBuffer->stride = _stride;
    _gpuBuffer->count = _count;
    _gpuBuffer->glTarget = buffer->_gpuBuffer->glTarget;
    _gpuBuffer->glBuffer = buffer->_gpuBuffer->glBuffer;
    _gpuBuffer->gpuIndexedIndirect = buffer->_gpuBuffer->gpuIndexedIndirect;
    _gpuBuffer->glOffset = info.offset;
    _gpuBuffer->buffer = buffer->_gpuBuffer->buffer;
    _gpuBuffer->indirects = buffer->_gpuBuffer->indirects;
}

void GLES3Buffer::doDestroy() {
    if (_gpuBuffer) {
        if (!_isBufferView) {
            cmdFuncGLES3DestroyBuffer(GLES3Device::getInstance(), _gpuBuffer);
            GLES3Device::getInstance()->getMemoryStatus().bufferSize -= _size;
            CC_PROFILE_MEMORY_DEC(Buffer, _size);
        }
        delete _gpuBuffer;
        _gpuBuffer = nullptr;
    }
}

void GLES3Buffer::doResize(uint32_t size, uint32_t count) {
    GLES3Device::getInstance()->getMemoryStatus().bufferSize -= _size;
    CC_PROFILE_MEMORY_DEC(Buffer, _size);

    _gpuBuffer->size = size;
    _gpuBuffer->count = count;
    cmdFuncGLES3ResizeBuffer(GLES3Device::getInstance(), _gpuBuffer);

    GLES3Device::getInstance()->getMemoryStatus().bufferSize += size;
    CC_PROFILE_MEMORY_INC(Buffer, size);
}

void GLES3Buffer::update(const void *buffer, uint32_t size) {
    CC_PROFILE(GLES3BufferUpdate);
    cmdFuncGLES3UpdateBuffer(GLES3Device::getInstance(), _gpuBuffer, buffer, 0U, size);
}

void GLES3Buffer::readUint32(uint32_t offset, CounterCallback callback) {
    auto *device = GLES3Device::getInstance();
    GLuint staging = 0;
    GL_CHECK(glGenBuffers(1, &staging));
    GL_CHECK(glBindBuffer(GL_COPY_WRITE_BUFFER, staging));
    GL_CHECK(glBufferData(GL_COPY_WRITE_BUFFER, sizeof(uint32_t), nullptr, GL_STREAM_READ));
    GL_CHECK(glBindBuffer(GL_COPY_READ_BUFFER, _gpuBuffer->glBuffer));
    GL_CHECK(glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT));
    GL_CHECK(glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, offset, 0, sizeof(uint32_t)));
    GL_CHECK(glBindBuffer(GL_COPY_READ_BUFFER, 0));
    GL_CHECK(glBindBuffer(GL_COPY_WRITE_BUFFER, 0));
    GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();

    device->_pendingReads.emplace_back([staging, fence, callback = std::move(callback)](bool cancel) {
        const auto status = cancel || !fence ? GL_WAIT_FAILED : glClientWaitSync(fence, 0, 0);
        if (status == GL_TIMEOUT_EXPIRED) return false;
        uint32_t value = 0;
        bool success = false;
        if (status == GL_ALREADY_SIGNALED || status == GL_CONDITION_SATISFIED) {
            glBindBuffer(GL_COPY_READ_BUFFER, staging);
            const auto *bytes = glMapBufferRange(GL_COPY_READ_BUFFER, 0, sizeof(value), GL_MAP_READ_BIT);
            if (bytes) {
                memcpy(&value, bytes, sizeof(value));
                success = glUnmapBuffer(GL_COPY_READ_BUFFER) == GL_TRUE;
            }
            glBindBuffer(GL_COPY_READ_BUFFER, 0);
        }
        if (fence) glDeleteSync(fence);
        glDeleteBuffers(1, &staging);
        callback(success, value);
        return true;
    });
}

} // namespace gfx
} // namespace cc
