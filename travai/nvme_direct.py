"""Phase 16 Windows direct reads and disk-backed FastOLMoE expert slots.

The reader and its CPU smoke test deliberately have no PyTorch dependency.
NO_BUFFERING bypasses Windows file data caching. Device firmware may cache data.
"""
from __future__ import annotations

import ctypes as ct
import gc
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from ctypes import wintypes as wt
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition
from time import perf_counter

ALIGNMENT = 4096
ROW_BYTES = 3_244_032
EXPERTS = 1024
PACKED_BYTES = EXPERTS * ROW_BYTES
PACKED = Path(r"C:\Users\kunho\TravAI_NVMe\olmoe_int4_packed.bin")
MIB = 1024**2
VRAM_LIMIT = 4_000_000_000
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_RANDOM_ACCESS = 0x10000000
FILE_SHARE_READ = 1
DIRECT_FLAGS = FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS
assert ROW_BYTES % ALIGNMENT == 0


@lru_cache(maxsize=1)
def _kernel():
    if os.name != "nt":
        raise RuntimeError("Windows direct I/O requires Windows")
    # A private WinDLL preserves GetLastError across ctypes and Python calls.
    k = ct.WinDLL("kernel32", use_last_error=True)
    ptr, handle, dword = ct.c_void_p, wt.HANDLE, wt.DWORD
    signatures = {
        "CreateFileW": (handle, wt.LPCWSTR, dword, dword, ptr, dword, dword, handle),
        "CloseHandle": (wt.BOOL, handle),
        "DeviceIoControl": (wt.BOOL, handle, dword, ptr, dword, ptr, dword, ptr, ptr),
        "SetFilePointerEx": (wt.BOOL, handle, ct.c_int64, ptr, dword),
        "ReadFile": (wt.BOOL, handle, ptr, dword, ptr, ptr),
        "WriteFile": (wt.BOOL, handle, ptr, dword, ptr, ptr),
        "VirtualAlloc": (ptr, ptr, ct.c_size_t, dword, dword),
        "VirtualFree": (wt.BOOL, ptr, ct.c_size_t, dword),
        "VirtualLock": (wt.BOOL, ptr, ct.c_size_t),
        "VirtualUnlock": (wt.BOOL, ptr, ct.c_size_t),
    }
    for name, (result, *args) in signatures.items():
        fn = getattr(k, name)
        fn.restype, fn.argtypes = result, args
    return k


def _check(ok):
    if not ok:
        raise ct.WinError(ct.get_last_error())


def _open(path, access=0x80000000, share=FILE_SHARE_READ, flags=DIRECT_FLAGS):
    h = _kernel().CreateFileW(str(path), access, share, None, 3, flags, None)  # OPEN_EXISTING
    _check(h != ct.c_void_p(-1).value)
    return h


def verify_nvme_volume(path, require_nvme=True):
    """Query the resolved volume's STORAGE_DEVICE_NUMBER and STORAGE_DEVICE_DESCRIPTOR."""
    k = _kernel()
    drive = Path(path).resolve().drive.upper()
    if len(drive) != 2 or drive[1] != ":":
        raise RuntimeError(f"Expected a local drive letter for {path}")
    h = _open("\\\\.\\" + drive, access=0, share=3, flags=0)
    try:
        data = ct.create_string_buffer(4096)
        n = wt.DWORD()
        _check(k.DeviceIoControl(h, 0x2D1080, None, 0, data, len(data), ct.byref(n), None))
        if n.value < 12:
            raise RuntimeError(f"Short device number response on {drive}")
        number = struct.unpack_from("<I", data, 4)[0]
        query = ct.create_string_buffer(12)  # StorageDeviceProperty, PropertyStandardQuery
        _check(k.DeviceIoControl(h, 0x2D1400, query, len(query), data, len(data), ct.byref(n), None))
        if n.value < 36:
            raise RuntimeError(f"Short storage descriptor on {drive}")
        product, bus = struct.unpack_from("<I8xI", data, 16)
        name = data.raw[product:n.value].split(b"\0", 1)[0].decode("ascii", "replace").strip() if product else ""
        bus_type = {17: "NVMe", 11: "SATA", 7: "USB", 8: "RAID", 10: "SAS"}.get(bus, f"BusType{bus}")
        if require_nvme and bus_type != "NVMe":
            raise RuntimeError(f"{drive} disk {number} ({name}) is {bus_type}, expected NVMe")
        return dict(drive=drive, disk_number=number, friendly_name=name, bus_type=bus_type)
    finally:
        _check(k.CloseHandle(h))


class WinDirectNVMeReader:
    """Lease independent synchronous file cursors. close() drains in-flight reads."""

    def __init__(self, path, qd=8):
        if qd not in (1, 2, 4, 8):
            raise ValueError("QD must be 1, 2, 4 or 8")
        self.path, self.qd = Path(path).resolve(), qd
        self._k = _kernel()
        self._condition = Condition()
        self._closed = False
        self._busy = 0
        self._free = []
        try:
            for _ in range(qd):
                self._free.append(_open(self.path))
            self.size = self.path.stat().st_size
        except BaseException:
            self.close()
            raise

    def read_into(self, offset, buffer):
        """Read exactly one aligned range into a pinned CPU tensor or ctypes array."""
        if isinstance(buffer, ct.Array):
            if buffer._type_ not in (ct.c_char, ct.c_byte, ct.c_ubyte):
                raise ValueError("Expected a ctypes byte array")
            address, size = ct.addressof(buffer), ct.sizeof(buffer)
        else:
            if buffer.device.type != "cpu" or not buffer.is_contiguous() or not buffer.is_pinned():
                raise ValueError("Expected a contiguous pinned CPU tensor")
            address, size = buffer.data_ptr(), buffer.numel() * buffer.element_size()
        if (not isinstance(offset, int) or offset < 0 or not 0 < size < 2**32
                or offset % ALIGNMENT or size % ALIGNMENT or address % ALIGNMENT):
            raise ValueError("Direct I/O requires aligned offset, size and destination")
        if offset + size > self.size:
            raise EOFError(f"Read beyond {self.path} at {offset} + {size}")
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._free)
            if self._closed:
                raise RuntimeError("Direct reader is closed")
            h = self._free.pop()
            self._busy += 1
        try:
            n = wt.DWORD()
            _check(self._k.SetFilePointerEx(h, offset, None, 0))
            _check(self._k.ReadFile(h, address, size, ct.byref(n), None))
            if n.value != size:
                raise EOFError(f"Short direct read at {offset}: {n.value}/{size}")
            return n.value
        finally:
            with self._condition:
                self._free.append(h)
                self._busy -= 1
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._busy == 0)
            while self._free:
                _check(self._k.CloseHandle(self._free.pop()))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@contextmanager
def _locked_pages(size):
    k = _kernel()
    address = k.VirtualAlloc(None, size, 0x3000, 4)  # reserve + commit, PAGE_READWRITE
    _check(address)
    try:
        _check(k.VirtualLock(address, size))
        try:
            yield (ct.c_ubyte * size).from_address(address)
        finally:
            _check(k.VirtualUnlock(address, size))
    finally:
        _check(k.VirtualFree(address, 0, 0x8000))


def direct_io_self_test(directory=PACKED.parent):
    """CPU-only direct write and concurrent direct reads, including failure paths."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    volume = verify_nvme_volume(directory)
    k = _kernel()
    size = 8 * ALIGNMENT
    expected = os.urandom(size)
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with _locked_pages(size) as buf:
            address = ct.addressof(buf)
            if address % ALIGNMENT:
                raise AssertionError("Unaligned VirtualAlloc")
            ct.memmove(address, expected, size)
            h = _open(path, access=0x40000000)  # GENERIC_WRITE
            try:
                n = wt.DWORD()
                _check(k.WriteFile(h, address, size, ct.byref(n), None))
                if n.value != size:
                    raise OSError("Short direct write")
            finally:
                _check(k.CloseHandle(h))
            ct.memset(address, 0, size)
            pages = [(ct.c_ubyte * ALIGNMENT).from_buffer(buf, i * ALIGNMENT) for i in range(8)]
            with WinDirectNVMeReader(path, 4) as reader, ThreadPoolExecutor(8) as workers:
                counts = workers.map(lambda i: reader.read_into(i * ALIGNMENT, pages[i]), reversed(range(8)))
                if sum(counts) != size:
                    raise AssertionError("Incomplete concurrent read")
                for off, error in ((1, ValueError), (size, EOFError)):
                    try:
                        reader.read_into(off, pages[0])
                    except error:
                        continue
                    raise AssertionError(f"Accepted invalid offset {off}")
            try:
                reader.read_into(0, pages[0])
            except RuntimeError:
                pass
            else:
                raise AssertionError("Accepted a read after close")
            diff = float(max(abs(a - b) for a, b in zip(expected, buf, strict=True)))
            if diff:
                raise AssertionError(f"Direct I/O max_diff={diff}")
            return dict(volume=volume, directory=str(directory), bytes=size, max_diff=diff)
    finally:
        path.unlink(missing_ok=True)


def aligned_pinned(rows):
    import torch

    size = rows * ROW_BYTES
    raw = torch.empty(size + ALIGNMENT - 1, dtype=torch.uint8, device="cpu", pin_memory=True)
    aligned = raw.narrow(0, -raw.data_ptr() % ALIGNMENT, size).view(rows, ROW_BYTES)
    if aligned.data_ptr() % ALIGNMENT or not aligned.is_pinned():
        raise RuntimeError("Unable to allocate aligned pinned staging memory")
    return aligned


def prepare_packed(bf16, device, path=PACKED):
    """Consume the extracted Phase 12 store, even on reuse or failure.

    Int4ExpertStore packs gate_up_q, down_q, gate_up_s, down_s in that order.
    The original model proxies may retain the empty BF16 store object.
    """
    from .int4_expert_store import Int4ExpertStore

    path = Path(path)
    int4 = None
    try:
        verify_nvme_volume(path)
        if path.exists():
            if path.stat().st_size != PACKED_BYTES:
                raise RuntimeError(f"Invalid packed checkpoint size at {path}")
            # Reject a stale checkpoint or a different field order before
            # comparing two implementations that would share the same error.
            import torch
            int4 = Int4ExpertStore(bf16.hidden, bf16.intermediate)
            keys = (0, EXPERTS // 2, EXPERTS - 1)
            int4.add_rows(torch.stack([bf16.rows[i] for i in keys]).to(device))
            row = aligned_pinned(1)[0]
            with WinDirectNVMeReader(path, 1) as reader:
                for key, expected in zip(keys, int4.rows, strict=True):
                    reader.read_into(key * ROW_BYTES, row)
                    if not torch.equal(row, expected):
                        raise RuntimeError(f"INT4 checkpoint mismatch at expert {key} in {path}")
            del row, expected
            return False
        int4 = Int4ExpertStore.from_bf16(bf16, device)
        bf16.close()
        if (int4.count, int4.row_bytes) != (EXPERTS, ROW_BYTES):
            raise RuntimeError("Unexpected OLMoE INT4 geometry")
        int4.pack_nvme(path, direct=True)
        if int4.rows or path.stat().st_size != PACKED_BYTES:
            raise RuntimeError("Incomplete INT4 packing")
        return True
    finally:
        bf16.close()
        if int4 is not None:
            int4.close()
        del int4, bf16
        gc.collect()


class _DiskPool:
    """One CUDA stream, one inference owner, up to eight transient host rows.

    A layer's routes have already reached the CPU when _load starts. Finish
    each DMA batch before reusing its source so read wall time is exposed
    stall, independent of both queued GPU work and individual worker times.
    """

    def __init__(self, path, device, capacity, cache, qd):
        import torch
        from .fast_olmoe import _combine, _project
        from .int4_expert_store import Int4ExpertStore

        self.device = torch.device(device)
        if self.device.type != "cuda" or qd not in (4, 8):
            raise ValueError("Expected CUDA and QD 4 or 8")
        self.volume = verify_nvme_volume(path)
        self.store = Int4ExpertStore(2048, 1024, 64)  # Geometry only, never a RAM checkpoint.
        self.store.count = EXPERTS
        if self.store.row_bytes != ROW_BYTES:
            raise RuntimeError("Phase 12B row layout changed")
        self.capacity, self.cache, self.qd = capacity, cache, qd
        self._torch = torch
        self._project, self._combine = _project, _combine
        self.trace = None
        self.stream = torch.cuda.current_stream(self.device)
        self._resources = ExitStack()
        self._compute_start = None
        self._spans = []
        self._ready = False
        self._failed = False
        self._reset()
        try:
            self.reader = self._resources.enter_context(WinDirectNVMeReader(path, qd))
            if self.reader.size != PACKED_BYTES:
                raise ValueError("Expected exactly 1024 INT4 experts")
            self.workers = self._resources.enter_context(ThreadPoolExecutor(qd, thread_name_prefix="nvme"))
            self.host = aligned_pinned(8)
            self.slots = torch.empty((capacity, ROW_BYTES), dtype=torch.uint8, device=self.device)
        except BaseException:
            self._resources.close()
            raise

    def _reset(self):
        self.physical_nvme_bytes_read = 0
        self.nvme_read_ms = self.h2d_ms = self.gpu_compute_ms = 0.0

    def _event(self):
        event = self._torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def _start_compute(self, *args):
        if not self._ready or self._failed:
            raise RuntimeError("Start a healthy disk pool session before inference")
        self._check_stream()
        self._compute_start = self._event()

    def _check_stream(self):
        if self._torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Use the pool's original CUDA stream")

    def _end_compute(self, *args):
        self._spans.append((self._compute_start, self._event()))
        self._compute_start = None

    def _load(self, keys, slots):
        if not keys:
            return
        # SlotCache has already committed destinations. A failed batch must
        # invalidate the whole session before another demand can hit a slot.
        try:
            self._transfer(keys, slots)
        except BaseException:
            self._failed = True
            raise

    def _transfer(self, keys, slots):
        timed = self._compute_start is not None
        if timed:
            self._end_compute()
        for start in range(0, len(keys), len(self.host)):
            batch = keys[start:start + len(self.host)]
            host = self.host[:len(batch)]
            offsets = [key * ROW_BYTES for key in batch]
            before = perf_counter()
            if len(batch) == 1:
                count = self.reader.read_into(offsets[0], host[0])
            else:
                count = sum(self.workers.map(self.reader.read_into, offsets, host))
            self.nvme_read_ms += (perf_counter() - before) * 1000
            self.physical_nvme_bytes_read += count
            begin = self._event()
            for i, target in enumerate(slots[start:start + len(batch)]):
                self.slots[target].copy_(host[i], non_blocking=True)
            end = self._event()
            end.synchronize()
            self.h2d_ms += begin.elapsed_time(end)
        if timed:
            self._start_compute()

    def begin_session(self, domain, history=(), warm_limit=32):
        """Return preload costs separately. No warm reads enter demand metrics."""
        if self._failed or self.slots is None:
            raise RuntimeError("Recreate the failed or closed disk pool")
        self._check_stream()
        self._ready = False
        self.flush()
        self._reset()
        start = perf_counter()
        if self.cache is None:
            keys = dest = range(self.capacity)
        else:
            keys, dest = self.cache.begin_session(domain, history, warm_limit)
        self._load(keys, dest)
        self.flush()
        preload = dict(loads=len(keys), elapsed_ms=(perf_counter() - start) * 1000,
                       physical_nvme_bytes_read=self.physical_nvme_bytes_read,
                       nvme_read_ms=self.nvme_read_ms, h2d_ms=self.h2d_ms)
        self._reset()
        self._ready = True
        return preload

    def forward(self, layer, hidden_states, top_k_index, top_k_weights):
        """Phase 14A routing, low-nibble unpack and ordered BF16 accumulation."""
        from .fast_olmoe import ExpertPool

        if not self._ready or self._failed:
            raise RuntimeError("Start a healthy disk pool session before inference")
        x = hidden_states.reshape(-1, self.store.hidden)
        ids, order = top_k_index.reshape(len(x), -1).sort(dim=-1)
        weights = top_k_weights.reshape_as(ids).gather(1, order)
        offset = layer * self.store.experts
        if self.trace is not None:
            self.trace.update(offset + e for e in set(ids.flatten().tolist()))
        rows, routes = ExpertPool._resolve(self, offset, ids)
        if routes is None:
            inputs = x[:, None, :].expand(-1, ids.size(1), -1).reshape(len(rows), 1, -1)
        else:
            inputs = x.expand(len(rows), -1, -1)
        # Bound prefill scratch. Never expand all 64 experts simultaneously.
        if len(rows) <= 8:
            y = self._project(rows, inputs, self.store.intermediate)
        else:
            y = self._torch.cat([self._project(r, a, self.store.intermediate)
                                 for r, a in zip(rows.split(8), inputs.split(8), strict=True)])
        if routes is None:
            y = y.view(*ids.shape, -1)
        else:
            y = y.transpose(0, 1).gather(1, routes[..., None].expand(-1, -1, x.size(1)))
        return self._combine(y, weights).view_as(hidden_states)

    @contextmanager
    def bind(self, model):
        """Install the same fused and legacy adapters as FastOLMoE, then restore."""
        from .fast_olmoe import _Experts, _LegacyBlock

        cfg = model.config
        if (len(model.model.layers), cfg.num_experts, cfg.num_experts_per_tok,
                cfg.hidden_size, cfg.intermediate_size, cfg.hidden_act) != (16, 64, 8, 2048, 1024, "silu"):
            raise ValueError("Incompatible OLMoE model")
        with self._torch.inference_mode(), ExitStack() as stack:
            for i, layer in enumerate(model.model.layers):
                mlp = layer.mlp
                if mlp.layout == "fused":
                    parent, attr, replacement = mlp.block, "experts", _Experts(self, i)
                elif mlp.layout == "module_list":
                    parent, attr = layer, "mlp"
                    replacement = _LegacyBlock(self, i, mlp.gate, cfg)
                else:
                    raise ValueError("Extract the OLMoE experts first")
                stack.callback(setattr, parent, attr, getattr(parent, attr))
                setattr(parent, attr, replacement.eval())
            stack.callback(model.register_forward_pre_hook(self._start_compute).remove)
            stack.callback(model.register_forward_hook(self._end_compute).remove)
            yield model

    def flush(self):
        self.stream.synchronize()
        self.gpu_compute_ms += sum(a.elapsed_time(b) for a, b in self._spans)
        self._spans.clear()

    def reset_reference_timing(self):
        """Exclude the completed S1 trace pass while retaining resident slots."""
        if self.cache is not None or not self._ready:
            raise RuntimeError("Only a preloaded resident control can discard its S1 pass")
        self.flush()
        self._reset()

    def metrics(self):
        self.flush()
        hits = self.cache.hits if self.cache is not None else None
        misses = self.cache.misses if self.cache is not None else 0
        if self.physical_nvme_bytes_read != misses * ROW_BYTES or self.store.rows:
            raise RuntimeError("Demand bytes disagree with misses or RAM expert rows retained")
        cuda = self._torch.cuda
        peak = cuda.max_memory_allocated(self.device)
        reserved = cuda.max_memory_reserved(self.device)
        if self.cache is not None and max(peak, reserved) > VRAM_LIMIT:
            raise RuntimeError("Tiered run exceeded the 4.0 GB PyTorch memory budget")
        return dict(physical_nvme_bytes_read=self.physical_nvme_bytes_read,
                    nvme_read_ms=self.nvme_read_ms, h2d_ms=self.h2d_ms,
                    gpu_compute_ms=self.gpu_compute_ms, hits=hits, misses=misses,
                    hit_rate=1.0 if hits is None else hits / max(1, hits + misses),
                    peak_vram_mb=peak / MIB, peak_reserved_mib=reserved / MIB)

    def close(self):
        self._ready = False
        try:
            self.flush()
        finally:
            self._resources.close()
            self.host = self.slots = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class DirectNVMeExpertPool(_DiskPool):
    """Strict SSD tier with bounded GPU slots and O(1) demand eviction."""

    def __init__(self, path=PACKED, device="cuda", *, capacity=256, policy="lru", qd=8):
        if not 64 <= capacity <= 320:
            raise ValueError("A whole layer must fit and the cache cannot exceed 320 slots")
        from .fast_olmoe import SlotCache

        super().__init__(path, device, capacity, SlotCache(capacity, policy), qd)


class AllVRAMReference(_DiskPool):
    """Experimental 1024-slot control only. Preload from disk without a RAM copy."""

    def __init__(self, path=PACKED, device="cuda", *, qd=8):
        super().__init__(path, device, EXPERTS, None, qd)
