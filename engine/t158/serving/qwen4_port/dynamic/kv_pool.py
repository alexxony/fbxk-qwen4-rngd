"""Single-threaded host KV reservations. The caller owns the backing arrays."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, eq=False)
class Lease:
    """Identity handle: even identical coordinates issued by another pool are distinct."""

    row: int
    base: int  # DUMMY; tokens occupy base + 1 through base + tokens
    tokens: int
    generation: int


class KVPool:
    """First-fit contiguous reservations, with a separate DUMMY/scratch pair per padding row."""

    def __init__(self, total_tokens: int, slots: int = 4, max_context: int = 98304):
        for name, value in (("total_tokens", total_tokens), ("slots", slots), ("max_context", max_context)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.total_tokens = self.free_tokens = total_tokens
        self.slots = slots
        self.max_context = max_context
        self._arena_end = total_tokens + slots  # one extra DUMMY per possible live row
        self.physical_size = self._arena_end + 2 * slots
        self._rows: list[Lease | None] = [None] * slots
        self._live: list[Lease] = []  # base order; gaps merge implicitly when a lease leaves
        self._generation = 0

    def lease(self, row: int) -> Lease | None:
        if type(row) is not int or not 0 <= row < self.slots:
            raise ValueError(f"invalid KV row: {row}")
        return self._rows[row]

    def _fit(self, tokens: int) -> tuple[int, int] | None:
        if type(tokens) is not int or not 1 <= tokens <= min(self.total_tokens, self.max_context):
            raise ValueError(f"invalid KV token count: {tokens}")
        if tokens > self.free_tokens or len(self._live) == self.slots:
            return None
        base = 0
        for i, live in enumerate(self._live):
            if base + tokens < live.base:
                return i, base
            base = live.base + live.tokens + 1
        if base + tokens < self._arena_end:
            return len(self._live), base
        return None

    def can_fit(self, tokens: int) -> bool:
        return self._fit(tokens) is not None

    def reserve(self, row: int, tokens: int) -> Lease:
        if self.lease(row) is not None:
            raise RuntimeError(f"KV row {row} already reserved")
        fit = self._fit(tokens)
        if fit is None:
            raise BufferError(f"no contiguous KV reservation for {tokens} tokens")
        i, base = fit
        self._generation += 1
        lease = Lease(row, base, tokens, self._generation)
        self._live.insert(i, lease)
        self._rows[row] = lease
        self.free_tokens -= tokens
        return lease

    def _check(self, lease: Lease) -> None:
        if not isinstance(lease, Lease) or self.lease(lease.row) is not lease:
            raise RuntimeError("stale or foreign KV lease")

    def release(self, lease: Lease) -> None:
        self._check(lease)
        self._live.remove(lease)
        self._rows[lease.row] = None
        self.free_tokens += lease.tokens

    def _active(self, row: int) -> Lease:
        lease = self.lease(row)
        if lease is None:
            raise RuntimeError(f"active KV row {row} has no reservation")
        return lease

    def base(self, row: int, active: bool = True) -> int:
        if active:
            return self._active(row).base
        self.lease(row)  # validate even an empty padding row
        return self._arena_end + 2 * row

    def address(self, row: int, pos: int, active: bool = True) -> int:
        if not active:
            # A released row's frozen position no longer identifies writable storage.
            return self.base(row, active=False) + 1
        lease = self._active(row)
        if type(pos) is not int or not 0 <= pos < lease.tokens:
            raise ValueError(f"position {pos} outside KV row {row} reservation")
        return lease.base + pos + 1

    def migrate(self, lease: Lease, dst, src, valid: int) -> None:
        """Copy staging DUMMY and valid tokens, never the rest of the reserved capacity."""
        self._check(lease)
        if type(valid) is not int or not 0 <= valid <= lease.tokens:
            raise ValueError(f"invalid KV migration length: {valid}")
        count = valid + 1
        end = lease.base + count
        if len(src) < count or len(dst) < end:
            raise ValueError("KV migration outside source or destination")
        dst[lease.base:end] = src[:count]
