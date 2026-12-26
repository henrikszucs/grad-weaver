// The helper functions of a generated module, in Python: the ops that take more than one
// PyTorch call to do what they do in GradWeaver. A module holds the ones it uses.

export const HELPERS = {
    "_gather": `def _gather(table, indices):
    """Rows of \`table\` picked by \`indices\`; an index that names no row gives a row of zeros."""
    rows = table.shape[0]
    known = (indices >= 0) & (indices < rows)
    picked = table[indices.clamp(0, max(rows - 1, 0)).long()]
    known = known.reshape(known.shape + (1,) * (table.dim() - 1))
    return torch.where(known, picked, torch.zeros((), dtype=table.dtype, device=table.device))`,

    "_index_select": `def _index_select(x, indices, dim):
    """Slices of \`x\` along \`dim\` picked by \`indices\`; an index that names no slice gives zeros."""
    size = x.shape[dim]
    known = (indices >= 0) & (indices < size)
    shape = [1] * x.dim()
    shape[dim] = indices.shape[0]
    if size == 0:
        return torch.zeros(x.shape[:dim] + indices.shape + x.shape[dim + 1:], dtype=x.dtype, device=x.device)
    picked = torch.index_select(x, dim, indices.clamp(0, size - 1).long())
    return torch.where(known.reshape(shape), picked, torch.zeros((), dtype=x.dtype, device=x.device))`,

    "_take_along": `def _take_along(x, indices, dim):
    """x's elements along \`dim\` at \`indices\`, of x's shape but along \`dim\`; an index that names no position gives zeros."""
    size = x.shape[dim]
    if size == 0:
        return torch.zeros(indices.shape, dtype=x.dtype, device=x.device)
    known = (indices >= 0) & (indices < size)
    picked = torch.gather(x, dim, indices.clamp(0, size - 1).long())
    return torch.where(known, picked, torch.zeros((), dtype=x.dtype, device=x.device))`,

    "_add_along": `def _add_along(values, indices, dim, size):
    """\`size\` positions along \`dim\`, each the sum of the values whose index names it; an index that names no position adds nothing."""
    shape = list(values.shape)
    shape[dim] = size
    result = torch.zeros(shape, dtype=values.dtype, device=values.device)
    if size == 0:
        return result
    known = (indices >= 0) & (indices < size)
    kept = torch.where(known, values, torch.zeros((), dtype=values.dtype, device=values.device))
    return result.scatter_add_(dim, indices.clamp(0, size - 1).long(), kept)`,

    "_index_max": `def _index_max(values, indices, dim, size):
    """\`size\` slices along \`dim\`, each element the largest of those of the slices of values whose index names it (NaN if one is), the dtype's smallest where none does; an index that names no slice adds nothing."""
    dtype = values.dtype
    lowest = float("-inf") if dtype.is_floating_point else (0 if dtype == torch.bool else torch.iinfo(dtype).min)
    # scatter_reduce_ takes no unsigned integers of 16 or 32 bits and no float8: those are taken wider, where their largest is the same.
    wide = {torch.uint16: torch.int32, torch.uint32: torch.int64, torch.float8_e4m3fn: torch.float32, torch.float8_e5m2: torch.float32}.get(dtype, dtype)
    shape = list(values.shape)
    shape[dim] = size
    result = torch.full(shape, lowest, dtype=wide, device=values.device)
    if size == 0 or values.shape[dim] == 0:
        return result.to(dtype)
    view = [1] * values.dim()
    view[dim] = -1
    known = ((indices >= 0) & (indices < size)).reshape(view)
    kept = torch.where(known, values.to(wide), torch.full((), lowest, dtype=wide, device=values.device))
    places = indices.clamp(0, size - 1).long().reshape(view).expand(values.shape)
    return result.scatter_reduce_(dim, places, kept, "amax", include_self=False).to(dtype)`,

    "_cumulative_sum": `def _cumulative_sum(x, dim, exclusive, reverse, dtype):
    """Running sums along \`dim\`, from the end if \`reverse\`; \`exclusive\` leaves each element out."""
    if reverse:
        x = x.flip(dim)
    sums = torch.cumsum(x, dim, dtype=dtype)
    if exclusive and sums.shape[dim] > 0:
        sums = torch.cat([torch.zeros_like(sums.narrow(dim, 0, 1)), sums.narrow(dim, 0, sums.shape[dim] - 1)], dim)
    return sums.flip(dim) if reverse else sums`,

    "_conv2d": `def _conv2d(x, kernel, strides, pads, dilations, groups):
    """A 2-D convolution of images [batch, height, width, channels] with a kernel
    [height, width, in / groups, out], padded by pads = (top, bottom, left, right)."""
    x = F.pad(x.permute(0, 3, 1, 2), (pads[2], pads[3], pads[0], pads[1]))
    return F.conv2d(x, kernel.permute(3, 2, 0, 1), stride=strides, dilation=dilations, groups=groups).permute(0, 2, 3, 1)`,

    "_conv2d_transpose": `def _conv2d_transpose(x, kernel, strides, pads, dilations, groups):
    """The transpose of _conv2d: the full transposed convolution of images [batch, height,
    width, channels] with a kernel [height, width, in / groups, out], then cut or padded with
    zeros by pads = (top, bottom, left, right) to the size of the convolution's input."""
    y = F.conv_transpose2d(x.permute(0, 3, 1, 2), kernel.permute(3, 2, 0, 1), stride=strides, dilation=dilations, groups=groups)
    return F.pad(y, (pads[2], pads[3], pads[0], pads[1])).permute(0, 2, 3, 1)`,

    "_conv3d": `def _conv3d(x, kernel, strides, pads, dilations, groups):
    """A 3-D convolution of volumes [batch, depth, height, width, channels] with a kernel
    [depth, height, width, in / groups, out], padded by pads = (front, back, top, bottom, left, right)."""
    x = F.pad(x.permute(0, 4, 1, 2, 3), (pads[4], pads[5], pads[2], pads[3], pads[0], pads[1]))
    return F.conv3d(x, kernel.permute(4, 3, 0, 1, 2), stride=strides, dilation=dilations, groups=groups).permute(0, 2, 3, 4, 1)`,

    "_conv3d_transpose": `def _conv3d_transpose(x, kernel, strides, pads, dilations, groups):
    """The transpose of _conv3d: the full transposed convolution, then cut or padded with zeros
    by pads = (front, back, top, bottom, left, right) to the size of the convolution's input."""
    y = F.conv_transpose3d(x.permute(0, 4, 1, 2, 3), kernel.permute(4, 3, 0, 1, 2), stride=strides, dilation=dilations, groups=groups)
    return F.pad(y, (pads[4], pads[5], pads[2], pads[3], pads[0], pads[1])).permute(0, 2, 3, 4, 1)`,

    "_resample": `def _resample(x, dim, indices, weights):
    """x resampled along \`dim\`: position r of the result is the sum over t of weights[r, t]
    times x's position indices[r, t] (slots of weight 0 fill a row out)."""
    picked = torch.index_select(x, dim, indices.reshape(-1)).unflatten(dim, tuple(indices.shape))
    shape = [1] * picked.dim()
    shape[dim], shape[dim + 1] = indices.shape
    return (picked * weights.reshape(shape)).sum(dim + 1, dtype=x.dtype)`,

    "_pool_windows": `def _pool_windows(x, window, strides, pads, fill):
    """The windows of x [batch, ...sizes, channels], as [batch, ...out, channels, ...window]: x
    padded by pads (before and after each spatial axis) with \`fill\`, then unfolded."""
    for axis, (size, stride) in enumerate(zip(window, strides)):
        blocks = [torch.full(x.shape[:axis + 1] + (count,) + x.shape[axis + 2:], fill, dtype=x.dtype, device=x.device) for count in pads[2 * axis:2 * axis + 2]]
        x = torch.cat([blocks[0], x, blocks[1]], axis + 1).unfold(axis + 1, size, stride)
    return x`,

    "_max_pool": `def _max_pool(x, window, strides, pads, fill):
    """The largest value of each window (NaN if it holds one), the padding holding the lowest
    value of x's dtype; of bools, "any"."""
    windows = _pool_windows(x, window, strides, pads, fill)
    dims = tuple(range(-len(window), 0))
    return windows.any(dim=dims) if x.dtype == torch.bool else windows.amax(dim=dims)`,

    "_avg_pool": `def _avg_pool(x, window, strides, pads, counts=None):
    """The mean of each window over its positions inside x (the padding is not counted), or the
    sum divided by \`counts\`, where given (count_include_pad's)."""
    dims = tuple(range(-len(window), 0))
    sums = _pool_windows(x, window, strides, pads, 0).sum(dim=dims)
    if counts is not None:
        return sums / counts
    return sums / _pool_windows(torch.ones_like(x[..., :1]), window, strides, pads, 0).sum(dim=dims)`,

    "_normalize": `def _normalize(x, scale, offset, axes, epsilon):
    """(x - mean) / sqrt(variance + epsilon) * scale + offset, the statistics over \`axes\`."""
    deviations = x - x.mean(dim=axes, keepdim=True)
    spread = torch.sqrt((deviations * deviations).mean(dim=axes, keepdim=True) + epsilon)
    return deviations / spread * scale + offset`,

    "_sign": `def _sign(x):
    """-1, 0 or 1, as Math.sign: -0 and NaN stay as they are, where torch.sign gives 0."""
    return torch.where((x == 0) | torch.isnan(x), x, torch.sign(x))`,

    "_remainder": `def _remainder(a, b):
    """The floored remainder of integers, 0 by 0 and by -1 (where torch.remainder fails)."""
    whole = (b == 0) | (b == -1) if b.is_signed() else b == 0
    return torch.where(whole, torch.zeros_like(a), torch.remainder(a, torch.where(whole, torch.ones_like(b), b)))`,

    "_quantize": `def _quantize(x, scale, smallest, largest, dtype):
    """The integer codes of x: x / scale rounded half to even and saturated; NaN gives 0."""
    quotient = x / scale
    codes = torch.clamp(torch.round(quotient), smallest, largest)
    return torch.where(torch.isnan(quotient), torch.zeros_like(codes), codes).to(dtype)`
};
