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

    "_conv2d": `def _conv2d(x, kernel, strides, pads):
    """A 2-D convolution of images [batch, height, width, channels] with a kernel
    [height, width, in, out], padded by pads = (top, bottom, left, right)."""
    x = F.pad(x.permute(0, 3, 1, 2), (pads[2], pads[3], pads[0], pads[1]))
    return F.conv2d(x, kernel.permute(3, 2, 0, 1), stride=strides).permute(0, 2, 3, 1)`,

    "_conv2d_transpose": `def _conv2d_transpose(x, kernel, strides, pads):
    """The transpose of _conv2d: the full transposed convolution of images [batch, height,
    width, channels] with a kernel [height, width, in, out], then cut or padded with zeros by
    pads = (top, bottom, left, right) to the size of the convolution's input."""
    y = F.conv_transpose2d(x.permute(0, 3, 1, 2), kernel.permute(3, 2, 0, 1), stride=strides)
    return F.pad(y, (pads[2], pads[3], pads[0], pads[1])).permute(0, 2, 3, 1)`,

    "_normalize": `def _normalize(x, scale, offset, axes, epsilon):
    """(x - mean) / sqrt(variance + epsilon) * scale + offset, the statistics over \`axes\`."""
    deviations = x - x.mean(dim=axes, keepdim=True)
    spread = torch.sqrt((deviations * deviations).mean(dim=axes, keepdim=True) + epsilon)
    return deviations / spread * scale + offset`,

    "_quantize": `def _quantize(x, scale, smallest, largest, dtype):
    """The integer codes of x: x / scale rounded half to even and saturated; NaN gives 0."""
    quotient = x / scale
    codes = torch.clamp(torch.round(quotient), smallest, largest)
    return torch.where(torch.isnan(quotient), torch.zeros_like(codes), codes).to(dtype)`
};
