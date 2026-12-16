"""Joint proposal, validity, corner, pattern and colour supervision."""
import torch
from torch.nn import functional as F

from .reader import HEAT_H, HEAT_W, augment_illumination, lamp_features


def _targets(pred, batch, kinds, anchors, points, scale):
    """Assign the four nearest grid cells, breaking collisions by centre distance."""
    _, _, h, w, _ = pred.shape
    cells = (anchors - 0.5).floor().long()[:, None] + anchors.new_tensor(
        [[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.long)
    x, y = cells.unbind(-1)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    obj, neighbor = valid.nonzero(as_tuple=True)
    x, y = x[obj, neighbor], y[obj, neighbor]
    cell = cells[obj, neighbor] + 0.5
    index = ((batch[obj] * pred.shape[1] + kinds[obj]) * h + y) * w + x
    # Sort by distance first so the first occurrence of each cell is its closest label.
    order = (cell - anchors[obj]).square().sum(1).argsort()
    order = order[index[order].argsort(stable=True)]
    unique = torch.ones_like(order, dtype=torch.bool)
    unique[1:] = index[order].diff().ne(0)
    first = order[unique]
    selected = obj[first]
    idx = batch[selected], kinds[selected], y[first], x[first]
    mask = torch.zeros_like(pred[..., 0])
    mask[idx] = 1
    delta = (points[selected] - cell[first, None]) / scale
    return mask, pred[idx][:, 1:], delta.flatten(1), selected


def _proposal_loss(pred, truth, stride):
    """Supervise four cells per board on centre, log size and objectness."""
    batch, board = ((truth.amax(2) - truth.amin(2)) > 0).all(-1).nonzero(as_tuple=True)
    points = truth[batch, board]
    lo, hi = points.amin(1), points.amax(1)
    centers = (lo + hi) / (2 * stride)
    mask, offsets, target, selected = _targets(pred[:, None], batch, torch.zeros_like(batch),
                                              centers, centers[:, None], 1)
    log_size = ((hi - lo) / (4 * stride)).clamp_min(1e-4).log()
    target = torch.cat((target, log_size[selected]), 1)
    logits = pred[:, None, :, :, 0]
    focal = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    score = (focal * (logits.sigmoid() - mask).square()).sum() / max(1, len(target))
    box = F.smooth_l1_loss(offsets, target, beta=.1, reduction="sum") / max(1, target.numel())
    return score + 3 * box


def _reader_boxes(model, proposals, truth, valid):
    """Mix labelled windows with good proposals and mine high-scoring background."""
    lo, hi = truth.amin(2), truth.amax(2)
    origin, size = model.window(proposals)
    # An expanded candidate containing a small real board must never be mined
    # as background, even if its box IoU is close to zero.
    overlap = (torch.minimum((origin + size)[:, :, None], hi[:, None]) -
               torch.maximum(origin[:, :, None], lo[:, None]))
    background = ~((overlap > 0).all(-1) & valid[:, None]).any(-1)
    # Proposals arrive in score order. Limit negatives per image, including
    # images without any labels, to avoid overwhelming the positive examples.
    background &= background.int().cumsum(1) <= 4
    boxes = torch.stack((lo, hi), 2)
    if model.training and truth.shape[1]:
        extent = hi - lo
        jitter = (model.margin * .5).clamp_max(.08) * extent
        boxes = boxes + torch.empty_like(boxes).uniform_(-1, 1) * jitter[:, :, None]
        p0, p1 = proposals.unbind(2)
        intersect = (torch.minimum(p1[:, :, None], hi[:, None]) -
                     torch.maximum(p0[:, :, None], lo[:, None])).clamp_min(0).prod(-1)
        union = (p1 - p0).prod(-1)[:, :, None] + extent.prod(-1)[:, None] - intersect
        iou = intersect / union.clamp_min(1e-6)
        covers = ((origin[:, :, None] <= lo[:, None]) &
                  ((origin + size)[:, :, None] >= hi[:, None])).all(-1)
        score, best = (iou * covers).max(1)
        selected = proposals.gather(1, best[..., None, None].expand(-1, -1, 2, 2))
        use = (score >= .55) & (torch.rand_like(score) < .5)
        boxes = torch.where(use[..., None, None], selected, boxes)
    return boxes, background


def _without_pattern(patches):
    """Feather out the middle of training positives but retain the two side lamps."""
    x = torch.linspace(-1, 1, patches.shape[-1], device=patches.device)
    width = patches.new_empty(len(patches), 1, 1, 1).uniform_(.35, .5)
    mask = ((width - x.abs()) * 12).clamp(0, 1)
    dark = patches.new_empty(len(patches), 1, 1, 1).uniform_(.01, .22)
    return patches * (1 - mask) + dark * mask


def _corner_loss(reader, logits, xy, target):
    """Bilinear target around each lamp tip plus continuous crop-relative error."""
    scales = target.new_tensor([HEAT_W, HEAT_H])
    delta = (reader.grid.reshape(1, 1, -1, 2) - target.unsqueeze(2)) * scales
    weights = (1 - delta.abs()).clamp_min(0).prod(-1)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
    peaks = -(weights * logits.log_softmax(-1)).sum(-1).mean()
    return peaks + 4 * F.smooth_l1_loss(xy, target, beta=.03)


def board_loss(model, images, labels):
    """Negatives train only objectness and whole-board validity."""
    rows = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True).to(images.device)
    truth = rows[..., :8].unflatten(-1, (4, 2))
    valid = (truth.amax(2) > truth.amin(2)).all(-1)
    pred = model.detector(images)
    loss = _proposal_loss(pred, truth, model.detector.stride)
    proposals = model.detector.proposals(pred.detach())
    boxes, background = _reader_boxes(model, proposals, truth, valid)
    regions = torch.cat((boxes, proposals), 1)
    crops = model.board_patches(images, regions).unflatten(0, regions.shape[:2])
    count = rows.shape[1]
    positive = crops[:, :count][valid]
    negative = crops[:, count:][background]
    n = len(positive)
    if model.training and n:
        negative = torch.cat((negative, _without_pattern(positive)))
    patches = torch.cat((positive, negative))
    if model.training:
        patches = augment_illumination(patches)
    validity, layout, local, context = model.reader(patches)
    if len(negative):
        loss = loss + F.softplus(validity[n:]).mean()
    if not n:
        return loss
    loss = loss + F.softplus(-validity[:n]).mean()
    origin, size = model.window(boxes[valid])
    target = (truth[valid] - origin[:, None]) / size[:, None]
    xy, logits = model.reader.locate(local[:n], context[:n])
    loss = loss + _corner_loss(model.reader, logits, xy, target)
    # The colour head must learn before the corner heatmaps have converged.
    # Switch to the predicted endpoints when they are close to the labels.
    tips = truth.clone()
    if model.training:
        error = (xy.detach() - target).abs().amax((1, 2))
        noisy = truth[valid] + torch.randn_like(target) * (size[:, None] * .015).clamp_max(2.)
        predicted = origin[:, None] + size[:, None] * xy.detach()
        tips[valid] = torch.where((error < .06)[:, None, None], predicted, noisy)
    lamps = model.lamp_patches(images, tips).unflatten(0, valid.shape)[valid]
    color = model.color(lamp_features(lamps))
    pattern = model.reader.pattern(layout[:n])
    labels = rows[valid]
    color_loss = F.binary_cross_entropy_with_logits(color, F.one_hot(labels[:, 9].long(), 4).float())
    pattern_loss = F.binary_cross_entropy_with_logits(pattern, F.one_hot(labels[:, 8].long(), 8).float())
    return loss + color_loss + pattern_loss
