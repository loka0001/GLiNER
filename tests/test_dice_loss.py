import torch
import pytest

from gliner.modeling.loss_functions import span_dice_loss


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0])
def test_gradient_always_points_to_the_target(gamma):
    probs = torch.tensor([0.01, 0.2, 0.4, 0.5, 0.6, 0.8, 0.99])

    positive = torch.logit(probs).requires_grad_()
    span_dice_loss(positive, torch.ones_like(probs), gamma=gamma, reduction="sum").backward()
    assert (positive.grad < 0).all()

    negative = torch.logit(probs).requires_grad_()
    span_dice_loss(negative, torch.zeros_like(probs), gamma=gamma, reduction="sum").backward()
    assert (negative.grad > 0).all()


def test_matches_hand_computed_value():
    logits = torch.logit(torch.tensor([0.75, 0.75]))
    loss = span_dice_loss(logits, torch.tensor([1.0, 0.0]), gamma=2.0)
    # positive: DSC = 2.5 / 2.75, 1 - p_t = 0.25; negative: DSC = 1 / 1.75, 1 - p_t = 0.75
    expected = torch.tensor([0.25**2 * (1 - 2.5 / 2.75), 0.75**2 * (1 - 1 / 1.75)])
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_saturated_logits_have_finite_gradients(gamma):
    logits = torch.tensor([200.0, -200.0, 200.0, -200.0], requires_grad=True)
    loss = span_dice_loss(logits, torch.tensor([1.0, 1.0, 0.0, 0.0]), gamma=gamma)
    loss.sum().backward()
    assert torch.isfinite(loss).all()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_ignored_targets_match_removing_them(reduction):
    logits = torch.tensor([-2.0, 0.4, 1.1])
    targets = torch.tensor([-100.0, 1.0, 0.0])
    loss = span_dice_loss(logits, targets, reduction=reduction)
    torch.testing.assert_close(loss, span_dice_loss(logits[1:], targets[1:], reduction=reduction))


def test_training_learns_both_sides_of_the_threshold():
    torch.manual_seed(0)
    logits = torch.randn(32, 6, requires_grad=True)
    targets = (torch.rand(32, 6) > 0.8).float()
    optimizer = torch.optim.Adam([logits], lr=0.1)
    for _ in range(200):
        optimizer.zero_grad()
        span_dice_loss(logits, targets, reduction="sum").backward()
        optimizer.step()
    torch.testing.assert_close((torch.sigmoid(logits) > 0.5).float(), targets)
