"""Exercise consolidated math without chess or engine dependencies."""
import numpy as np
import torch
from chess_rl.training.objective import compute_gae, masked_distribution, ppo_objective, explained_variance


def test_gae_terminal_and_bootstrap():
    a,r=compute_gae([0.,1.],[0.,0.],0.,gamma=1.,gae_lambda=1.)
    np.testing.assert_allclose(a,[1.,1.]); np.testing.assert_allclose(r,[1.,1.])
    _,r=compute_gae([0.],[0.],.4)
    np.testing.assert_allclose(r,[.4])


def test_masked_objective_gradient_is_finite():
    logits=torch.tensor([[1.,2.,99.],[3.,1.,0.]],requires_grad=True)
    legal=torch.tensor([[True,True,False],[True,True,True]])
    values=torch.tensor([.2,-.2],requires_grad=True)
    dist=masked_distribution(logits,legal)
    assert dist.probs[0,2].item()==0.
    actions=torch.tensor([1,0])
    loss,metrics=ppo_objective(logits,values,legal,actions,dist.log_prob(actions).detach(),
        values.detach(),torch.tensor([1.,-1.]),torch.tensor([.5,-.5]))
    loss.backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(values.grad).all()
    assert all(np.isfinite(v) for v in metrics.values())
    assert logits.grad[0,2].item()==0.


def test_explained_variance():
    assert explained_variance([0.,1.],[0.,1.])==1.
    assert explained_variance([0.,0.],[0.,0.]) is None
