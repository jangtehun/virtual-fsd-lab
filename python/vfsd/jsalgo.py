"""기존 JS 학습 연산(src/rl/ppo.js)의 PyTorch 재현: BC · 보조 MSE · 보조 KL(교사‖학생) · PPO Actor(클립 + KL 앵커) · 전역 노름 자르기 · TF.js 방식 Adam.
  TF.js Adam은 편향 보정 누적(accBeta1·accBeta2)을 옵티마이저 전체에 하나 두고 applyGradients 호출마다 올린다(변수별 step 아님).
  여러 손실이 한 옵티마이저(optAux)를 공유하는 구조를 그대로 재현하려면 이 동작이 필요하다(torch.optim.Adam은 변수별 step)."""
import math
import torch

LOG2PI = math.log(2 * math.pi)


class TFJSAdam:
    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-7):   # TF.js CPU backend epsilon = 1e-7
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.acc1, self.acc2 = beta1, beta2   # TF.js: 첫 호출 때 β, 호출 뒤마다 ×β
        self.m, self.v = {}, {}

    @torch.no_grad()
    def apply(self, params_grads):
        for p, g in params_grads:
            k = id(p)
            if k not in self.m:
                self.m[k] = torch.zeros_like(p); self.v[k] = torch.zeros_like(p)
            m, v = self.m[k], self.v[k]
            m.mul_(self.b1).add_((1 - self.b1) * g); v.mul_(self.b2).add_((1 - self.b2) * g * g)
            p.sub_(self.lr * (m / (1 - self.acc1)) / (torch.sqrt(v / (1 - self.acc2)) + self.eps))
        self.acc1 *= self.b1; self.acc2 *= self.b2


def clip_apply(opt, params, loss, max_norm):
    grads = torch.autograd.grad(loss, params)
    gn = math.sqrt(sum(float((g * g).sum()) for g in grads))
    sc = min(1.0, max_norm / (gn + 1e-8))
    opt.apply([(p, g * sc) for p, g in zip(params, grads)])
    return gn


def log_prob(mu, log_std, a):
    return (-0.5 * ((a - mu) / torch.exp(log_std)) ** 2 - (log_std + 0.5 * LOG2PI)).sum(1)


def kl_to_ref(mu, log_std, mu_ref, log_std_ref):
    v, vr = torch.exp(2 * log_std), math.exp(2 * log_std_ref)
    return ((log_std_ref - log_std) + (v + (mu - mu_ref) ** 2) / (2 * vr) - 0.5).sum(1)


def bc_loss(actor, X, Y):
    return ((actor(X) - Y) ** 2).mean()


def aux_mse_loss(actor, X, M, coef=1.0):
    return coef * ((actor(X) - M) ** 2).mean()


def aux_kl_loss(actor, log_std, X, M, log_std_t, coef=1.0):
    lsT = torch.tensor(log_std_t, dtype=torch.float32); vT, vS = torch.exp(2 * lsT), torch.exp(2 * log_std)
    mu = actor(X)
    return coef * ((log_std - lsT) + (vT + (M - mu) ** 2) / (2 * vS) - 0.5).sum(1).mean()


def ppo_actor_loss(actor, log_std, X, A, lp0, adv, mu_ref, clip=0.2, kl_beta=0.0, log_std_ref=-1.2, ent_coef=0.0):
    mu = actor(X); lp = log_prob(mu, log_std, A); ratio = torch.exp(lp - lp0)
    loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean()
    if ent_coef > 0:
        loss = loss - ent_coef * log_std.sum()
    if kl_beta > 0:
        loss = loss + kl_beta * kl_to_ref(mu, log_std, mu_ref, log_std_ref).mean()
    return loss
